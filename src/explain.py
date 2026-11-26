"""Backbone attention and cosine score attribution for prepared probe images."""
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from timm.models.shvit import SHSA, SHViT
from timm.models.vision_transformer import VisionTransformer


def explanation_method(model, *, score=False):
    if score:
        return "cosine_gradient_x_input"
    if isinstance(model.backbone, VisionTransformer) and model.backbone.cls_token is not None:
        return "deit_cls_rollout"
    if isinstance(model.backbone, SHViT):
        return "shvit_mean_incoming_attention"
    raise ValueError("This backbone has no supported attention map; use cosine score attribution")


def attention_maps(model, images, *, keys=(), content_masks=None):
    """Return embedding and base-grid maps; subdivision diagnostics stay separate."""
    model.eval()
    backbone = model.backbone
    method = explanation_method(model)
    images = images.to(next(model.parameters()).device)
    subdivided = hasattr(backbone, "selector_context") and getattr(model, "selector", {}).get("mode", "none") != "none"
    if subdivided:
        content_masks = content_masks.to(images.device) if content_masks is not None else None
        backbone.set_selector_context(keys, content_masks, draw=0)
        # Never attach a stale previous encoding's selection to this base map.
        model.last_selector_draws = []
        model.selector_trace = []
    grids = {}
    with ExitStack() as stack, torch.inference_mode():
        if subdivided:
            stack.callback(setattr, backbone, "base_only", getattr(backbone, "base_only", False))
            backbone.base_only = True
        if method == "deit_cls_rollout":
            height, width = backbone.patch_embed.dynamic_feat_size(images.shape[-2:])
            prefix = backbone.num_prefix_tokens
            rollout = None

            def capture(_module, _args, weights):
                nonlocal rollout
                attention = weights.float().mean(dim=1)
                attention.diagonal(dim1=-2, dim2=-1).add_(1)
                attention = attention / attention.sum(dim=-1, keepdim=True)
                rollout = attention if rollout is None else attention @ rollout
                return None

            def capture_last(_module, _args, weights):
                grids["cls_last"] = weights[:, :, 0, prefix:].float().mean(1).reshape(-1, height, width).cpu()

            for block in backbone.blocks:
                attn = block.attn
                stack.callback(setattr, attn, "fused_attn", attn.fused_attn)
                attn.fused_attn = False
                stack.callback(attn.attn_drop.register_forward_hook(capture).remove)
            stack.callback(backbone.blocks[-1].attn.attn_drop.register_forward_hook(capture_last).remove)
            embedding = (F.normalize(model._project(images), p=2, dim=-1) if subdivided else model.encode(images)).cpu()
            grids["cls_rollout"] = rollout[:, 0, prefix:].reshape(-1, height, width).cpu()
            return embedding, grids["cls_rollout"], grids

        def shvit_hook(module, name):
            def capture(_layer, _args, qkv):
                batch, _, height, width = qkv.shape
                q, k, _ = qkv.float().split([module.qk_dim, module.qk_dim, module.pdim], dim=1)
                attention = (q.flatten(2).transpose(1, 2) @ k.flatten(2)) * module.scale
                grids[name] = attention.softmax(-1).mean(1).reshape(batch, height, width).cpu()
            return capture

        for name, module in backbone.named_modules():
            if isinstance(module, SHSA):
                stack.callback(module.qkv.register_forward_hook(shvit_hook(module, name)).remove)
        embedding = model.encode(images).cpu()
        if not grids:
            raise ValueError("SHViT has no active attention blocks")
        # Average unit-mass maps at the finest observed attention resolution.
        size = max((grid.shape[-2:] for grid in grids.values()), key=lambda shape: shape[0] * shape[1])
        resized = [F.interpolate(grid[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]
                   for grid in grids.values()]
        ranking = torch.stack([grid / grid.sum(dim=(1, 2), keepdim=True) for grid in resized]).mean(0)
        return embedding, ranking, grids


def _selector_artifact(model):
    """Separate selected fine-patch maps and head scores from backbone attribution."""
    draws = getattr(model, "last_selector_draws", None) or []
    records = []
    for draw in draws:
        gh, gw = draw["base_grid"]
        factor = model.selector["subdivision_factor"]
        maps = []
        for group in draw["spatial"]:
            base = torch.zeros(gh, gw)
            for item in group:
                base[item["row"], item["column"]] = 1.0
            maps.append(F.interpolate(base[None, None], scale_factor=factor, mode="nearest")[0, 0])
        record = {"selector_id": draw["selector_id"], "draw": draw["draw"],
                  "base_grid": draw["base_grid"], "added_token_count": draw["added_token_count"],
                  "padded_token_count": draw["padded_token_count"], "spatial": draw["spatial"],
                  "selection_maps": maps}
        if draw.get("guide_scores") is not None:
            record["guide_scores"] = torch.nan_to_num(draw["guide_scores"], neginf=0.0).reshape(-1, gh, gw)
            record["guide_policy"] = ("uniform_last_layer_head_per_image" if draw["selected_head"] is not None
                                      else "mean_last_layer_cls_to_patch_over_heads")
        if draw.get("guided_head_scores") is not None:
            record["guided_head_scores"] = draw["guided_head_scores"].reshape(-1, model.backbone.blocks[-1].attn.num_heads, gh, gw)
        records.append(record)
    return {"identity": model.selector_identity, "contract": model.selector,
            "map_semantics": "Selected parent patches at fine-grid resolution; not backbone attention",
            "source": "Separate explicit keyed encoding for selector diagnostics", "draws": records}


def score_maps(model, images, targets, *, keys=(), content_masks=None, with_input_gradient=False):
    """Positive gradient-times-input attribution and optional absolute input sensitivity."""
    model.eval()
    device = next(model.parameters()).device
    with torch.enable_grad():
        inputs = images.to(device).detach().requires_grad_(True)
        if isinstance(content_masks, torch.Tensor):
            content_masks = content_masks.to(device)
        if hasattr(model.backbone, "selector_context") and model.selector["mode"] != "none":
            model.backbone.set_selector_context(keys, content_masks, draw=0)
        embedding = model.encode(inputs, keys=keys, content_masks=content_masks)
        similarity = (embedding * targets.detach().to(device).clone()).sum(dim=1)
        gradient, = torch.autograd.grad(similarity.sum(), inputs)
        ranking = (gradient * inputs).sum(1).clamp_min(0).detach().cpu()
    if with_input_gradient:
        return ranking, gradient.abs().sum(1).detach().cpu()
    return ranking


def save_overlay(image_path, ranking, content, geometry, output):
    """Align a map to the EXIF-corrected original image and save a PNG."""
    left, top, _, _ = geometry["padding_ltrb"]
    width, height = geometry["resized_size"]
    surface = F.interpolate(ranking[None, None].float(), size=content.shape[-2:],
                            mode="bilinear", align_corners=False)[0, 0]
    valid = surface[top:top + height, left:left + width]
    valid = valid - valid.min()
    valid = valid / valid.max().clamp_min(torch.finfo(valid.dtype).eps)
    heat = Image.fromarray((valid * 255).byte().numpy())
    if geometry.get("rotated_horizontal"):
        heat = heat.transpose(Image.Transpose.ROTATE_270)
    with Image.open(image_path) as original:
        original = ImageOps.exif_transpose(original).convert("RGB")
    crop = geometry.get("crop_ltrb")
    deskew = float(geometry.get("deskew_degrees", 0.0))
    if crop is None:
        heat = heat.resize(original.size, Image.Resampling.BILINEAR)
        if deskew != 0.0:
            heat = heat.rotate(-deskew, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
    else:
        x0, y0, x1, y1 = crop
        overlay_mask = Image.new("L", original.size)
        overlay_mask.paste(heat.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR), (x0, y0))
        if deskew != 0.0:
            overlay_mask = overlay_mask.rotate(-deskew, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        heat = overlay_mask
    tint = Image.new("RGB", original.size, (255, 88, 16))
    Image.composite(tint, original, heat.point(lambda value: value * 0.65)).save(Path(output))


def export_explanations(model, image_paths, directory, *, targets=None, score_targets=None, checkpoint_sha256=None):
    """Save numbered overlays and source grids one probe at a time."""
    from src.artifacts import value_hash, write_bytes_once, write_torch_once
    from src.caching import artifact_identity, cache_root, read, sha256_file, sha256_tensor, write
    from src.preprocessing import prepare_images

    method = explanation_method(model, score=targets is not None)
    cache = cache_root()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    outputs = []
    for index, path in enumerate(image_paths):
        identity = {"version": 1, "method": method, "source_sha256": sha256_file(path),
                    "model": artifact_identity(model, checkpoint_sha256=checkpoint_sha256),
                    "target_embedding": sha256_tensor(targets[index]) if targets is not None else None,
                    "score_target": score_targets[index] if score_targets is not None else None}
        if cache is not None and identity["model"]["checkpoint_sha256"] is None:
            raise ValueError("Explanation caching requires the trained checkpoint SHA256")
        cached = read(cache[0], "explanation-v1", identity) if cache is not None else None
        stem = directory / f"{index:04d}"
        overlay, data = stem.with_suffix(".png"), stem.with_suffix(".pt")
        if cached is not None:
            artifact = cached["artifact"]
            if artifact.get("method") != method or artifact.get("cache_identity") != identity:
                raise ValueError("Cached explanation lacks its identity or method")
            write_bytes_once(overlay, cached["overlay_png"])
            write_torch_once(data, artifact)
            outputs.append({"method": method, "overlay": str(overlay), "data": str(data), "cache": "hit"})
            continue
        images, content, geometry = prepare_images(path, model.preprocessing)
        selector_content = content[:, 0]
        keys = [identity["source_sha256"]]
        if targets is None:
            _, ranking, grids = attention_maps(model, images, keys=keys, content_masks=selector_content)
            if getattr(model, "selector", {}).get("mode", "none") != "none":
                # Selector traces come from this explicitly separate encoding;
                # the backbone ranking above is always the original base grid.
                with torch.inference_mode():
                    model.encode(images.to(next(model.parameters()).device), keys=keys, content_masks=selector_content)
        else:
            ranking = score_maps(model, images, targets[index:index + 1], keys=keys, content_masks=selector_content)
            grids = {}
        subdivisions = _selector_artifact(model) if getattr(model, "selector", {}).get("mode", "none") != "none" else None
        save_overlay(path, ranking[0], content[0], geometry[0], overlay)
        artifact = {"method": method, "cache_identity": identity, "ranking": ranking[0], "content_mask": content[0],
                    "geometry": geometry[0], "native_grids": {name: grid[0] for name, grid in grids.items()}}
        if subdivisions is not None:
            artifact["selector_maps"] = subdivisions
        if score_targets is not None:
            artifact["score_target"] = score_targets[index]
        write_torch_once(data, artifact)
        if cache is not None:
            write(*cache, "explanation-v1", identity, {"artifact": artifact, "overlay_png": overlay.read_bytes()})
        outputs.append({"method": method, "overlay": str(overlay), "data": str(data), "cache": "miss" if cache else "disabled"})
    return outputs
