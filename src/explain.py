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


def attention_maps(model, images):
    """Return embedding, ranking map and native attention grids from one forward."""
    model.eval()
    backbone = model.backbone
    method = explanation_method(model)
    images = images.to(next(model.parameters()).device)
    grids = {}
    with ExitStack() as stack, torch.inference_mode():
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
            embedding = model.encode(images).cpu()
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


def score_maps(model, images, targets):
    """Positive input-gradient contributions to cosine versus a fixed gallery vector."""
    model.eval()
    device = next(model.parameters()).device
    with torch.enable_grad():
        inputs = images.to(device).detach().requires_grad_(True)
        embedding = model.encode(inputs)
        similarity = (embedding * targets.detach().to(device).clone()).sum(dim=1)
        gradient, = torch.autograd.grad(similarity.sum(), inputs)
        ranking = (gradient * inputs).sum(1).clamp_min(0).detach().cpu()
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
    with Image.open(image_path) as original:
        original = ImageOps.exif_transpose(original).convert("RGB")
    crop = geometry.get("crop_ltrb")
    if crop is None:
        heat = heat.resize(original.size, Image.Resampling.BILINEAR)
    else:
        x0, y0, x1, y1 = crop
        overlay_mask = Image.new("L", original.size)
        overlay_mask.paste(heat.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR), (x0, y0))
        heat = overlay_mask
    tint = Image.new("RGB", original.size, (255, 88, 16))
    Image.composite(tint, original, heat.point(lambda value: value * 0.65)).save(Path(output))


def export_explanations(model, image_paths, directory, *, targets=None, score_targets=None):
    """Save numbered overlays and source grids one probe at a time."""
    from src.preprocessing import prepare_images

    method = explanation_method(model, score=targets is not None)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    outputs = []
    for index, path in enumerate(image_paths):
        images, content, geometry = prepare_images(path, model.preprocessing)
        if targets is None:
            _, ranking, grids = attention_maps(model, images)
        else:
            ranking = score_maps(model, images, targets[index:index + 1])
            grids = {}
        stem = directory / f"{index:04d}"
        overlay, data = stem.with_suffix(".png"), stem.with_suffix(".pt")
        save_overlay(path, ranking[0], content[0], geometry[0], overlay)
        artifact = {"method": method, "ranking": ranking[0], "content_mask": content[0],
                    "geometry": geometry[0], "native_grids": {name: grid[0] for name, grid in grids.items()}}
        if score_targets is not None:
            artifact["score_target"] = score_targets[index]
        torch.save(artifact, data)
        outputs.append({"method": method, "overlay": str(overlay), "data": str(data)})
    return outputs
