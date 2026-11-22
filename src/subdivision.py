"""Optional SubViT-inspired subdivision for a classic one-CLS ViT.

Retains every base token, upscales selected original patches bilinearly, splits
into factor*factor subtokens, and reuses the original patch projection. Fine
positions are sampled bicubically from the neighboring base position grid.
This is not the optional learned single-pass router. Guided inference measures
and reports an explicit two-pass fallback; degraded/routed tokens are not pruned.
Reference: SubViT 2607.09086v2, sections 3.2-3.3 (reference uses DINO ViTs;
this adapter uses the project's DeiT-Tiny native CLS and projector).
"""
import copy
import hashlib
import math
import random
from typing import Optional

import torch
import torch.nn.functional as F
from timm.layers import resample_abs_pos_embed
from timm.models.vision_transformer import VisionTransformer

from src.data import fingerprint


DEFAULT_SELECTOR = {
    "mode": "none", "fraction": 0.1, "subdivision_factor": 2,
    "seed": 2026, "inference_draws": 3,
    "rounding": "ceil", "eligibility": "any_content_pixel",
    "position_interpolation": "bicubic", "image_interpolation": "bilinear",
    "training_head_policy": "uniform_last_layer_head",
    "inference_head_policy": "mean_cls_last_layer_heads",
    "aggregation": "mean_normalized_embeddings_then_l2",
}


def adapt_patch16_to_patch8(backbone, *, input_size):
    """Copy and explicitly resample a released patch-16 projection to patch 8.

    Call *before* pretrained loading. timm omits the shape-incompatible patch
    projection from that load; all other compatible pretrained tensors remain.
    Returns reproducible adaptation evidence, not an assertion of recognition.
    """
    from src.caching import sha256_tensor
    proj = backbone.patch_embed.proj
    source_weight = proj.weight.detach().clone()
    old = tuple(source_weight.shape)
    if old[2:] != (16, 16) or len(old) != 4:
        raise ValueError("Only an explicitly verified 16x16 source projection is supported")
    target = int(input_size) // 8
    target_shape = (old[0], old[1], 8, 8)
    adapted = F.interpolate(
        proj.weight.detach().reshape(-1, 1, 16, 16), size=(8, 8),
        mode="bilinear", align_corners=False,
    ).reshape(target_shape)
    with torch.no_grad():
        proj.weight = torch.nn.Parameter(adapted)
        proj.kernel_size = (8, 8)
        proj.stride = (8, 8)
    backbone.patch_embed.patch_size = (8, 8)
    # Keep the classifier's standard fixed-input contract, but change topology.
    backbone.patch_embed.img_size = (int(input_size), int(input_size))
    backbone.patch_embed.grid_size = (target, target)
    backbone.patch_embed.num_patches = target * target
    prefix = backbone.num_prefix_tokens
    source_positions = int(backbone.pos_embed.shape[1]) - prefix
    source_grid = int(math.isqrt(source_positions))
    if source_grid * source_grid != source_positions:
        raise ValueError("Patch transfer requires a square base positional grid")
    with torch.no_grad():
        original = backbone.pos_embed.detach().clone()
        backbone.pos_embed = torch.nn.Parameter(resample_abs_pos_embed(
            original, new_size=(target, target), old_size=(source_grid, source_grid),
            num_prefix_tokens=prefix, interpolation="bicubic", antialias=True,
        ))
    report = {
        "source_patch_size": 16, "target_patch_size": 8,
        "method": "bilinear", "align_corners": False, "projection_antialias": False,
        "source_projection_shape": list(old), "target_projection_shape": list(target_shape),
        "source_projection_sha256": sha256_tensor(source_weight)["sha256"],
        "adapted_projection_sha256": sha256_tensor(backbone.patch_embed.proj.weight)["sha256"],
        "source_grid": [source_grid, source_grid], "target_grid": [target, target],
        "position_method": "timm.resample_abs_pos_embed", "position_interpolation": "bicubic",
        "position_antialias": True, "num_prefix_tokens": prefix,
        "pretrained_loading": "Strict source checkpoint first; only projection/position explicitly adapted",
    }
    return report



class SubdividedVisionTransformer(VisionTransformer):
    """Dynamic adapter whose object shares the original ViT modules exactly once."""

    @classmethod
    def adapt(cls, backbone, selector):
        if type(backbone) is not VisionTransformer and not isinstance(backbone, VisionTransformer):
            raise TypeError("Subdivision requires a timm VisionTransformer")
        if backbone.num_prefix_tokens != 1 or backbone.cls_token is None or backbone.reg_token is not None:
            raise ValueError("This subdivision adapter requires exactly one CLS and no register tokens")
        if backbone.no_embed_class or backbone.pos_embed is None:
            raise ValueError("This subdivision adapter requires absolute CLS plus patch positional embeddings")
        if len(backbone.blocks) < 1 or not hasattr(backbone.blocks[-1], "attn"):
            raise ValueError("Subdivision requires at least one standard attention block")
        adapted = copy.copy(backbone)  # shallow copy: no parameter duplication
        adapted.__class__ = cls
        adapted.selector_config = dict(selector)
        adapted.selector_source = backbone.default_cfg.get("architecture", "deit_tiny")
        adapted.selector_context = {"keys": [], "masks": None, "draw": 0}
        adapted.last_selector = None
        adapted.attach_guides = False
        return adapted

    def selector_identity(self):
        return fingerprint({
            "contract": "subdivision-v1", "selector": self.selector_config,
            "architecture": self.default_cfg.get("architecture", type(self).__name__),
            "patch_size": list(self.patch_embed.patch_size),
        })

    def set_selector_context(self, keys=(), content_masks=None, draw=0):
        """Bind deterministic image keys/masks for the next batch; no global RNG needed for eval."""
        if isinstance(content_masks, torch.Tensor) and content_masks.ndim == 4:
            if content_masks.shape[1] != 1:
                raise ValueError("Singleton-channel masks must have shape B x 1 x H x W")
            content_masks = content_masks[:, 0]
        self.selector_context = {"keys": list(keys), "masks": content_masks, "draw": int(draw)}

    def _base(self, images):
        patches = self.patch_embed(images)
        gh, gw = tuple(patches.shape[1:3]) if patches.ndim == 4 else self.patch_embed.grid_size
        tokens = self._pos_embed(patches)
        return tokens, gh, gw

    def _eligible(self, masks, batch, gh, gw):
        full = torch.ones(batch, gh * gw, dtype=torch.bool)
        if masks is None:
            return full
        expected = (batch, gh * self.patch_embed.patch_size[0], gw * self.patch_embed.patch_size[1])
        if not isinstance(masks, torch.Tensor) or tuple(masks.shape) != expected:
            raise ValueError(f"Content masks must be {expected}")
        if not torch.isfinite(masks).all() or ((masks != 0) & (masks != 1)).any():
            raise ValueError("Content masks must contain finite zero/one values, with no soft factors")
        masks = masks.detach().to(dtype=torch.float32, device="cpu")
        ph, pw = self.patch_embed.patch_size
        areas = F.max_pool2d(masks[:, None], kernel_size=(ph, pw), stride=(ph, pw))
        if tuple(areas.shape[-2:]) != (gh, gw):
            raise ValueError("Content-mask and patch grids disagree")
        return (areas[:, 0] > 0).reshape(batch, -1)

    def _random_indices(self, eligible, sample_index):
        choices = eligible.nonzero(as_tuple=False).flatten().tolist()
        k = math.ceil(len(choices) * self.selector_config["fraction"])
        if self.training:
            return random.sample(choices, k)
        context = self.selector_context
        key = context["keys"][sample_index] if sample_index < len(context["keys"]) else f"tensor-index-{sample_index}"
        seed_material = f"{self.selector_config['seed']}:{int(context['draw'])}:{key}"
        seed = int.from_bytes(hashlib.sha256(seed_material.encode()).digest()[:8], "big")
        return random.Random(seed).sample(choices, k)

    def _guided_indices(self, images, masks):
        """Separate last-layer base-token pass; retain the raw pre-dropout probabilities."""
        attention = self.blocks[-1].attn
        captured = []
        original_fused = attention.fused_attn

        def capture(_module, _args, output):
            captured.append(output.detach())

        with torch.no_grad():
            # Using the existing helper avoids exposing a fused-attention result
            # as mean probabilities. Capture the last block by temporarily using
            # its unfused implementation, and always restore that state.
            # This block is local to subdivision, not tied to explanation PNGs.
            attention.fused_attn = False
            def forward_attq(module, x, attn_mask=None, is_causal=False):
                if attn_mask is not None or is_causal:
                    raise ValueError("The base-guide pass is noncausal and has no subtoken mask")
                B, N, C = x.shape
                qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                q = module.q_norm(q)
                k = module.k_norm(k)
                q = q * module.scale
                attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
                captured.append(attn.detach())
                output = attn @ v
                output = output.transpose(1, 2).reshape(B, N, module.attn_dim)
                output = module.norm(output)
                if module.gate is not None:
                    output = output * module.gate(x).sigmoid()
                return module.proj_drop(module.proj(output))
            original_forward = attention.forward
            attention.forward = forward_attq.__get__(attention, type(attention))
            try:
                self._base_pass(images)
            finally:
                attention.forward = original_forward
                attention.fused_attn = original_fused
        if len(captured) != 1:
            raise RuntimeError("Could not isolate last-layer base CLS attention")
        scores = captured[0][:, :, 0, 1:]
        self.last_guided_heads = scores.detach().cpu()
        if not self.training:
            scores = scores.mean(dim=1)
        else:
            picks = torch.randint(scores.shape[1], (scores.shape[0],), device=scores.device)
            self.last_guided_head_index = picks.detach().cpu().tolist()
            scores = scores[torch.arange(scores.shape[0], device=scores.device), picks]
        grid = self.patch_embed.dynamic_feat_size(images.shape[-2:])
        eligible = self._eligible(masks, len(images), *grid)
        scores = scores.detach().cpu().masked_fill(~eligible, float("-inf"))
        # torch.topk provides deterministic descending value/index tie behavior on
        # the recorded device; retain stable index tie-breaking explicitly on CPU.
        indices = []
        for row, valid in zip(scores, eligible):
            choices = valid.nonzero(as_tuple=False).flatten().tolist()
            ordered = sorted(choices, key=lambda index: (-float(row[index]), index))
            indices.append(ordered[:math.ceil(len(ordered) * self.selector_config["fraction"])])
        return indices, eligible, scores

    def _base_pass(self, images, attn_mask=None, is_causal=False):
        tokens, _, _ = self._base(images)
        tokens = self.patch_drop(tokens)
        tokens = self.norm_pre(tokens)
        for block in self.blocks:
            tokens = block(tokens, attn_mask=attn_mask, is_causal=is_causal)
        return self.norm(tokens)

    def _subtokens(self, images, indices, gh, gw):
        config = self.selector_config
        factor = config["subdivision_factor"]
        ph, pw = self.patch_embed.patch_size
        if config["image_interpolation"] != "bilinear" or factor != 2:
            raise ValueError("This frozen contract supports only factor=2 bilinear upscale/split")
        # Base absolute positions become an f*H by f*W neighborhood grid.
        prefix = self.num_prefix_tokens
        fine = resample_abs_pos_embed(
            self.pos_embed, new_size=(gh * factor, gw * factor),
            old_size=self.patch_embed.grid_size, num_prefix_tokens=prefix,
            interpolation=config["position_interpolation"], antialias=True,
        )
        fine = fine[:, prefix:].reshape(1, gh * factor, gw * factor, -1)
        extras = []
        for batch_index, selected in enumerate(indices):
            items = []
            for flat_index in selected:
                row, column = divmod(int(flat_index), gw)
                patch = images[batch_index:batch_index + 1, :, row * ph:(row + 1) * ph,
                               column * pw:(column + 1) * pw]
                enlarged = F.interpolate(patch, size=(ph * factor, pw * factor),
                                         mode="bilinear", align_corners=False)[0]
                subtokens = enlarged.unfold(1, ph, ph).unfold(2, pw, pw)
                # C, f, f, P, P -> f*f, C, P, P in row-major subpatch order.
                pieces = subtokens.permute(1, 2, 0, 3, 4).reshape(factor * factor, images.shape[1], ph, pw)
                projected = F.conv2d(
                    pieces, self.patch_embed.proj.weight, self.patch_embed.proj.bias,
                ).flatten(2).transpose(1, 2)
                positions = fine[0, row * factor:(row + 1) * factor,
                                 column * factor:(column + 1) * factor].reshape(-1, projected.shape[-1])
                projected = self.patch_embed.norm(projected + positions[None].to(projected.device, projected.dtype))
                pieces_with_position = self.pos_drop(projected)
                items.append((pieces_with_position[0], row, column, flat_index))
            extras.append(items)
        max_tokens = max((len(group) for group in extras), default=0) * factor * factor
        return extras, max_tokens

    def forward_features(self, images, attn_mask=None, is_causal=False):
        self.last_guided_heads = None
        self.last_guided_head_index = None
        if self.selector_config["mode"] == "none" or (getattr(self, "base_only", False) and not self.training):
            return self._base_pass(images, attn_mask, is_causal)
        if any(dim % patch for dim, patch in zip(images.shape[-2:], self.patch_embed.patch_size)):
            raise ValueError("Subdivision requires an integer base-patch grid")
        base, gh, gw = self._base(images)
        eligible = self._eligible(self.selector_context.get("masks"), len(images), gh, gw)
        mode = self.selector_config["mode"]
        scores = None
        if mode == "random":
            indices = [self._random_indices(row, index) for index, row in enumerate(eligible)]
        elif mode == "guided":
            # Avoid recursively entering guided selection during the first pass.
            self.base_only = True
            try:
                indices, guided_eligible, scores = self._guided_indices(images, self.selector_context.get("masks"))
            finally:
                self.base_only = False
            if not torch.equal(eligible, guided_eligible):
                raise RuntimeError("Subdivision guide and token content masks disagree")
        else:
            raise ValueError("selector.mode must be none, random, or guided")
        extras, max_tokens = self._subtokens(images, indices, gh, gw)
        base_count = base.shape[1]
        feature_width = base.shape[-1]
        appended = base.new_zeros((len(images), max_tokens, feature_width))
        valid = torch.ones(len(images), base_count + max_tokens, dtype=torch.bool, device=images.device)
        spatial = []
        for batch_index, group in enumerate(extras):
            cursor = 0  # Appended-buffer offset; global positions include all base tokens.
            metadata = []
            for tokens, row, column, flat_index in group:
                count = tokens.shape[0]
                appended[batch_index, cursor:cursor + count] = tokens
                metadata.append({"sample": batch_index, "base_index": int(flat_index),
                                 "row": row, "column": column,
                                 "token_indices": list(range(base_count + cursor, base_count + cursor + count)),
                                 "padded_slots": list(range(batch_index * (base_count + max_tokens) + base_count + cursor,
                                                            batch_index * (base_count + max_tokens) + base_count + cursor + count))})
                cursor += count
            valid[batch_index, base_count + cursor:] = False
            spatial.append(metadata)
        if max_tokens:
            base = torch.cat((base, appended), dim=1)
            # Boolean B x 1 x N masks invalid *keys*. Valid padded queries cannot
            # create NaNs; invalid query rows are zeroed after each block as well.
            heads = self.blocks[-1].attn.num_heads
            padding_mask = valid[:, None, None, :].expand(len(images), heads, 1, -1)
        else:
            padding_mask = None
        tokens = self.norm_pre(self.patch_drop(base))
        for block in self.blocks:
            tokens = block(tokens, attn_mask=padding_mask, is_causal=is_causal)
            if max_tokens:
                tokens = tokens * valid.unsqueeze(-1).to(tokens.dtype)
        tokens = self.norm(tokens)
        self.last_selector = {
            "selector_id": self.selector_identity(), "mode": mode,
            "base_grid": [gh, gw], "fine_grid": [gh * self.selector_config["subdivision_factor"], gw * self.selector_config["subdivision_factor"]],
            "base_token_count": int(base_count), "subtoken_sequence_start": int(base_count),
            "base_token_indices": list(range(base_count)),
            "token_index_convention": "Unpadded per-sample sequence indices; padded_slots are optional diagnostics",
            "selected_head": self.last_guided_head_index,
            "added_token_count": [len(group) * self.selector_config["subdivision_factor"] ** 2 for group in extras],
            "padded_token_count": int(max_tokens),
            "selection_id": fingerprint(spatial),
            "guide_scores": scores,
            "eligible_masks": eligible,
            "selected_patches": [item["base_index"] for group in spatial for item in group],
            "spatial": spatial, "draw": int(self.selector_context["draw"]),
            "padded_attention_mask": "True keys allowed; padded queries zeroed after every block",
            "guided_head_scores": getattr(self, "last_guided_heads", None),
        }
        return tokens


def selector_trace_summary(record):
    """Bounded, JSON-serializable telemetry; full tensors remain in explanation traces."""
    scores = record["guide_scores"]
    guide = None
    if scores is not None:
        eligible = record["eligible_masks"]
        value = torch.where(eligible, scores, torch.zeros_like(scores)).sum() / eligible.sum().clamp_min(1)
        guide = {"aggregation": "mean_last_layer_cls_to_patch_over_heads",
                 "selection_policy": "uniform_last_layer_head_per_image" if record["selected_head"] is not None else "mean_over_heads",
                 "recorded_value": "eligible_patch_mean",
                 "eligible_patch_mean": value.item()}
    return {
        "selector_id": record["selector_id"], "mode": record["mode"],
        "draw": record["draw"], "selection_id": record["selection_id"],
        "base_grid": record["base_grid"], "fine_grid": record["fine_grid"],
        "base_token_count": record["base_token_count"],
        "added_token_count": record["added_token_count"],
        "padded_token_count": record["padded_token_count"],
        "guide_scores": guide, "selected_head": record["selected_head"],
    }


def selector_settings(config):
    settings = dict(DEFAULT_SELECTOR)
    settings.update(config.get("selector") or {})
    return settings


def encode_with_selector(model, images, *, keys=(), content_masks=None):
    """Encode once, or repeat seeded inference draws and normalize their mean.

    The explicit feature/embedding extraction interface stays one tensor row per
    image. The per-draw maps are diagnostics, never silently averaged scores.
    """
    backbone = model.backbone
    config = getattr(backbone, "selector_config", None)
    if config is None or config["mode"] == "none":
        return F.normalize(model._project(images), p=2, dim=-1)
    draws = 1 if model.training else int(config["inference_draws"])
    if draws < 1:
        raise ValueError("selector.inference_draws must be positive")
    model.last_selector_draws = None
    model.selector_trace = []
    embeddings = []
    selections = []
    compact = []
    if (not model.training or draws > 1) and len(keys) != len(images):
        raise ValueError("Evaluation/repeated selector draws require exactly one stable key per image")
    if len(keys) not in (0, len(images)):
        raise ValueError("selector keys must be empty or exactly one per image")
    for draw in range(draws):
        backbone.base_only = False
        backbone.set_selector_context(keys, content_masks, draw)
        u = model._project(images)
        z = F.normalize(u, p=2, dim=-1)
        embeddings.append(z)
        selections.append(backbone.last_selector)
        compact.append(selector_trace_summary(backbone.last_selector))
    model.selector_trace = list(compact)
    if len(embeddings) == 1:
        model.last_selector_draws = selections
        return embeddings[0]
    mean = torch.stack(embeddings).mean(dim=0)
    if not torch.isfinite(mean).all() or (mean.norm(dim=-1) <= 1e-12).any():
        raise ValueError("Degenerate subdivision draw aggregation")
    model.last_selector_draws = selections
    return F.normalize(mean, p=2, dim=-1)
