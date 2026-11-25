"""Build the YAML-selected backbone and shared embedding head."""
from pathlib import Path

import timm
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torch.nn import functional as F
from src.preprocessing import resolve_preprocessing
from src.subdivision import SubdividedVisionTransformer, adapt_patch16_to_patch8, encode_with_selector, selector_settings


class IdentityEmbedding(nn.Module):
    def __init__(self, backbone: nn.Module, config: dict, preprocessing: dict):
        super().__init__()
        self.backbone = backbone
        self.input_size = config["input_size"]
        self.feature_dim = backbone.num_features
        self.projection = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, config["embedding_dim"]),
        )
        self.classifier = (nn.Linear(config["embedding_dim"], config["num_classes"])
                           if config["num_classes"] is not None else None)
        self.preprocessing = preprocessing
        self.model_name = config["name"]

    def _project(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, self.input_size, self.input_size):
            raise ValueError(f"Expected [B, 3, {self.input_size}, {self.input_size}]")
        features = self.backbone.forward_features(images)
        pooled = self.backbone.forward_head(features, pre_logits=True)
        return self.projection(pooled)

    def encode(self, images: torch.Tensor, *, keys=(), content_masks=None) -> torch.Tensor:
        return encode_with_selector(self, images, keys=keys, content_masks=content_masks)

    def forward(self, images: torch.Tensor) -> dict:
        u = self._project(images)
        return {"u": u, "z": F.normalize(u, p=2, dim=-1),
                "logits": self.classifier(u) if self.classifier is not None else None}

    def parameter_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        classifier = sum(p.numel() for p in self.classifier.parameters()) if self.classifier is not None else 0
        return {"deployed": total - classifier, "training_only": classifier, "total": total}


def build_model(config: dict, *, preprocessing=None, extraction_batch_size=None, selector=None) -> IdentityEmbedding:
    pretrained = config["initialization"] == "imagenet"
    if pretrained and config.get("scratch_only", False):
        raise ValueError("This custom-width control is scratch-only; no pretrained weights exist")
    kwargs = dict(config["kwargs"])
    scratch_drop_path = config.get("scratch_drop_path_rate", 0.0)
    if not pretrained and scratch_drop_path > 0 and "drop_path_rate" in kwargs and kwargs["drop_path_rate"] == 0.0:
        kwargs["drop_path_rate"] = float(scratch_drop_path)
    revision = None
    if pretrained:
        hub_id = f"timm/{config['timm_name']}"
        cached = hf_hub_download(hub_id, "config.json", revision=config["checkpoint_revision"])
        revision = Path(cached).parent.name
        kwargs["pretrained_cfg_overlay"] = {"hf_hub_id": f"{hub_id}@{revision}"}
    transfer = config.get("patch_transfer")
    if transfer:
        kwargs["img_size"] = 224
        kwargs["patch_size"] = transfer["source_patch_size"]
        kwargs["dynamic_img_size"] = True
        # Strictly load learned public weights *before* any explicit adaptation.
        backbone = timm.create_model(config["timm_name"], pretrained=pretrained,
                                     pretrained_strict=True, **kwargs)
        from src.caching import sha256_tensor
        compatible = {name: sha256_tensor(value) for name, value in backbone.state_dict().items()
                      if name not in ("patch_embed.proj.weight", "pos_embed")} if pretrained else None
        patch_adaptation = adapt_patch16_to_patch8(backbone, input_size=config["input_size"])
        if compatible is not None and compatible != {name: sha256_tensor(value) for name, value in backbone.state_dict().items()
                          if name not in ("patch_embed.proj.weight", "pos_embed")}:
            raise ValueError("Patch adaptation changed a tensor outside projection/position metadata")
        patch_adaptation["adaptation_stage"] = "Post-construction; no other topology/weight tensors are changed"
        patch_adaptation["source_checkpoint_revision"] = revision
        patch_adaptation["source_initialization"] = config["initialization"]
    else:
        patch_adaptation = None
        # DeiT's explicit dynamic_img_size controls positional interpolation.
        # Other backbones (notably ConvNeXt) have no img_size constructor argument.
        backbone = timm.create_model(config["timm_name"], pretrained=pretrained,
                                     pretrained_strict=True, **kwargs)
    settings = selector_settings({"selector": selector})
    if settings["mode"] != "none":
        backbone = SubdividedVisionTransformer.adapt(backbone, settings)
    if backbone.num_features != config["feature_dim"]:
        raise ValueError(f"Expected {config['feature_dim']} features, got {backbone.num_features}")
    backbone.reset_classifier(0)
    model = IdentityEmbedding(backbone, config, preprocessing or resolve_preprocessing(config))
    model.extraction_batch_size = extraction_batch_size
    model.checkpoint_revision = revision
    model.patch_adaptation = patch_adaptation
    backbone.patch_adaptation = patch_adaptation
    model.selector = settings
    model.selector_identity = backbone.selector_identity() if hasattr(backbone, "selector_identity") else None
    return model
