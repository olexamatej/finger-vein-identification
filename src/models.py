"""Build the YAML-selected backbone and shared embedding head."""
from pathlib import Path

import timm
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torch.nn import functional as F
from src.preprocessing import resolve_preprocessing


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

    def _project(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, self.input_size, self.input_size):
            raise ValueError(f"Expected [B, 3, {self.input_size}, {self.input_size}]")
        features = self.backbone.forward_features(images)
        pooled = self.backbone.forward_head(features, pre_logits=True)
        return self.projection(pooled)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self._project(images), p=2, dim=-1)

    def forward(self, images: torch.Tensor) -> dict:
        u = self._project(images)
        return {"u": u, "z": F.normalize(u, p=2, dim=-1),
                "logits": self.classifier(u) if self.classifier is not None else None}

    def parameter_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        classifier = sum(p.numel() for p in self.classifier.parameters()) if self.classifier is not None else 0
        return {"deployed": total - classifier, "training_only": classifier, "total": total}


def build_model(config: dict, *, preprocessing=None, extraction_batch_size=None) -> IdentityEmbedding:
    pretrained = config["initialization"] == "imagenet"
    if pretrained and config.get("scratch_only", False):
        raise ValueError("This custom-width control is scratch-only; no pretrained weights exist")
    kwargs = dict(config["kwargs"])
    revision = None
    if pretrained:
        hub_id = f"timm/{config['timm_name']}"
        cached = hf_hub_download(hub_id, "config.json", revision=config["checkpoint_revision"])
        revision = Path(cached).parent.name
        kwargs["pretrained_cfg_overlay"] = {"hf_hub_id": f"{hub_id}@{revision}"}
    # Load with the original classifier to retain strict checkpoint validation.
    backbone = timm.create_model(config["timm_name"], pretrained=pretrained,
                                 pretrained_strict=True, **kwargs)
    if backbone.num_features != config["feature_dim"]:
        raise ValueError(f"Expected {config['feature_dim']} features, got {backbone.num_features}")
    backbone.reset_classifier(0)
    model = IdentityEmbedding(backbone, config, preprocessing or resolve_preprocessing(config))
    model.extraction_batch_size = extraction_batch_size
    model.checkpoint_revision = revision
    return model
