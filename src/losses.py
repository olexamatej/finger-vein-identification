"""Shared embedding losses (Cross-Entropy, ArcFace, and Batch-Hard Triplet)."""
import math

import torch
from torch.nn import functional as F


def batch_hard_triplet(z: torch.Tensor, labels: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    distances = torch.cdist(z, z, p=2)
    same = labels[:, None] == labels[None, :]
    positive = same & ~torch.eye(len(labels), dtype=torch.bool, device=z.device)
    negative = ~same
    valid = positive.any(dim=1) & negative.any(dim=1)
    if not valid.any():
        return z.sum() * 0
    hardest_positive = distances.masked_fill(~positive, -torch.inf).max(dim=1).values
    hardest_negative = distances.masked_fill(~negative, torch.inf).min(dim=1).values
    return F.relu(hardest_positive[valid] - hardest_negative[valid] + margin).mean()


def arcface_logits(z: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor,
                   scale: float = 30.0, margin: float = 0.3) -> torch.Tensor:
    """Additive angular margin logits using L2-normalized embeddings and class prototypes."""
    cosine = F.linear(F.normalize(z.float(), p=2, dim=-1), F.normalize(weight.float(), p=2, dim=-1))
    cosine = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    cos_m, sin_m = math.cos(margin), math.sin(margin)
    th = math.cos(math.pi - margin)
    mm = math.sin(math.pi - margin) * margin
    sine = torch.sqrt((1.0 - cosine * cosine).clamp_min(1e-12))
    phi = cosine * cos_m - sine * sin_m
    phi = torch.where(cosine > th, phi, cosine - mm)
    one_hot = F.one_hot(labels, num_classes=cosine.shape[1]).to(dtype=cosine.dtype)
    return scale * (one_hot * phi + (1.0 - one_hot) * cosine)


def embedding_loss(output: dict, labels: torch.Tensor, settings: dict, *,
                   classifier_weight: torch.Tensor | None = None) -> dict:
    if output["logits"] is None:
        raise ValueError("Training requires model.num_classes")
    loss_kind = settings.get("loss", "cross_entropy_batch_hard_triplet")
    if loss_kind in ("arcface", "arcface_batch_hard_triplet"):
        if classifier_weight is None:
            raise ValueError("ArcFace loss requires classifier_weight")
        logits = arcface_logits(output["z"], classifier_weight, labels,
                                scale=settings.get("arcface_scale", 30.0),
                                margin=settings.get("arcface_margin", 0.3))
        ce = F.cross_entropy(logits, labels)
    else:
        ce = F.cross_entropy(output["logits"], labels)
    if loss_kind == "arcface":
        triplet = output["z"].sum() * 0
        total = ce
    else:
        triplet = batch_hard_triplet(output["z"].float(), labels, settings["triplet_margin"])
        total = ce + settings["triplet_weight"] * triplet
    return {"loss": total, "cross_entropy": ce, "triplet": triplet}
