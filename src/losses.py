"""Shared embedding loss, independent of datasets and preprocessing."""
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


def embedding_loss(output: dict, labels: torch.Tensor, settings: dict) -> dict:
    if output["logits"] is None:
        raise ValueError("Training requires model.num_classes")
    ce = F.cross_entropy(output["logits"], labels)
    triplet = batch_hard_triplet(output["z"].float(), labels, settings["triplet_margin"])
    return {"loss": ce + settings["triplet_weight"] * triplet, "cross_entropy": ce, "triplet": triplet}
