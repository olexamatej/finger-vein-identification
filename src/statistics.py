"""Deterministic biometric curves, rank statistics, and person-grouped uncertainty.

All operating points use ``score >= threshold`` acceptance and ``score < threshold``
genuine rejection.  The functions consume score tensors rather than model internals.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import torch


def verification_curve(pair_scores: torch.Tensor, genuine: torch.Tensor, *, include_curves=True) -> dict[str, Any]:
    """Compute an exact ROC/DET curve and a linearly interpolated descriptive EER."""
    scores = pair_scores.detach().to(device="cpu", dtype=torch.float64).flatten()
    genuine = genuine.detach().to(device="cpu", dtype=torch.bool).flatten()
    if scores.ndim != 1 or genuine.shape != scores.shape or scores.numel() == 0:
        raise ValueError("verification requires nonempty aligned scores and genuine labels")
    if not torch.isfinite(scores).all():
        raise ValueError("verification scores must be finite")
    real, impostor = scores[genuine], scores[~genuine]
    if not real.numel() or not impostor.numel():
        raise ValueError("EER/ROC requires both genuine and impostor pairs")
    # Infinities express the two endpoints without depending on a score range.
    # One descending sort and grouped cumulative counts avoid an O(N^2) threshold scan.
    ordering = torch.argsort(scores, descending=True, stable=True)
    ordered, ordered_genuine = scores[ordering], genuine[ordering]
    ends = torch.cat((torch.nonzero(ordered[:-1] != ordered[1:]).flatten() + 1,
                      torch.tensor([len(scores)])))
    unique_scores = ordered[ends - 1]
    false_accepts = torch.cumsum((~ordered_genuine).to(torch.long), dim=0)[ends - 1]
    true_accepts = torch.cumsum(ordered_genuine.to(torch.long), dim=0)[ends - 1]
    thresholds = torch.cat((torch.tensor([float("inf")], dtype=torch.float64), unique_scores,
                            torch.tensor([float("-inf")], dtype=torch.float64)))
    # Acceptance is >= threshold, rejection is < threshold.
    fmr = torch.cat((torch.zeros(1, dtype=torch.float64), false_accepts.double() / impostor.numel(),
                     torch.ones(1, dtype=torch.float64)))
    fnmr = torch.cat((torch.ones(1, dtype=torch.float64), 1 - true_accepts.double() / real.numel(),
                      torch.zeros(1, dtype=torch.float64)))
    difference = fmr - fnmr
    exact = torch.nonzero(difference == 0).flatten()
    if exact.numel():
        index = int(exact[0])
        eer = float((fmr[index] + fnmr[index]).item() / 2)
        eer_threshold = float(thresholds[index])
    else:
        before = torch.nonzero(difference[:-1] * difference[1:] < 0).flatten()
        if not before.numel():
            raise AssertionError("ROC must cross the EER line")
        index = int(before[0])
        slope = (fmr[index + 1] - fmr[index]) - (fnmr[index + 1] - fnmr[index])
        fraction = (fnmr[index] - fmr[index]) / slope
        fraction = fraction.clamp(0, 1)
        eer = float((fmr[index] + fraction * (fmr[index + 1] - fmr[index])).item())
        if torch.isfinite(thresholds[index]) and torch.isfinite(thresholds[index + 1]):
            eer_threshold = float(thresholds[index] + fraction * (thresholds[index + 1] - thresholds[index]))
        else:
            eer_threshold = None
    result = {
        "eer": eer,
        "eer_threshold": eer_threshold if eer_threshold is None or math.isfinite(eer_threshold) else None,
        "fmr_resolution": 1 / impostor.numel(),
        "fnmr_resolution": 1 / real.numel(),
    }
    if include_curves:
        threshold_rows = [None, *unique_scores.tolist(), None]
        result["roc"] = {"fmr": fmr.tolist(), "tmar": (1 - fnmr).tolist(), "threshold": threshold_rows}
        result["det"] = {"fmr": fmr.tolist(), "fnmr": fnmr.tolist(), "threshold": threshold_rows}
    return result


def cmc_curve(ranks: torch.Tensor, gallery_size: int | None = None) -> list[float | None]:
    """Return cumulative identification rates for ranks 1..gallery size.

    ``ranks`` is one-based, with zero denoting an unknown/not-enrolled probe.
    """
    ranks = ranks.detach().to(device="cpu", dtype=torch.long).flatten()
    known = ranks > 0
    if not known.any():
        return []
    maximum = int(ranks[known].max() if gallery_size is None else gallery_size)
    if maximum < int(ranks[known].max()):
        raise ValueError("CMC gallery size is smaller than an observed rank")
    known_ranks = ranks[known]
    return [float((known_ranks <= rank).sum().item() / known_ranks.numel())
            for rank in range(1, maximum + 1)]


def open_set_curve(nearest_scores: torch.Tensor, known: torch.Tensor, nearest_correct: torch.Tensor, *,
                   include_curve: bool = True) -> dict[str, Any]:
    """Compute exact open-set FPIR vs DIR curve and DIR at FPIR <= 5% and <= 1%."""
    scores = nearest_scores.detach().to(device="cpu", dtype=torch.float64).flatten()
    known = known.detach().to(device="cpu", dtype=torch.bool).flatten()
    correct = nearest_correct.detach().to(device="cpu", dtype=torch.bool).flatten()
    if scores.ndim != 1 or known.shape != scores.shape or correct.shape != scores.shape or not scores.numel():
        return {}
    unknown = ~known
    known_count, unknown_count = int(known.sum().item()), int(unknown.sum().item())
    if not known_count or not unknown_count:
        return {}
    ordering = torch.argsort(scores, descending=True, stable=True)
    ordered = scores[ordering]
    ends = torch.cat((torch.nonzero(ordered[:-1] != ordered[1:]).flatten() + 1,
                      torch.tensor([len(scores)])))
    unique_scores = ordered[ends - 1]
    false_pos = torch.cumsum(unknown[ordering].to(torch.long), dim=0)[ends - 1]
    true_det = torch.cumsum((known & correct)[ordering].to(torch.long), dim=0)[ends - 1]
    fpir = torch.cat((torch.zeros(1, dtype=torch.float64), false_pos.double() / unknown_count,
                      torch.ones(1, dtype=torch.float64)))
    dir_vals = torch.cat((torch.zeros(1, dtype=torch.float64), true_det.double() / known_count,
                          true_det[-1:].double() / known_count))
    result: dict[str, Any] = {
        "dir_at_fpir_05": float(dir_vals[fpir <= 0.05].max().item()),
        "dir_at_fpir_01": float(dir_vals[fpir <= 0.01].max().item()),
    }
    if include_curve:
        result["fpir"] = fpir.tolist()
        result["dir"] = dir_vals.tolist()
        result["threshold"] = [None, *unique_scores.tolist(), None]
    return result


def _weighted_mean(values: torch.Tensor, groups: torch.Tensor, counts: torch.Tensor) -> float | None:
    if not values.numel():
        return None
    numerator = (values.to(torch.float64) * counts[groups].to(torch.float64)).sum()
    denominator = counts[groups].sum()
    return float(numerator / denominator) if denominator else None


def _database_replicates(raw: dict[str, Any], samples: int, seed: int) -> list[dict[str, float | None]]:
    probes = raw["probes"]
    pairs = raw["pairs"]
    people = list(probes["people"])
    if len(people) != len(probes["identities"]):
        raise ValueError("raw score people and probe rows differ")
    try:
        pair_probe, identities = pairs["probe"], raw["probes"]["identities"]
        gallery = set(raw["gallery"]["identities"])
        known = torch.tensor([identity in gallery for identity in identities], dtype=torch.bool)
    except KeyError as exc:
        raise ValueError(f"invalid raw score artifact: missing {exc}") from exc
    genuine = pairs["genuine"].to(torch.bool)
    accepted = pairs["accepted"].to(torch.bool)
    unique_people = sorted(set(people))
    lookup = {person: index for index, person in enumerate(unique_people)}
    probe_groups = torch.tensor([lookup[person] for person in people], dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    output: list[dict[str, float | None]] = []
    ranks = probes["ranks"].to(torch.long)
    probe_accepted = probes["accepted"].to(torch.bool)
    nearest_correct = torch.tensor([
        nearest == identity for nearest, identity in zip(probes["nearest_identities"], identities)
    ], dtype=torch.bool)
    pair_groups = probe_groups[pair_probe]
    real_reject = (~accepted)[genuine]
    impostor_accept = accepted[~genuine]
    for _ in range(samples):
        counts = torch.bincount(torch.randint(len(unique_people), (len(unique_people),), generator=generator),
                                minlength=len(unique_people))
        # Pair groups are always the probe person; no fabricated independence from pair count.
        real_rows = genuine
        impostor_rows = ~genuine
        known_rows = known
        unknown_rows = ~known
        replicate = {
            "fnmr": _weighted_mean(real_reject, pair_groups[real_rows], counts),
            "fmr": _weighted_mean(impostor_accept, pair_groups[impostor_rows], counts),
            "rank1": _weighted_mean((ranks == 1)[known_rows].to(torch.float64), probe_groups[known_rows], counts),
            "rank5": _weighted_mean(((ranks > 0) & (ranks <= 5))[known_rows].to(torch.float64),
                                    probe_groups[known_rows], counts) if len(gallery) >= 5 else None,
            "dir": _weighted_mean((probe_accepted & nearest_correct & known)[known_rows].to(torch.float64),
                                  probe_groups[known_rows], counts),
            "fpir": _weighted_mean(probe_accepted[unknown_rows].to(torch.float64), probe_groups[unknown_rows], counts),
        }
        replicate["unknown_rejection"] = None if replicate["fpir"] is None else 1 - replicate["fpir"]
        output.append(replicate)
    return output


def bootstrap_people(databases: dict[str, dict[str, Any]], samples: int = 100,
                     seed: int = 0, confidence: float = .95) -> dict[str, dict[str, Any]]:
    """Bootstrap independent people, preserving all observations within a resampled person.

    Database macro replicates give every database equal weight. Pair/probe observations
    within each database retain their natural protocol weights.
    """
    if not isinstance(samples, int) or samples < 0:
        raise ValueError("bootstrap samples must be a nonnegative integer")
    if not 0 < confidence < 1:
        raise ValueError("bootstrap confidence must lie in (0,1)")
    if not samples:
        return {}
    names = ["fmr", "fnmr", "rank1", "rank5", "dir", "fpir", "unknown_rejection"]
    replicates: dict[str, list[dict[str, float | None]]] = {}
    for database in sorted(databases):
        digest = hashlib.blake2b(database.encode(), digest_size=8).digest()
        db_seed = (seed + int.from_bytes(digest, "little")) % 2**64
        replicates[database] = _database_replicates(databases[database], samples, db_seed)
    result: dict[str, dict[str, Any]] = {}
    # Store macro means as ordinary replicate dictionaries for shared quantile handling.
    macro_rows = [{name: sum(values) / len(values) if (values := [rows[i][name] for rows in replicates.values()
                                                                  if rows[i][name] is not None]) else None
                   for name in names} for i in range(samples)]
    all_rows = {**replicates, "macro": macro_rows}
    for database, rows in all_rows.items():
        intervals = {}
        for name in names:
            values = [row[name] for row in rows if row[name] is not None]
            if not values:
                continue
            tensor = torch.tensor(values, dtype=torch.float64)
            lower = float(torch.quantile(tensor, (1 - confidence) / 2))
            upper = float(torch.quantile(tensor, 1 - (1 - confidence) / 2))
            intervals[name] = {"lower": lower, "upper": upper, "confidence": confidence,
                               "samples": samples, "unit": "person", "method": "cluster_bootstrap"}
        result[database] = intervals
    return result
