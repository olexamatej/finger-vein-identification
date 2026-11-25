"""Metrics and validation-only calibration on externally supplied protocols."""
import json
import math
from pathlib import Path

import torch

from src.artifacts import sha256, value_hash, write_text_once, write_torch_once
from src.caching import sha256_bytes
from src.statistics import bootstrap_people, cmc_curve, open_set_curve, verification_curve

RATES = ("fmr", "fnmr", "rank1", "rank5", "dir", "fpir", "unknown_rejection", "eer")
BOOTSTRAP_RATES = tuple(key for key in RATES if key != "eer")


def _check_protocol(bundle):
    if bundle.get("split") not in ("val", "test"):
        raise ValueError("Protocol split must be val or test")
    for key in ("protocol_id", "preprocessing_id"):
        if not isinstance(bundle.get(key), str) or not bundle[key]:
            raise ValueError(f"Protocol needs a nonempty {key}")
    if not bundle.get("databases"):
        raise ValueError("Protocol has no databases")


def _scores(protocol):
    gallery, probes = protocol["gallery"], protocol["probes"]
    for part in (gallery, probes):
        z = part["embeddings"].detach().cpu().double()
        ids, keys = part["identities"], part["sample_keys"]
        if z.ndim != 2 or not len(z) or len(z) != len(ids) or len(z) != len(keys):
            raise ValueError("Embeddings, identities, and sample_keys must have matching nonempty rows")
        if any(not isinstance(value, str) or not value for value in (*ids, *keys)):
            raise ValueError("Identities and sample keys must be nonempty strings")
        if len(set(keys)) != len(keys):
            raise ValueError("Sample keys must be unique within a protocol partition")
        if not torch.isfinite(z).all() or not torch.allclose(z.norm(dim=1), torch.ones(len(z), dtype=z.dtype), atol=1e-5):
            raise ValueError("Embeddings must be finite and L2-normalized")
    if set(gallery["sample_keys"]) & set(probes["sample_keys"]):
        raise ValueError("Gallery and probe acquisitions must be disjoint")
    if "pixel_sha256" in gallery and set(gallery["pixel_sha256"]) & set(probes["pixel_sha256"]):
        raise ValueError("Gallery/probe decoded pixels overlap")
    if "people" in gallery:
        enrolled = set(gallery["people"])
        if any(person in enrolled for identity, person in zip(probes["identities"], probes["people"])
               if identity not in gallery["identities"]):
            raise ValueError("Unknown fingers must belong to unknown people")
    if len(set(gallery["identities"])) != len(gallery["identities"]):
        raise ValueError("Use one gallery acquisition per finger identity")
    g, p = gallery["embeddings"].cpu().double(), probes["embeddings"].cpu().double()
    if g.shape[1] != p.shape[1]:
        raise ValueError("Gallery and probe embedding widths differ")
    pairs = protocol["pairs"]
    if not isinstance(pairs, torch.Tensor) or pairs.dtype != torch.int64 or pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
        raise ValueError("Supply int64 verification pairs shaped [N,2]: probe index, gallery index")
    pairs = pairs.cpu()
    if (pairs < 0).any() or (pairs[:, 0] >= len(p)).any() or (pairs[:, 1] >= len(g)).any():
        raise ValueError("Verification pair index outside gallery/probe")
    if len(torch.unique(pairs, dim=0)) != len(pairs):
        raise ValueError("Verification pairs must not contain duplicates")
    scores = (p @ g.T).clamp(-1, 1)
    genuine = torch.tensor([probes["identities"][i] == gallery["identities"][j] for i, j in pairs.tolist()])
    return scores, scores[pairs[:, 0], pairs[:, 1]], genuine


def calibrate_threshold(impostor_scores, target_fmr):
    """Highest permitted acceptance count, with conservative ties; accept >=."""
    scores = torch.as_tensor(impostor_scores, dtype=torch.float64).flatten()
    if not len(scores) or not torch.isfinite(scores).all():
        raise ValueError("Calibration requires nonempty finite impostor scores")
    if not math.isfinite(target_fmr) or not 0 <= target_fmr < 1:
        raise ValueError("target_fmr must be in [0,1)")
    allowed = math.floor(target_fmr * len(scores))
    boundary = scores.sort(descending=True).values[allowed].item()
    threshold = math.nextafter(boundary, math.inf)
    false_accepts = int((scores >= threshold).sum())
    return {"threshold": threshold, "target_fmr": target_fmr,
            "achieved_fmr": false_accepts / len(scores), "false_accepts": false_accepts,
            "impostor_pairs": len(scores), "fmr_resolution": 1 / len(scores)}


def calibrate(bundle, checkpoint_sha256: str, target_fmr, *, extra_target_fmrs=()):
    _check_protocol(bundle)
    if bundle["split"] != "val":
        raise ValueError("Calibration accepts validation protocols only; test calibration is forbidden")
    thresholds = {}
    extra_fmrs = [float(f) for f in extra_target_fmrs if float(f) != float(target_fmr)]
    extra_points = {f"{fmr:g}": {} for fmr in extra_fmrs}
    for database, protocol in bundle["databases"].items():
        _, pair_scores, genuine = _scores(protocol)
        if not genuine.any():
            raise ValueError(f"{database}: calibration requires genuine verification pairs too")
        impostors = pair_scores[~genuine]
        thresholds[database] = calibrate_threshold(impostors, target_fmr)
        for fmr in extra_fmrs:
            extra_points[f"{fmr:g}"][database] = calibrate_threshold(impostors, fmr)
    artifact = {"version": 1, "split": "val", "checkpoint_sha256": checkpoint_sha256,
                "protocol_id": bundle["protocol_id"], "preprocessing_id": bundle["preprocessing_id"],
                "score_convention": "cosine_accept_ge", "databases": thresholds}
    if extra_points:
        artifact["extra_operating_points"] = extra_points
    return artifact


def load_calibration(path, checkpoint_sha256: str, *, preprocessing_id=None, file_sha256=None):
    content = Path(path).read_bytes()
    if file_sha256 is not None and sha256_bytes(content) != file_sha256:
        raise ValueError("Saved calibration differs from the frozen final-test bytes")
    artifact = json.loads(content)
    check_calibration(artifact, checkpoint_sha256, preprocessing_id)
    return artifact


def check_calibration(artifact, checkpoint_sha256, preprocessing_id=None):
    if artifact.get("version") != 1 or artifact.get("split") != "val" or artifact.get("score_convention") != "cosine_accept_ge":
        raise ValueError("Unsupported calibration artifact or non-validation calibration")
    if artifact["checkpoint_sha256"] != checkpoint_sha256:
        raise ValueError("Calibration belongs to a different checkpoint")
    if preprocessing_id is not None and artifact["preprocessing_id"] != preprocessing_id:
        raise ValueError("Calibration preprocessing does not match evaluation")
    if not artifact.get("databases") or any(not math.isfinite(v["threshold"]) for v in artifact["databases"].values()):
        raise ValueError("Calibration must contain finite per-database thresholds")


def _operating_point_rates(pair_scores, genuine, nearest_scores, known, nearest_correct, threshold):
    pair_accepted = pair_scores >= threshold
    probe_accepted = nearest_scores >= threshold
    genuine_count, impostor_count = int(genuine.sum()), int((~genuine).sum())
    known_count, unknown_count = int(known.sum()), int((~known).sum())
    unknown_accepts = int((probe_accepted & ~known).sum())
    return {
        "threshold": threshold,
        "fmr": int((pair_accepted & ~genuine).sum()) / impostor_count if impostor_count else None,
        "fnmr": int(((~pair_accepted) & genuine).sum()) / genuine_count if genuine_count else None,
        "dir": int((probe_accepted & nearest_correct).sum()) / known_count if known_count else None,
        "fpir": unknown_accepts / unknown_count if unknown_count else None,
        "unknown_rejection": 1 - unknown_accepts / unknown_count if unknown_count else None,
    }


def _raw_metrics(protocol, threshold, *, include_curves=True, include_eer=True, extra_thresholds=None):
    """Materialize compact pair/rank facts once; all reported rates derive from them."""
    scores, pair_scores, genuine = _scores(protocol)
    gallery, probes = protocol["gallery"], protocol["probes"]
    gallery_ids, probe_ids = gallery["identities"], probes["identities"]
    pairs = protocol["pairs"].cpu()
    # Identity ordering makes exact cosine ties deterministic.
    order = sorted(range(len(gallery_ids)), key=lambda i: gallery_ids[i])
    ranked_positions = torch.argsort(scores[:, order], descending=True, stable=True)
    correct_rank = torch.tensor([[gallery_ids[order[j]] == identity for j in row]
                                 for identity, row in zip(probe_ids, ranked_positions.tolist())])
    known = torch.tensor([identity in gallery_ids for identity in probe_ids])
    rank_numbers = torch.zeros(len(probe_ids), dtype=torch.long)
    for index in torch.nonzero(known).flatten().tolist():
        rank_numbers[index] = int(torch.nonzero(correct_rank[index]).flatten()[0]) + 1
    nearest_scores = scores.max(dim=1).values
    nearest_indices = ranked_positions[:, 0].tolist()
    nearest_identities = [gallery_ids[order[position]] for position in nearest_indices]
    probe_accepted = nearest_scores >= threshold
    pair_accepted = pair_scores >= threshold
    people = probes.get("people")
    raw = {
        "probes": {**{key: value for key, value in probes.items() if key != "embeddings"},
                   "people": people, "ranks": rank_numbers, "accepted": probe_accepted,
                   "nearest_identities": nearest_identities, "nearest_scores": nearest_scores},
        "gallery": {key: value for key, value in gallery.items() if key != "embeddings"},
        "pairs": {"probe": pairs[:, 0], "gallery": pairs[:, 1], "scores": pair_scores,
                  "genuine": genuine, "accepted": pair_accepted},
    }
    genuine_count, impostor_count = int(genuine.sum()), int((~genuine).sum())
    false_accepts = int((pair_accepted & ~genuine).sum())
    false_rejects = int(((~pair_accepted) & genuine).sum())
    known_count, unknown_count = int(known.sum()), int((~known).sum())
    rank1_count = int(((rank_numbers == 1) & known).sum())
    unknown_accepts = int((probe_accepted & ~known).sum())
    nearest_correct = torch.tensor([nearest == identity and enrolled
                                    for nearest, identity, enrolled in zip(nearest_identities, probe_ids, known.tolist())])
    statistics = (verification_curve(pair_scores, genuine, include_curves=include_curves)
                  if include_eer and genuine_count and impostor_count else {})
    metrics = {
        "threshold": threshold, "gallery_size": len(gallery_ids),
        "genuine_pairs": genuine_count, "impostor_pairs": impostor_count,
        "false_accepts": false_accepts, "false_rejects": false_rejects,
        "fmr": false_accepts / impostor_count if impostor_count else None,
        "fnmr": false_rejects / genuine_count if genuine_count else None,
        "fmr_resolution": 1 / impostor_count if impostor_count else None,
        "known_probes": known_count, "unknown_probes": unknown_count,
        "rank1": rank1_count / known_count if known_count else None,
        "rank5": int(((rank_numbers <= 5) & known).sum()) / known_count
        if known_count and len(gallery_ids) >= 5 else None,
        "dir": int((probe_accepted & nearest_correct).sum()) / known_count if known_count else None,
        "unknown_accepted": unknown_accepts,
        "fpir": unknown_accepts / unknown_count if unknown_count else None,
        "unknown_rejection": 1 - unknown_accepts / unknown_count if unknown_count else None,
        "eer": statistics.get("eer"), "eer_threshold": statistics.get("eer_threshold"),
        "fnmr_resolution": 1 / genuine_count if genuine_count else None,
        "independent_probe_people": len(set(people)) if people is not None else None,
    }
    if include_curves:
        metrics.update(roc=statistics.get("roc"), det=statistics.get("det"),
                       cmc=cmc_curve(rank_numbers, len(gallery_ids)))
    if known_count and unknown_count:
        os_stats = open_set_curve(nearest_scores, known, nearest_correct, include_curve=include_curves)
        if os_stats:
            metrics["dir_at_fpir_05"] = os_stats["dir_at_fpir_05"]
            metrics["dir_at_fpir_01"] = os_stats["dir_at_fpir_01"]
            if include_curves and "fpir" in os_stats:
                metrics["open_set_curve"] = {
                    "fpir": os_stats["fpir"], "dir": os_stats["dir"], "threshold": os_stats["threshold"],
                }
    if extra_thresholds:
        metrics["operating_points"] = {
            label: _operating_point_rates(pair_scores, genuine, nearest_scores, known, nearest_correct, extra_t)
            for label, extra_t in sorted(extra_thresholds.items())
        }
    return metrics, raw


def _macro(results):
    macro = {}
    for key in RATES:
        values = [result[key] for result in results.values() if result[key] is not None]
        macro[key] = sum(values) / len(values) if values else None
    for key in ("dir_at_fpir_05", "dir_at_fpir_01"):
        values = [result[key] for result in results.values() if result.get(key) is not None]
        if values:
            macro[key] = sum(values) / len(values)
    point_labels = sorted({label for result in results.values() for label in result.get("operating_points", {})})
    if point_labels:
        macro["operating_points"] = {}
        for label in point_labels:
            macro["operating_points"][label] = {
                key: (sum(vals) / len(vals) if (vals := [
                    r["operating_points"][label][key] for r in results.values()
                    if label in r.get("operating_points", {}) and r["operating_points"][label].get(key) is not None
                ]) else None)
                for key in ("fmr", "fnmr", "dir", "fpir", "unknown_rejection")
            }
    curves = [result["cmc"] for result in results.values() if result.get("cmc")]
    if curves:
        width = max(map(len, curves))
        macro["cmc"] = [sum(curve[min(rank, len(curve) - 1)] for curve in curves) / len(curves)
                        for rank in range(width)]
    else:
        macro["cmc"] = []
    return macro


def evaluate_with_scores(bundle, calibration, checkpoint_sha256: str, *, bootstrap=0, bootstrap_seed=0,
                         include_curves=True, include_eer=True):
    _check_protocol(bundle)
    check_calibration(calibration, checkpoint_sha256, bundle["preprocessing_id"])
    missing = bundle["databases"].keys() - calibration["databases"].keys()
    if missing:
        raise ValueError(f"No calibrated thresholds for databases: {sorted(missing)}")
    extra_cal = calibration.get("extra_operating_points", {})
    results, raw = {}, {}
    for database, protocol in bundle["databases"].items():
        extra_thresholds = {
            label: per_db[database]["threshold"]
            for label, per_db in extra_cal.items()
            if database in per_db
        }
        results[database], raw[database] = _raw_metrics(
            protocol, calibration["databases"][database]["threshold"],
            include_curves=include_curves, include_eer=include_eer,
            extra_thresholds=extra_thresholds or None)
    uncertainty = (bootstrap_people(raw, samples=bootstrap, seed=bootstrap_seed)
                   if all(value["probes"]["people"] is not None for value in raw.values()) else {})
    for database, intervals in uncertainty.items():
        target = results.get(database)
        if target is not None:
            target["uncertainty"] = intervals
    macro = _macro(results)
    if "macro" in uncertainty:
        macro["uncertainty"] = uncertainty["macro"]
    result = {"split": bundle["split"], "protocol_id": bundle["protocol_id"],
              "calibration_protocol_id": calibration["protocol_id"],
              "calibration_sha256": value_hash(calibration),
              "checkpoint_sha256": checkpoint_sha256, "preprocessing_id": bundle["preprocessing_id"],
              "databases": results, "macro": macro}
    return result, raw


def evaluate(bundle, calibration, checkpoint_sha256: str, **kwargs):
    result, _ = evaluate_with_scores(bundle, calibration, checkpoint_sha256, **kwargs)
    return result


def write_raw_scores(path, result, raw):
    """Publish immutable model/protocol-bound pair and rank facts for downstream plots."""
    payload = {"version": 1, "checkpoint_sha256": result["checkpoint_sha256"],
               "protocol_id": result["protocol_id"],
               "calibration_protocol_id": result["calibration_protocol_id"],
               "calibration_sha256": result["calibration_sha256"],
               "preprocessing_id": result["preprocessing_id"], "split": result["split"],
               "score_convention": "cosine_accept_ge", "databases": raw}
    path = Path(path)
    if not path.exists():
        try:
            write_torch_once(path, payload)
        except FileExistsError:
            pass
        else:
            return {"path": str(path), "sha256": sha256(path)}
    existing = torch.load(path, map_location="cpu", weights_only=True)
    if not _same_scores(existing, payload):
        raise ValueError(f"Raw-score artifact differs in provenance or contents: {path}")
    return {"path": str(path), "sha256": sha256(path)}


def _same_scores(left, right):
    if isinstance(right, dict):
        return (isinstance(left, dict) and left.keys() == right.keys()
                and all(_same_scores(left[key], value) for key, value in right.items()))
    if isinstance(right, torch.Tensor):
        return isinstance(left, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    return left == right


def write_result(path, result):
    """Exclusive atomic writes keep calibration and report artifacts immutable."""
    write_text_once(path, json.dumps(result, indent=2, allow_nan=False) + "\n")


def embed_protocol(model, bundle, *, profile=False):
    """Prepare/encode through the same bounded interface used by enrollment."""
    from src.data import ManifestDataset
    from src.extraction import extract
    _check_protocol(bundle)
    databases = {}
    telemetry = {}
    for database, protocol in bundle["databases"].items():
        partitions = {}
        for name in ("gallery", "probes"):
            part = protocol[name]
            if "embeddings" in part:
                raise ValueError("Model validation requires image tensors, not cached embeddings from another model")
            source = (ManifestDataset(part["rows"], bundle["data_root"], model.preprocessing)
                      if "rows" in part else part["images"])
            prepared = extract(model, source, profile=profile)
            if not isinstance(source, torch.Tensor) and prepared["preprocessing_id"] != bundle["preprocessing_id"]:
                raise ValueError("Raw protocol preprocessing_id does not match checkpoint preprocessing")
            partitions[name] = {key: value for key, value in part.items() if key not in ("images", "rows")}
            partitions[name]["embeddings"] = prepared["embeddings"]
            if profile:
                for key, value in prepared["telemetry"].items():
                    if key.endswith("_seconds") or key in ("images",):
                        telemetry[key] = telemetry.get(key, 0) + value
        databases[database] = {**protocol, **partitions}
    result = {**bundle, "databases": databases}
    if profile:
        telemetry.update(scope="Summed gallery/probe recorded stages, not end-to-end wall time",
                         synchronization="CUDA synchronization around transfer and encode; other devices execute synchronously")
        result["telemetry"] = telemetry
    return result


def evaluate_occlusion(model, bundle, clean_embeddings, calibration, checkpoint_sha256, occlusion):
    """Score five reproducible placements against the already embedded clean gallery."""
    from src.data import ManifestDataset
    from src.extraction import extract

    placements = []
    for placement in range(5):
        databases, coverage = {}, {}
        for database, protocol in bundle["databases"].items():
            clean = clean_embeddings["databases"][database]
            probes = ManifestDataset(protocol["probes"]["rows"], bundle["data_root"], model.preprocessing)
            prepared = extract(model, probes, occlusion=occlusion, placement=placement)
            databases[database] = {**clean, "probes": {
                **clean["probes"], "embeddings": prepared["embeddings"]}}
            percents = prepared["covered_percent"]
            coverage[database] = {"mean": sum(percents) / len(percents),
                                  "min": min(percents), "max": max(percents)}
        result = evaluate({**clean_embeddings, "databases": databases}, calibration, checkpoint_sha256,
                          include_curves=False)
        placements.append({"placement": placement, "covered_percent": coverage,
                           "databases": result["databases"], "macro": result["macro"]})
    mean_macro = {}
    for metric in RATES:
        values = [row["macro"][metric] for row in placements if row["macro"][metric] is not None]
        mean_macro[metric] = sum(values) / len(values) if values else None
    return {"method": "rectangle-occlusion-v1", "requested_percent": occlusion.percent,
            "rectangles": occlusion.rectangles, "seed": occlusion.seed,
            "mean_macro": mean_macro, "placements": placements}


def evaluate_occlusion_grid(model, bundle, clean_embeddings, calibration, checkpoint_sha256,
                            *, percentages=(10, 25, 40, 60), seed=42):
    """Run the complete frozen block/scattered severity grid with clean galleries."""
    from src.occlusion import RectangleOcclusion
    if sorted(percentages) != [10, 25, 40, 60]:
        raise ValueError("Required occlusion severities are exactly 10, 25, 40, 60 percent")
    conditions = []
    for name, rectangles in (("block", 1), ("scattered", 5)):
        for percent in percentages:
            variant = evaluate_occlusion(model, bundle, clean_embeddings, calibration, checkpoint_sha256,
                                         RectangleOcclusion(percent, rectangles, seed))
            conditions.append({"type": name, "percent": percent, "rectangles": rectangles, **variant})
    return {"version": 1, "clean_gallery_unchanged": True, "calibration_unchanged": True,
            "placement_count": 5, "conditions": conditions}


def make_validator(bundle, target_fmr, calibration_bundle=None):
    """Use the current model on a fixed validation protocol for best.pt selection."""
    _check_protocol(bundle)
    if bundle["split"] != "val":
        raise ValueError("Training validation must use split=val")

    if bundle.get("protocol_kind") == "open":
        raise ValueError("Checkpoint selection needs a closed-set validation protocol")
    calibration_bundle = calibration_bundle if calibration_bundle is not None else bundle
    _check_protocol(calibration_bundle)
    if calibration_bundle["split"] != "val" or calibration_bundle.get("protocol_kind") == "open":
        raise ValueError("Calibration pool must be closed-set validation")
    shared = bundle["protocol_id"] == calibration_bundle["protocol_id"]
    if not shared:
        for db in bundle["databases"]:
            selection_people = set(bundle["databases"][db]["probes"]["people"])
            calibration_people = set(calibration_bundle["databases"][db]["probes"]["people"])
            if selection_people & calibration_people:
                raise ValueError("Separate validation pools must be person-disjoint")

    def validate(model):
        import time
        started = time.perf_counter()
        embeddings = embed_protocol(model, bundle, profile=True)
        calibration_embeddings = embeddings if shared else embed_protocol(model, calibration_bundle, profile=True)
        telemetry = {"selection": embeddings.get("telemetry", {}),
                     "calibration_shared": shared, "calibration": calibration_embeddings.get("telemetry", {})}
        calibration = calibrate(calibration_embeddings, "current-training-model", target_fmr)
        result = evaluate(embeddings, calibration, "current-training-model",
                          include_curves=False, include_eer=True)
        metrics = result["macro"]
        if any(row[key] is None for row in result["databases"].values() for key in ("fnmr", "rank1")):
            raise ValueError("Each validation database needs genuine pairs and known probes")
        telemetry["wall_seconds"] = time.perf_counter() - started
        validate.last_telemetry = telemetry
        return {key: metrics[key] for key in ("fnmr", "fmr", "eer", "rank1")}

    validate.metadata = {key: bundle[key] for key in ("protocol_id", "preprocessing_id")}
    validate.metadata.update(target_fmr=target_fmr, calibration_protocol_id=calibration_bundle["protocol_id"],
                             selection_calibration_pool="shared" if shared else "disjoint")
    return validate
