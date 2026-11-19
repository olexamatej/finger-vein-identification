"""Metrics and validation-only calibration on externally supplied protocols."""
import json
import math
from pathlib import Path

import torch

RATES = ("fmr", "fnmr", "rank1", "rank5", "dir", "fpir", "unknown_rejection")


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


def calibrate(bundle, checkpoint_sha256: str, target_fmr):
    _check_protocol(bundle)
    if bundle["split"] != "val":
        raise ValueError("Calibration accepts validation protocols only; test calibration is forbidden")
    thresholds = {}
    for database, protocol in bundle["databases"].items():
        _, pair_scores, genuine = _scores(protocol)
        if not genuine.any():
            raise ValueError(f"{database}: calibration requires genuine verification pairs too")
        thresholds[database] = calibrate_threshold(pair_scores[~genuine], target_fmr)
    return {"version": 1, "split": "val", "checkpoint_sha256": checkpoint_sha256,
            "protocol_id": bundle["protocol_id"], "preprocessing_id": bundle["preprocessing_id"],
            "score_convention": "cosine_accept_ge", "databases": thresholds}


def load_calibration(path, checkpoint_sha256: str, *, preprocessing_id=None):
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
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


def _metrics(protocol, threshold):
    scores, pair_scores, genuine = _scores(protocol)
    gallery_ids, probe_ids = protocol["gallery"]["identities"], protocol["probes"]["identities"]
    # Identity ordering makes exact cosine ties deterministic.
    order = sorted(range(len(gallery_ids)), key=lambda i: gallery_ids[i])
    ranks = torch.argsort(scores[:, order], descending=True, stable=True)
    known = torch.tensor([identity in gallery_ids for identity in probe_ids])
    correct_rank = torch.tensor([[gallery_ids[order[j]] == identity for j in row]
                                 for identity, row in zip(probe_ids, ranks.tolist())])
    accepted = scores.max(dim=1).values >= threshold
    genuine_count, impostor_count = int(genuine.sum()), int((~genuine).sum())
    false_accepts = int(((pair_scores >= threshold) & ~genuine).sum())
    false_rejects = int(((pair_scores < threshold) & genuine).sum())
    known_count, unknown_count = int(known.sum()), int((~known).sum())
    rank1_count = int((correct_rank[:, 0] & known).sum())
    unknown_accepts = int((accepted & ~known).sum())
    return {
        "threshold": threshold, "gallery_size": len(gallery_ids),
        "genuine_pairs": genuine_count, "impostor_pairs": impostor_count,
        "false_accepts": false_accepts, "false_rejects": false_rejects,
        "fmr": false_accepts / impostor_count if impostor_count else None,
        "fnmr": false_rejects / genuine_count if genuine_count else None,
        "fmr_resolution": 1 / impostor_count if impostor_count else None,
        "known_probes": known_count, "unknown_probes": unknown_count,
        "rank1": rank1_count / known_count if known_count else None,
        "rank5": float(correct_rank[known, :5].any(dim=1).double().mean()) if known_count and len(gallery_ids) >= 5 else None,
        "dir": int((accepted & correct_rank[:, 0] & known).sum()) / known_count if known_count else None,
        "unknown_accepted": unknown_accepts,
        "fpir": unknown_accepts / unknown_count if unknown_count else None,
        "unknown_rejection": 1 - unknown_accepts / unknown_count if unknown_count else None,
    }


def evaluate(bundle, calibration, checkpoint_sha256: str):
    _check_protocol(bundle)
    check_calibration(calibration, checkpoint_sha256, bundle["preprocessing_id"])
    missing = bundle["databases"].keys() - calibration["databases"].keys()
    if missing:
        raise ValueError(f"No calibrated thresholds for databases: {sorted(missing)}")
    results = {database: _metrics(protocol, calibration["databases"][database]["threshold"])
               for database, protocol in bundle["databases"].items()}
    macro = {}
    for key in RATES:
        values = [result[key] for result in results.values() if result[key] is not None]
        macro[key] = sum(values) / len(values) if values else None
    return {"split": bundle["split"], "protocol_id": bundle["protocol_id"],
            "calibration_protocol_id": calibration["protocol_id"],
            "checkpoint_sha256": checkpoint_sha256, "preprocessing_id": bundle["preprocessing_id"],
            "databases": results, "macro": macro}


def write_result(path, result):
    """Exclusive writes keep calibration and report artifacts from being replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


def embed_protocol(model, bundle):
    """Prepare/encode through the same bounded interface used by enrollment."""
    from src.data import ManifestDataset
    from src.extraction import extract
    _check_protocol(bundle)
    databases = {}
    for database, protocol in bundle["databases"].items():
        partitions = {}
        for name in ("gallery", "probes"):
            part = protocol[name]
            if "embeddings" in part:
                raise ValueError("Model validation requires image tensors, not cached embeddings from another model")
            source = (ManifestDataset(part["rows"], bundle["data_root"], model.preprocessing)
                      if "rows" in part else part["images"])
            prepared = extract(model, source)
            if not isinstance(source, torch.Tensor) and prepared["preprocessing_id"] != bundle["preprocessing_id"]:
                raise ValueError("Raw protocol preprocessing_id does not match checkpoint preprocessing")
            partitions[name] = {key: value for key, value in part.items() if key not in ("images", "rows")}
            partitions[name]["embeddings"] = prepared["embeddings"]
        databases[database] = {**protocol, **partitions}
    return {**bundle, "databases": databases}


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
        result = evaluate({**clean_embeddings, "databases": databases}, calibration, checkpoint_sha256)
        placements.append({"placement": placement, "covered_percent": coverage,
                           "databases": result["databases"], "macro": result["macro"]})
    mean_macro = {}
    for metric in RATES:
        values = [row["macro"][metric] for row in placements if row["macro"][metric] is not None]
        mean_macro[metric] = sum(values) / len(values) if values else None
    return {"method": "rectangle-occlusion-v1", "requested_percent": occlusion.percent,
            "rectangles": occlusion.rectangles, "seed": occlusion.seed,
            "mean_macro": mean_macro, "placements": placements}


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
        embeddings = embed_protocol(model, bundle)
        calibration_embeddings = embeddings if shared else embed_protocol(model, calibration_bundle)
        calibration = calibrate(calibration_embeddings, "current-training-model", target_fmr)
        result = evaluate(embeddings, calibration, "current-training-model")
        metrics = result["macro"]
        if any(row[key] is None for row in result["databases"].values() for key in ("fnmr", "rank1")):
            raise ValueError("Each validation database needs genuine pairs and known probes")
        return {key: metrics[key] for key in ("fnmr", "rank1", "fmr")}

    validate.metadata = {key: bundle[key] for key in ("protocol_id", "preprocessing_id")}
    validate.metadata.update(target_fmr=target_fmr, calibration_protocol_id=calibration_bundle["protocol_id"],
                             selection_calibration_pool="shared" if shared else "disjoint")
    return validate
