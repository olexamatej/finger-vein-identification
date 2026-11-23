"""Embedding extraction, gallery enrollment, and cosine matching."""
import hashlib
import json
import math
from pathlib import Path

import torch

from src.artifacts import value_hash, write_text_once, write_torch_once
from src.checkpoints import load_model
from src.preprocessing import preprocessing_id as preprocessing_fingerprint
from src.extraction import encode, encode_images, extract


def checkpoint_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save_gallery(checkpoint, output, embeddings, identities, *, database, preprocessing_id, protocol_id=None, people=None):
    if not isinstance(database, str) or not database.strip():
        raise ValueError("Enrollment requires an explicit database")
    if not identities or len(embeddings) != len(identities):
        raise ValueError("Gallery needs matching nonempty embeddings and identities")
    order = sorted(range(len(identities)), key=lambda i: identities[i])
    gallery = {"checkpoint_sha256": checkpoint_hash(checkpoint), "preprocessing_id": preprocessing_id,
               "database": database, "protocol_id": protocol_id,
               "identities": [identities[i] for i in order], "embeddings": embeddings[order]}
    if people is not None:
        gallery["people"] = [people[i] for i in order]
    write_torch_once(output, gallery)
    return gallery


def enroll(checkpoint, batches, output, *, device="cpu", preprocessing_id=None, database=None, protocol_id=None, extraction_batch_size=None):
    model, _ = load_model(checkpoint, device, extraction_batch_size=extraction_batch_size)
    embeddings, identities = [], []
    for images, ids in batches:
        if len(images) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("Each gallery image needs a stable, nonempty string identity")
        prepared = extract(model, images)
        if not isinstance(images, torch.Tensor):
            if preprocessing_id is not None and preprocessing_id != prepared["preprocessing_id"]:
                raise ValueError("Raw image preprocessing_id must match the checkpoint transform")
            preprocessing_id = prepared["preprocessing_id"]
        embeddings.append(prepared["embeddings"])
        identities.extend(ids)
    if not embeddings:
        raise ValueError("Gallery is empty")
    return _save_gallery(checkpoint, output, torch.cat(embeddings), identities, database=database,
                         preprocessing_id=preprocessing_id or preprocessing_fingerprint(model.preprocessing), protocol_id=protocol_id)


def _match_details(checkpoint, images, gallery_path, *, threshold=None, device="cpu",
                   calibration_path=None, database=None, preprocessing_id=None, extraction_batch_size=None,
                   explanation_dir=None, score_explanation=False):
    """Nearest enrolled finger; optional externally calibrated acceptance threshold.

    threshold=None performs closed-set matching. A numeric threshold enables
    rejection (identity=None). Calibrate outside this function, on validation only.
    """
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("Cosine threshold must be finite (values above 1 reject all probes)")
    gallery = torch.load(gallery_path, map_location="cpu", weights_only=True)
    if not gallery.get("database"):
        raise ValueError("Gallery has no bound database; enroll it again")
    if gallery["checkpoint_sha256"] != checkpoint_hash(checkpoint):
        raise ValueError("Gallery belongs to a different model checkpoint")
    model, _ = load_model(checkpoint, device, extraction_batch_size=extraction_batch_size)
    prepared = None
    if not isinstance(images, torch.Tensor):
        prepared = encode_images(model, images)
        if preprocessing_id is not None and preprocessing_id != prepared["preprocessing_id"]:
            raise ValueError("Raw image preprocessing_id must match the checkpoint transform")
        preprocessing_id = prepared["preprocessing_id"]
    if preprocessing_id is not None and gallery.get("preprocessing_id") != preprocessing_id:
        raise ValueError("Gallery preprocessing does not match probe preprocessing")
    if database is not None and database != gallery.get("database"):
        raise ValueError("Gallery database does not match the requested database")
    database = database or gallery.get("database")
    operating_point = {"source": "closed_set" if threshold is None else "manual",
                       "threshold": threshold, "database": database}
    if calibration_path is not None:
        from src.evaluation import load_calibration
        if threshold is not None or not gallery.get("database") or not database or not preprocessing_id:
            raise ValueError("Calibrated matching requires database/preprocessing_id and no manual threshold")
        artifact = load_calibration(calibration_path, gallery["checkpoint_sha256"], preprocessing_id=preprocessing_id)
        if database not in artifact["databases"]:
            raise ValueError("No calibration for the requested database")
        threshold = artifact["databases"][database]["threshold"]
        operating_point.update(source="validation_calibration", threshold=threshold,
                               protocol_id=artifact["protocol_id"], calibration_sha256=value_hash(artifact))
    probes = prepared["embeddings"] if prepared is not None else encode(model, images)
    enrolled = gallery["embeddings"]
    if enrolled.ndim != 2 or enrolled.shape[0] != len(gallery["identities"]) or enrolled.shape[1] != probes.shape[1] or not len(enrolled):
        raise ValueError("Invalid gallery shapes")
    if not torch.isfinite(enrolled).all() or not torch.allclose(enrolled.norm(dim=-1), torch.ones(len(enrolled)), atol=1e-5):
        raise ValueError("Gallery embeddings must be finite and normalized")
    scores, indices = (probes.double() @ enrolled.double().T).clamp(-1, 1).max(dim=1)
    explanations = None
    if explanation_dir is not None:
        from src.explain import export_explanations
        if prepared is None:
            raise ValueError("Explanations require raw probe image paths")
        paths = [images] if isinstance(images, (str, Path)) else images
        targets = enrolled[indices] if score_explanation else None
        score_targets = None
        if score_explanation:
            score_targets = [{"identity": gallery["identities"][index], "cosine": score}
                             for index, score in zip(indices.tolist(), scores.tolist())]
        explanations = export_explanations(model, paths, explanation_dir, targets=targets, score_targets=score_targets,
                                           checkpoint_sha256=gallery["checkpoint_sha256"])
    matches = []
    for score, index in zip(scores.tolist(), indices.tolist()):
        identity = gallery["identities"][index]
        accepted = threshold is None or score >= threshold
        result = {"identity": identity if accepted else None, "nearest_identity": identity,
                  "score": score, "accepted": accepted,
                  "decision": "accepted" if accepted else "unknown"}
        if gallery.get("people"):
            result["nearest_person"] = gallery["people"][index]
            result["person"] = gallery["people"][index] if accepted else None
        if prepared is not None:
            index = len(matches)
            result.update(geometry=prepared["geometry"][index],
                          valid_content_pixels=int(prepared["content_masks"][index].sum()),
                          preprocessing_id=prepared["preprocessing_id"])
        if explanations is not None:
            result["explanation"] = explanations[len(matches)]
        matches.append(result)
    return matches, probes, prepared, operating_point


def match(checkpoint, images, gallery_path, **kwargs):
    """Return nearest identities and optional validation-calibrated rejection decisions."""
    matches, _, _, _ = _match_details(checkpoint, images, gallery_path, **kwargs)
    return matches


def predict(checkpoint, images, gallery_path, output, *, explanations=False, explanation_dir=None, **kwargs):
    """One user-facing prediction run with embeddings, decisions, and optional explanations."""
    if isinstance(images, (str, Path)):
        images = [images]
    if not isinstance(images, (list, tuple)) or not images or not all(isinstance(path, (str, Path)) for path in images):
        raise ValueError("Prediction requires nonempty raw image paths")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    explanation_dir = explanation_dir if explanation_dir is not None else output / "explanations" if explanations else None
    matches, embeddings, prepared, operating_point = _match_details(
        checkpoint, images, gallery_path, explanation_dir=explanation_dir, **kwargs)
    artifact = {"version": 1, "checkpoint_sha256": checkpoint_hash(checkpoint),
                "sample_keys": [str(path) for path in images], "embeddings": embeddings,
                "preprocessing_id": prepared["preprocessing_id"]}
    write_torch_once(output / "embeddings.pt", artifact)
    for index, result in enumerate(matches):
        result["embedding"] = {"path": "embeddings.pt", "row": index}
        result["operating_point"] = operating_point
    write_text_once(output / "predictions.json", json.dumps(matches, indent=2, allow_nan=False) + "\n")
    return matches


def enroll_protocol(checkpoint, protocol_path, output, database, *, device="cpu", extraction_batch_size=None,
                    data_root=None, data_manifest=None):
    from src.data import ManifestDataset
    from src.protocols import load_protocol
    model, saved = load_model(checkpoint, device, extraction_batch_size=extraction_batch_size)
    from src.relocation import relocate_data
    config = relocate_data(saved["config"], data_root, data_manifest)
    protocol = load_protocol(protocol_path, config)
    if database not in protocol["databases"]:
        raise ValueError("Database is absent from the enrollment protocol")
    partition = protocol["databases"][database]["gallery"]
    dataset = ManifestDataset(partition["rows"], protocol["data_root"], model.preprocessing)
    prepared = extract(model, dataset)
    return _save_gallery(checkpoint, output, prepared["embeddings"], partition["identities"],
                         database=database, preprocessing_id=prepared["preprocessing_id"],
                         protocol_id=protocol["protocol_id"], people=partition["people"])
