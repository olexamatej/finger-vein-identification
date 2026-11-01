"""Embedding extraction, gallery enrollment, and cosine matching."""
import hashlib
import math
from pathlib import Path

import torch

from src.checkpoints import load_model
from src.preprocessing import prepare_images, preprocessing_id as preprocessing_fingerprint


def checkpoint_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def encode(model, images: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
    if batch_size < 1 or len(images) == 0:
        raise ValueError("Provide nonempty images and a positive batch_size")
    model.eval()
    device = next(model.parameters()).device
    embeddings = torch.cat([model.encode(batch.to(device)).cpu() for batch in images.split(batch_size)])
    if not torch.isfinite(embeddings).all():
        raise ValueError("Nonfinite embeddings")
    return embeddings


def encode_images(model, images, batch_size=64) -> dict:
    """PIL images/paths -> embeddings plus deterministic masks and geometry."""
    tensors, masks, geometry = prepare_images(images, model.preprocessing)
    return {"embeddings": encode(model, tensors, batch_size), "content_masks": masks,
            "geometry": geometry, "preprocessing_id": preprocessing_fingerprint(model.preprocessing)}


def enroll(checkpoint, batches, output, *, device="cpu", preprocessing_id=None, database=None, protocol_id=None) -> dict:
    """Batches contain image tensors or raw paths/PIL images, plus stable finger IDs."""
    model, _ = load_model(checkpoint, device)
    if not isinstance(database, str) or not database.strip():
        raise ValueError("Enrollment requires an explicit database")
    embeddings, identities = [], []
    for images, ids in batches:
        if len(images) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("Each gallery image needs a stable, nonempty string identity")
        if isinstance(images, torch.Tensor):
            embeddings.append(encode(model, images))
        else:
            prepared = encode_images(model, images)
            if preprocessing_id is not None and preprocessing_id != prepared["preprocessing_id"]:
                raise ValueError("Raw image preprocessing_id must match the checkpoint transform")
            preprocessing_id = prepared["preprocessing_id"]
            embeddings.append(prepared["embeddings"])
        identities.extend(ids)
    if not identities:
        raise ValueError("Gallery is empty")
    preprocessing_id = preprocessing_id or preprocessing_fingerprint(model.preprocessing)
    # Sorting defines tie-breaking independently of enrollment batch order.
    order = sorted(range(len(identities)), key=lambda i: identities[i])
    gallery = {"checkpoint_sha256": checkpoint_hash(checkpoint), "preprocessing_id": preprocessing_id, "database": database, "protocol_id": protocol_id,
               "identities": [identities[i] for i in order],
               "embeddings": torch.cat(embeddings)[order]}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(gallery, output)
    return gallery


def match(checkpoint, images, gallery_path, *, threshold=None, device="cpu",
          calibration_path=None, database=None, preprocessing_id=None) -> list[dict]:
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
    model, _ = load_model(checkpoint, device)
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
    if calibration_path is not None:
        from src.evaluation import load_calibration
        if threshold is not None or not gallery.get("database") or not database or not preprocessing_id:
            raise ValueError("Calibrated matching requires database/preprocessing_id and no manual threshold")
        artifact = load_calibration(calibration_path, gallery["checkpoint_sha256"], preprocessing_id=preprocessing_id)
        if database not in artifact["databases"]:
            raise ValueError("No calibration for the requested database")
        threshold = artifact["databases"][database]["threshold"]
    probes = prepared["embeddings"] if prepared is not None else encode(model, images)
    enrolled = gallery["embeddings"]
    if enrolled.ndim != 2 or enrolled.shape[0] != len(gallery["identities"]) or enrolled.shape[1] != probes.shape[1] or not len(enrolled):
        raise ValueError("Invalid gallery shapes")
    if not torch.isfinite(enrolled).all() or not torch.allclose(enrolled.norm(dim=-1), torch.ones(len(enrolled)), atol=1e-5):
        raise ValueError("Gallery embeddings must be finite and normalized")
    scores, indices = (probes.double() @ enrolled.double().T).clamp(-1, 1).max(dim=1)
    matches = []
    for score, index in zip(scores.tolist(), indices.tolist()):
        identity = gallery["identities"][index]
        accepted = threshold is None or score >= threshold
        result = {"identity": identity if accepted else None, "nearest_identity": identity,
                        "score": score, "accepted": accepted}
        if prepared is not None:
            index = len(matches)
            result.update(geometry=prepared["geometry"][index],
                          valid_content_pixels=int(prepared["content_masks"][index].sum()),
                          preprocessing_id=prepared["preprocessing_id"])
        matches.append(result)
    return matches


def enroll_protocol(checkpoint, protocol_path, output, database, *, device="cpu"):
    from src.data import ManifestDataset
    from src.protocols import load_protocol
    model, saved = load_model(checkpoint, device)
    protocol = load_protocol(protocol_path, saved["config"])
    if database not in protocol["databases"]:
        raise ValueError("Database is absent from the enrollment protocol")
    partition = protocol["databases"][database]["gallery"]
    dataset = ManifestDataset(partition["rows"], protocol["data_root"], model.preprocessing)
    def batches():
        for start in range(0, len(dataset), 64):
            indices = range(start, min(start+64, len(dataset)))
            yield torch.stack([dataset.sample(i)["image"] for i in indices]), partition["identities"][start:start+64]
    gallery = enroll(checkpoint, batches(), output, device=device, database=database,
                     preprocessing_id=protocol["preprocessing_id"], protocol_id=protocol["protocol_id"])
    person = dict(zip(partition["identities"], partition["people"]))
    gallery["people"] = [person[identity] for identity in gallery["identities"]]
    torch.save(gallery, output)
    return gallery
