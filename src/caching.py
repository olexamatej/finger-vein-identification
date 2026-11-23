"""Opt-in, content-bound immutable caches for expensive deterministic image artifacts."""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import re

import torch

from src.artifacts import atomic_write_text, value_hash, write_bytes_once, write_torch_once
from src.preprocessing import preprocessing_id


def cache_root():
    value = os.getenv("FINGER_VEIN_CACHE")
    if not value:
        return None
    limit = int(os.getenv("FINGER_VEIN_CACHE_MAX_ENTRIES", "10000"))
    return Path(value).expanduser().resolve(), limit


def artifact_identity(model, *, checkpoint_sha256=None):
    patch = getattr(model.backbone, "patch_embed", None)
    return {
        "architecture": getattr(model, "model_name", type(model.backbone).__name__),
        "backbone": type(model.backbone).__name__,
        "checkpoint_revision": getattr(model, "checkpoint_revision", None),
        "checkpoint_sha256": checkpoint_sha256 if checkpoint_sha256 is not None else getattr(model, "checkpoint_sha256", None),
        "input_size": model.input_size, "patch_size": getattr(patch, "patch_size", None),
        "token_grid": getattr(patch, "grid_size", None),
        "selector": getattr(model, "selector_identity", None),
        "preprocessing_id": preprocessing_id(model.preprocessing),
    }


def _path(root, kind, identity):
    if not re.fullmatch(r"[a-z0-9-]+", kind):
        raise ValueError("Invalid cache namespace")
    if not value_hash(identity):
        raise ValueError("Invalid cache identity")
    digest = value_hash(identity)
    return root / kind / digest[:2] / f"{digest}.pt"


def read(root, kind, identity):
    path = _path(root, kind, identity)
    if not path.is_file():
        return None
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("kind") != kind or value.get("identity") != identity:
        raise ValueError(f"Cached artifact identity differs: {path}")
    return deepcopy(value)


def write(root, limit, kind, identity, payload):
    """Publish within the capacity lock so concurrent writers share one entry."""
    import fcntl
    path = _path(root, kind, identity)
    root.mkdir(parents=True, exist_ok=True)
    count_path = root / ".entries-v2"
    with (root / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if path.exists():
            read(root, kind, identity)
            return True
        state = count_path.read_text().splitlines() if count_path.exists() else []
        if state:
            count = int(state[0])
            if len(state) == 2:
                # A writer stopped between reserving and committing its entry.
                count += int((root / state[1]).is_file())
        else:
            count = sum(1 for candidate in root.rglob("*.pt") if candidate.is_file())
        if count >= limit:
            if len(state) != 1:
                atomic_write_text(count_path, f"{count}\n")
            return False
        atomic_write_text(count_path, f"{count}\n{path.relative_to(root)}\n")
        try:
            write_torch_once(path, {"kind": kind, "identity": identity, **payload})
        finally:
            atomic_write_text(count_path, f"{count + int(path.is_file())}\n")
        return True


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_tensor(value):
    tensor = value.detach().cpu().contiguous()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}


def validate_prepared(value, preprocessing):
    image, mask, geometry = value["image"], value["content_mask"], value["geometry"]
    size = preprocessing["input_size"]
    if (image.shape != (3, size, size) or mask.shape != (1, size, size)
            or image.dtype != torch.float32 or mask.dtype != torch.bool
            or not torch.isfinite(image).all() or not mask.any()):
        raise ValueError("Cached prepared tensor shape, dtype, finiteness, or content mask is invalid")
    for key in ("original_size", "resized_size", "padding_ltrb", "scale_xy", "affine", "photometric"):
        if key not in geometry:
            raise ValueError(f"Cached geometry lacks {key}")
    left, top, right, bottom = geometry["padding_ltrb"]
    width, height = geometry["resized_size"]
    if (left < 0 or top < 0 or right < 0 or bottom < 0 or width < 1 or height < 1
            or left + width + right != size or top + height + bottom != size):
        raise ValueError("Cached image geometry does not match its tensor extent")

