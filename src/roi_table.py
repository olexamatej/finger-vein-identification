"""Deterministic offline-computed ROI lookup tables (e.g. from SAM or morphological segmentation)."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def image_roi_key(image: Image.Image) -> str:
    """Stable SHA-256 key for an EXIF-corrected grayscale image (independent of file path/encoding)."""
    gray = image if image.mode == "L" else image.convert("L")
    return hashlib.sha256(f"{gray.width}x{gray.height}:".encode() + gray.tobytes()).hexdigest()


def resolve_roi_table_path(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def validate_roi_entry(entry: dict) -> dict:
    if not isinstance(entry, dict):
        raise ValueError("ROI table entry must be a mapping")
    crop = entry.get("crop_ltrb")
    if (not isinstance(crop, (list, tuple)) or len(crop) != 4
            or any(type(v) is not int or v < 0 for v in crop)):
        raise ValueError(f"Invalid ROI table crop_ltrb: {crop!r}")
    x0, y0, x1, y1 = crop
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"Degenerate ROI table crop_ltrb: {crop!r}")
    angle = entry.get("angle_degrees", 0.0)
    if type(angle) not in (int, float) or not math.isfinite(angle) or abs(angle) > 45.0:
        raise ValueError(f"Invalid ROI table angle_degrees: {angle!r}")
    fg = entry.get("foreground_fraction")
    if fg is not None and (type(fg) not in (int, float) or not math.isfinite(fg) or not 0 < fg <= 1):
        raise ValueError(f"Invalid ROI table foreground_fraction: {fg!r}")
    return {
        "angle_degrees": float(angle),
        "crop_ltrb": [int(x0), int(y0), int(x1), int(y1)],
        "foreground_fraction": float(fg) if fg is not None else None,
    }


def load_roi_table_metadata(path: str | Path) -> tuple[str, str, int]:
    """Return (portable_path, file_sha256, entry_count) after validating the table file."""
    resolved = resolve_roi_table_path(path)
    if not resolved.is_file():
        raise ValueError(f"ROI table file does not exist: {resolved}")
    raw = resolved.read_bytes()
    file_sha256 = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"ROI table must contain a non-empty 'entries' mapping: {resolved}")
    # Validate first entry eagerly; full validation happens on load_roi_table.
    first_key = next(iter(entries))
    validate_roi_entry(entries[first_key])
    try:
        portable = str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        portable = str(resolved)
    return portable, file_sha256, len(entries)


@lru_cache(maxsize=8)
def load_roi_table(path: str, expected_sha256: str | None = None) -> dict[str, dict]:
    """Load and validate an ROI lookup table, cached in memory by path and SHA-256."""
    resolved = resolve_roi_table_path(path)
    raw = resolved.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(
            f"ROI table SHA-256 mismatch for {resolved}: expected {expected_sha256}, got {actual}"
        )
    payload = json.loads(raw.decode("utf-8"))
    entries = payload.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"ROI table has no valid entries: {resolved}")
    return {str(key): validate_roi_entry(value) for key, value in entries.items()}
