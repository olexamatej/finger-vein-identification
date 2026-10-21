#!/usr/bin/env python3
"""Prepare the supplied private finger-vein bundle; see README for the protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# Ratios apply to people within each database, not to individual images.
SPLIT_RATIOS = {"train": 0.60, "val": 0.20, "test": 0.20}
SEED = 42
MMCBNU_VIEW = "ROIs"  # Alternative: "Captured images".
USM_VIEW = "extractedvein"  # Alternative: "raw_data".
THU_VARIANTS = ("FV1", "FV2")  # Raw / ROI; shared numeric IDs stay together.
# The supplied NUPT demo labels fingers, without a person-to-finger mapping.
# Fill this from authoritative metadata to enable the vein images, e.g. {"001": "person_a"}.
NUPT_SUBJECT_MAP: dict[str, str] = {}
IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
ARCHIVES = {"Finger Vein Database.zip", "MMCBNU_6000.zip", "FV-USM_full.zip",
            "BD-FV-USM.zip", "FV1.zip", "FV2.zip", "FDT1.zip", "FDT2.zip", "NUPT-FPV.zip"}


@dataclass
class Sample:
    archive: str
    member: str
    database: str
    subject: str
    finger: str
    view: str
    session: str
    identity: str
    group: str
    split: str = ""
    path: str = ""
    sha256: str = ""
    pixel_sha256: str = ""
    width: int = 0
    height: int = 0
    mode: str = ""


def load_password(env_file: Path) -> str | None:
    """Read one literal KEY=value, without executing shell or expanding values."""
    value = os.environ.get("DATASET_ARCHIVE_PASSWORD")
    if value is not None:
        return value or None
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            key, sep, raw = line.strip().partition("=")
            if sep and key.strip() == "DATASET_ARCHIVE_PASSWORD":
                return raw.strip().strip("\"'") or None
    return None


def safe_member(info: zipfile.ZipInfo) -> None:
    path = PurePosixPath(info.filename)
    if (path.is_absolute() or ".." in path.parts or "\\" in info.filename
            or ":" in info.filename or stat.S_ISLNK(info.external_attr >> 16)):
        raise ValueError(f"Unsafe archive member: {info.filename!r}")


def junk(name: str) -> bool:
    return any(p.startswith(".") or p == "__MACOSX" for p in PurePosixPath(name).parts)


def classify(archive: str, member: str) -> Sample | str:
    """Explicit adapters; unknown images never silently become training samples."""
    if archive == "Finger Vein Database.zip":
        match = re.fullmatch(r"Finger Vein Database/(\d+)/(left|right)/(index|middle|ring)_(\d+)\.bmp", member)
        if not match:
            raise ValueError(f"Unrecognized finger database path: {member}")
        person, hand, finger, _ = match.groups()
        db, subject, finger, view, session = "finger_vein_database", str(int(person)), f"{hand}_{finger}", "raw", "unspecified"
    elif archive == "MMCBNU_6000.zip":
        match = re.fullmatch(r"MMCBNU_6000/MMCBNU_6000/(ROIs|Captured images)/(\d+)/(L|R)_(Fore|Middle|Ring)/(\d+)\.bmp", member)
        if not match:
            raise ValueError(f"Unrecognized MMCBNU path: {member}")
        view, person, hand, finger, _ = match.groups()
        if view != MMCBNU_VIEW:
            return "alternative_view"
        db, subject, finger, session = "mmcbnu", str(int(person)), f"{hand}_{finger}", "unspecified"
    elif archive == "FV-USM_full.zip":
        match = re.fullmatch(r"Published_database_FV-USM_Dec2013/(1st_session|2nd_session)/(extractedvein|raw_data)/(?:vein)?(\d+)_(\d+)/\d+\.jpg", member)
        if not match:
            raise ValueError(f"Unrecognized FV-USM path: {member}")
        session, view, person, finger = match.groups()
        if view != USM_VIEW:
            return "alternative_view"
        db, subject = "fv_usm", str(int(person))
    elif archive in {"FV1.zip", "FV2.zip"}:
        variant = archive.removesuffix(".zip")
        if variant not in THU_VARIANTS:
            return "alternative_view"
        match = re.fullmatch(rf"{variant}_(Train|Test)/(\d+)/\d+\.bmp", member)
        if not match:
            raise ValueError(f"Unrecognized THU path: {member}")
        session, person = match.groups()
        db, subject, finger, view = "thu", str(int(person)), "unspecified", variant
    elif archive.startswith("FDT"):
        return "dorsal_texture_not_vein"
    elif archive == "BD-FV-USM.zip":
        return "derived_usm_subset_ambiguous_finger_mapping"
    elif archive == "NUPT-FPV.zip":
        match = re.fullmatch(r"NUPT-FPV/image/(Session[12])/(FingerVein|Fingerprint)/(\d+)/\d+_\d+\.bmp", member)
        if not match:
            return "illustration_not_sample"
        session, modality, finger = match.groups()
        if modality != "FingerVein":
            return "fingerprint_not_vein"
        if finger not in NUPT_SUBJECT_MAP:
            return "nupt_missing_person_mapping"
        db, subject, view = "nupt", NUPT_SUBJECT_MAP[finger], "raw"
        if not re.fullmatch(r"[A-Za-z0-9_-]+", subject):
            raise ValueError("NUPT subject IDs must contain only letters, digits, '_' or '-'")
    else:
        raise ValueError(f"Unsupported archive: {archive}")
    identity = f"{db}__{subject}__{finger}"
    return Sample(archive, member, db, subject, finger, view, session, identity, f"{db}__{subject}")


def discover(source: Path, scratch: Path) -> list[Path]:
    """Expand only nested ZIPs. Image payloads remain compressed until needed."""
    queue = [source] if source.is_file() else sorted(source.rglob("*.zip"))
    found: dict[str, Path] = {}
    for depth in range(8):
        next_queue = []
        for archive in queue:
            if archive.name in ARCHIVES:
                if archive.name in found:
                    raise ValueError(f"Duplicate input archive: {archive.name}")
                found[archive.name] = archive
                continue
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    safe_member(info)
                    if info.filename.lower().endswith(".zip") and not junk(info.filename):
                        target = scratch / str(depth) / str(len(next_queue)) / PurePosixPath(info.filename).name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(info) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        next_queue.append(target)
        if not next_queue:
            return sorted(found.values(), key=lambda p: p.name)
        queue = next_queue
    raise ValueError("Archive nesting exceeds eight levels")


def allocate(groups: list[str], seed: str) -> dict[str, str]:
    ratios = list(SPLIT_RATIOS.values())
    if len(ratios) != 3 or any(not math.isfinite(r) or r <= 0 for r in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError("SPLIT_RATIOS must contain three positive ratios summing to 1")
    groups = sorted(groups)
    random.Random(seed).shuffle(groups)
    exact = [len(groups) * r for r in ratios]
    counts = [math.floor(n) for n in exact]
    for i in sorted(range(3), key=lambda i: (-(exact[i] - counts[i]), i))[:len(groups) - sum(counts)]:
        counts[i] += 1
    result = {}
    start = 0
    for split, count in zip(SPLIT_RATIOS, counts):
        result.update(dict.fromkeys(groups[start:start + count], split))
        start += count
    return result


def prepare(source: Path, output: Path, env_file: Path, seed: int, temp_dir: Path | None) -> dict:
    if not source.exists():
        raise ValueError(f"Input does not exist: {source}")
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new --output; existing data are never overwritten.")
    if source.is_dir() and output.is_relative_to(source):
        raise ValueError("Output must be outside the input directory")
    password = load_password(env_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fingervein-", dir=temp_dir) as tmp:
        scratch = Path(tmp)
        archives = discover(source, scratch / "archives")
        if not archives:
            raise ValueError("No supported dataset ZIPs found")
        samples: list[Sample] = []
        skipped: list[dict] = []
        inventories = {}
        for archive in archives:
            selected = []
            with zipfile.ZipFile(archive) as z:
                for info in sorted(z.infolist(), key=lambda i: i.filename):
                    safe_member(info)
                    if info.is_dir():
                        continue
                    if junk(info.filename) or PurePosixPath(info.filename).suffix.lower() not in IMAGE_SUFFIXES:
                        reason = "metadata_or_system_file"
                    else:
                        result = classify(archive.name, info.filename)
                        if isinstance(result, Sample):
                            selected.append((info, result))
                            continue
                        reason = result
                    skipped.append({"archive": archive.name, "member": info.filename, "reason": reason})
                inventories[archive.name] = len(selected)
                if not selected:
                    continue
                print(f"Reading {archive.name}: {len(selected)} images", flush=True)
                extracted = None
                if any(info.flag_bits & 1 for info, _ in selected):
                    if not password:
                        raise ValueError("Set DATASET_ARCHIVE_PASSWORD in .env or the environment")
                    seven_zip = shutil.which("7z") or shutil.which("7zz")
                    if not seven_zip:
                        raise ValueError("Encrypted ZIPs require 7-Zip (7z or 7zz on PATH)")
                    extracted = scratch / "decrypted" / archive.stem
                    # All paths and symlink attributes were validated above. Never print the password.
                    result = subprocess.run([seven_zip, "x", "-y", f"-p{password}", f"-o{extracted}", str(archive)],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if result.returncode:
                        raise ValueError(f"Cannot decrypt {archive.name}; check the password and archive integrity")
                for info, sample in selected:
                    data = (extracted / info.filename).read_bytes() if extracted else z.read(info)
                    sample.sha256 = hashlib.sha256(data).hexdigest()
                    with Image.open(io.BytesIO(data)) as image:
                        image.load()  # Decode fully: truncated/corrupt images must stop preparation.
                        sample.width, sample.height = image.size
                        sample.mode = image.mode
                        # RGB pixels also catch duplicates across file encodings.
                        pixels = image.convert("RGB")
                        sample.pixel_sha256 = hashlib.sha256(str(image.size).encode() + pixels.tobytes()).hexdigest()
                    cached = scratch / "images" / sample.sha256
                    if not cached.exists():
                        cached.parent.mkdir(exist_ok=True)
                        cached.write_bytes(data)
                    samples.append(sample)
            if extracted:
                shutil.rmtree(extracted)
        if not samples:
            raise ValueError("No usable images found")
        # Conflicting labels must be resolved before any split can be trusted.
        seen = {}
        for s in samples:
            if s.pixel_sha256 in seen:
                other = seen[s.pixel_sha256]
                if other.identity != s.identity:
                    raise ValueError(f"Identical pixels have conflicting identities: {other.member} and {s.member}")
            else:
                seen[s.pixel_sha256] = s
        by_database = defaultdict(set)
        for s in samples:
            by_database[s.database].add(s.group)
        assignments = {}
        for db, groups in sorted(by_database.items()):
            assignments.update(allocate(list(groups), f"{seed}:{db}"))
        # Build beside the destination so the final directory rename is atomic.
        with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as stage:
            staged = Path(stage) / "prepared"
            staged.mkdir()
            for split in SPLIT_RATIOS:
                (staged / split).mkdir()
            kept = []
            used_pixels = set()
            for s in samples:
                if s.pixel_sha256 in used_pixels:
                    skipped.append({"archive": s.archive, "member": s.member, "reason": "duplicate_pixels"})
                    continue
                used_pixels.add(s.pixel_sha256)
                s.split = assignments[s.group]
                token = hashlib.sha256(f"{s.archive}/{s.member}".encode()).hexdigest()[:20]
                s.path = f"{s.split}/{s.identity}/{s.view.replace(' ', '_')}__{s.session}__{token}{PurePosixPath(s.member).suffix.lower()}"
                kept.append(s)

            def copy_sample(sample: Sample) -> None:
                target = staged / sample.path
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(scratch / "images" / sample.sha256, target)

            # WSL/Windows mounts have high per-file latency; bound concurrent I/O.
            with ThreadPoolExecutor(max_workers=16) as pool:
                for _ in pool.map(copy_sample, kept):
                    pass
            with (staged / "manifest.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(asdict(kept[0])))
                writer.writeheader()
                writer.writerows(asdict(s) for s in kept)
            with (staged / "excluded.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["archive", "member", "reason"])
                writer.writeheader()
                writer.writerows(skipped)
            summary = {"seed": seed, "ratios": SPLIT_RATIOS, "split_unit": "person_within_database",
                       "views": {"mmcbnu": MMCBNU_VIEW, "fv_usm": USM_VIEW, "thu": THU_VARIANTS},
                       "input": str(source), "selected_per_archive": inventories,
                       "excluded": dict(Counter(s["reason"] for s in skipped)), "splits": {}}
            for split in SPLIT_RATIOS:
                rows = [s for s in kept if s.split == split]
                summary["splits"][split] = {"images": len(rows), "people": len({s.group for s in rows}),
                    "identities": len({s.identity for s in rows}), "by_database": dict(Counter(s.database for s in rows))}
            (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            # There must be no person, class, or identical decoded image across sets.
            for field in ("group", "identity", "pixel_sha256"):
                locations = defaultdict(set)
                for s in kept:
                    locations[getattr(s, field)].add(s.split)
                if any(len(splits) != 1 for splits in locations.values()):
                    raise ValueError(f"Leakage detected in {field}")
            if output.exists():
                raise ValueError(f"Output appeared during preparation: {output}")
            staged.rename(output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "prepared")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--temp-dir", type=Path, help="Scratch directory (several GB free required)")
    args = parser.parse_args()
    try:
        summary = prepare(args.input.resolve(), args.output.resolve(), args.env_file, args.seed, args.temp_dir)
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(json.dumps(summary["splits"], indent=2))
    print(f"Prepared dataset: {args.output}")


if __name__ == "__main__":
    main()
