"""Freeze model-independent closed/open protocols from the existing manifest."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import torch
from src.artifacts import write_text_once

from src.config import PROJECT_ROOT
from src.data import fingerprint, read_manifest
from src.preprocessing import preprocessing_id


def _ordered(rows, seed, tag):
    return sorted(rows, key=lambda r: (fingerprint([seed, tag, r["archive"], r["member"]]), r["path"]))


def _unique_pixels(rows):
    unique = {}
    for row in rows:
        unique.setdefault(row["pixel_sha256"], row)
    return list(unique.values())


def _partition(rows):
    return {"rows": rows, "identities": [r["identity"] for r in rows],
            "people": [r["group"] for r in rows], "pixel_sha256": [r["pixel_sha256"] for r in rows],
            "sample_keys": [fingerprint([r["archive"], r["member"]]) for r in rows]}


def build_protocol(rows, split, kind, settings, seed, *, pool="shared"):
    if split not in ("val", "test") or kind not in ("closed", "open"):
        raise ValueError("Protocols require val/test and closed/open")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("protocol_seed must be an integer in [0,2**32)")
    by_database = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            by_database[row["database"]].append(row)
    if not by_database:
        raise ValueError(f"No eligible {split} rows")
    databases = {}
    for db, samples in sorted(by_database.items()):
        excluded = Counter()
        people = sorted({r["group"] for r in samples}, key=lambda p: (fingerprint([seed, pool, db, p]), p))
        cap = settings["max_people_per_database"]
        if cap is not None:
            if type(cap) is not int or cap < 2:
                raise ValueError("max_people_per_database must be null or >=2")
            samples = [r for r in samples if r["group"] in people[:cap]]
        fingers = defaultdict(list)
        for row in samples:
            fingers[row["identity"]].append(row)
        eligible = {}
        gallery_session = settings["gallery_sessions"].get(db)
        probe_session = settings["probe_sessions"].get(db)
        for identity, acquisitions in sorted(fingers.items()):
            ordered = _ordered(acquisitions, seed, "acquisition")
            unique = _unique_pixels(ordered)
            if len(ordered) != len(unique):
                excluded["duplicate_pixels"] += len(ordered) - len(unique)
            if len(unique) < 2:
                excluded["finger_fewer_than_two_acquisitions"] += 1
                continue
            candidates = [r for r in ordered if gallery_session is None or r["session"] == gallery_session]
            if not candidates:
                excluded["finger_missing_gallery_session"] += 1
                continue
            probe_candidates = _unique_pixels([r for r in ordered if probe_session is None or r["session"] == probe_session])
            for gallery in candidates:
                probes = [r for r in probe_candidates if r["pixel_sha256"] != gallery["pixel_sha256"]]
                if probes:
                    eligible[identity] = (gallery, probes, probe_candidates)
                    break
            else:
                excluded["finger_missing_probe_acquisition_or_session"] += 1
        eligible_people = sorted({g["group"] for g, _, _ in eligible.values()},
                                 key=lambda p: (fingerprint([seed, pool, db, "enrollment", p]), p))
        enrolled = set(eligible_people)
        if kind == "open":
            if len(enrolled) < 2:
                raise ValueError(f"{db}: open set needs at least two eligible people")
            fraction = settings["enrolled_person_fraction"]
            if not 0 < fraction < 1:
                raise ValueError("enrolled_person_fraction must be in (0,1)")
            n = min(len(eligible_people) - 1, max(1, math.floor(fraction * len(eligible_people))))
            enrolled = set(eligible_people[:n])
        gallery_rows, probe_rows = [], []
        for identity, (gallery, probes, unique) in eligible.items():
            if gallery["group"] in enrolled:
                gallery_rows.append(gallery)
            else:
                probes = [r for r in unique if probe_session is None or r["session"] == probe_session]
            cap = settings["max_probes_per_identity"]
            if cap is not None:
                if type(cap) is not int or cap < 1:
                    raise ValueError("max_probes_per_identity must be null or positive")
                probes = probes[:cap]
            probe_rows.extend(probes)
        if len(gallery_rows) < (2 if kind == "closed" else 1) or not probe_rows:
            raise ValueError(f"{db}: insufficient gallery/probes")
        gallery = _partition(gallery_rows)
        probes = _partition(probe_rows)
        if set(gallery["sample_keys"]) & set(probes["sample_keys"]) or set(gallery["pixel_sha256"]) & set(probes["pixel_sha256"]):
            raise ValueError("Gallery/probe acquisition or pixel overlap")
        known = [r for r in probe_rows if r["identity"] in gallery["identities"]]
        unknown = [r for r in probe_rows if r["identity"] not in gallery["identities"]]
        if kind == "open" and (not known or not unknown or set(r["group"] for r in unknown) & enrolled):
            raise ValueError("Open protocol must have person-disjoint known/unknown probes")
        # All within-database pairs; includes wrong fingers of the same person.
        pairs = [[p, g] for p in range(len(probe_rows)) for g in range(len(gallery_rows))]
        databases[db] = {"gallery": gallery, "probes": probes, "pairs": pairs,
                         "summary": {"gallery_size": len(gallery_rows), "known_probes": len(known),
                                     "unknown_probes": len(unknown), "enrolled_people": len(enrolled),
                                     "unknown_people": len(set(eligible_people) - enrolled),
                                     "verification_pairs": len(pairs), "exclusions": dict(excluded),
                                     "gallery_session": gallery_session, "probe_session": probe_session}}
    result = {"version": 1, "split": split, "protocol_kind": kind, "pool": pool,
              "protocol_seed": seed, "databases": databases}
    return result


def prepare_protocols(config, splits=("val", "test")):
    rows, audit = read_manifest(config["data"])
    settings = config["protocol"]
    seed = config["data"]["protocol_seed"]
    policy = {k: v for k, v in settings.items() if k not in ("output_dir", "target_fmr")}
    origin = {"manifest_sha256": audit["manifest_sha256"], "filter_id": audit["filter_id"],
              "policy": policy, "protocol_seed": seed}
    output = Path(config["protocol"]["output_dir"]) / fingerprint(origin)[:20]
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in splits:
        pools = {"shared": rows}
        fraction = settings["validation_calibration_fraction"]
        if split == "val" and fraction is not None:
            if not 0 < fraction < 1:
                raise ValueError("validation_calibration_fraction must be null or in (0,1)")
            pools = {"selection": [], "calibration": []}
            for db in sorted({r["database"] for r in rows if r["split"] == "val"}):
                people = sorted({r["group"] for r in rows if r["database"] == db and r["split"] == "val"},
                                key=lambda p: (fingerprint([seed, db, "calibration", p]), p))
                if len(people) < 4:
                    raise ValueError("Separate validation pools require >=4 people per database")
                n = min(len(people)-2, max(2, math.floor(fraction * len(people))))
                calibration_people = set(people[:n])
                for row in rows:
                    if row["split"] == "val" and row["database"] == db:
                        pools["calibration" if row["group"] in calibration_people else "selection"].append(row)
        for pool, selected_rows in pools.items():
            for kind in ("closed", "open"):
                protocol = {**build_protocol(selected_rows, split, kind, settings, seed, pool=pool), "origin": origin}
                protocol["protocol_id"] = fingerprint(protocol)
                name = f"{split}-{kind}" if pool == "shared" else f"{split}-{pool}-{kind}"
                path = output / f"{name}.json"
                if not path.exists():
                    try:
                        write_text_once(path, json.dumps(protocol, sort_keys=True) + "\n")
                    except FileExistsError:
                        pass
                if json.loads(path.read_text()) != protocol:
                    raise ValueError("Saved protocol differs; do not overwrite frozen assignments")
                paths[name] = str(path)
    return paths


def load_protocol(path, config, *, manifest=None):
    protocol = json.loads(Path(path).read_text())
    expected_id = protocol["protocol_id"]
    if fingerprint({k: v for k, v in protocol.items() if k != "protocol_id"}) != expected_id:
        raise ValueError("Frozen protocol content changed")
    rows, audit = read_manifest(config["data"]) if manifest is None else manifest
    if any(protocol["origin"][key] != audit[key] for key in ("manifest_sha256", "filter_id")):
        raise ValueError("Protocol manifest/filter fingerprint changed")
    available = {r["path"]: r for r in rows}
    for db, data in protocol["databases"].items():
        for part in (data["gallery"], data["probes"]):
            if part != _partition(part["rows"]) or any(row["split"] != protocol["split"] or row["database"] != db for row in part["rows"]):
                raise ValueError("Protocol partition metadata disagrees with its acquisitions")
            if any(available.get(row["path"]) != row for row in part["rows"]):
                raise ValueError("Protocol acquisition metadata differs from the manifest")
        data["pairs"] = torch.tensor(data["pairs"], dtype=torch.int64)
    return {**protocol, "data_root": str(config["data"]["root"]),
            "preprocessing_id": preprocessing_id(config["preprocessing"])}
