"""Plan reproducible studies and run their independently restartable phases."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import yaml

from src.benchmark import benchmark_extraction
from src.checkpoints import load_model
from src.config import PROJECT_ROOT, load_config, validate_config
from src.data import fingerprint, make_training_loader
from src.evaluation import calibrate, embed_protocol, evaluate, load_calibration, make_validator
from src.inference import checkpoint_hash
from src.protocols import load_protocol, prepare_protocols
from src.training import train


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def store_once(path, value):
    """Publish a complete JSON artifact and accept identical existing copies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            try:
                path.hardlink_to(stream.name)
            except FileExistsError:
                pass
    if read_json(path) != value:
        raise ValueError(f"Frozen artifact differs: {path}")


def _mapping(value, keys, name, *, optional=()):
    if not isinstance(value, dict) or value.keys() - set(keys) - set(optional) or set(keys) - value.keys():
        raise ValueError(f"Invalid keys in {name}; expected {', '.join(keys)}")
    return value


def _list(values, label, *, allow_empty=False):
    if not isinstance(values, list) or (not values and not allow_empty):
        raise ValueError(f"{label} must be a {'possibly empty' if allow_empty else 'nonempty'} list")
    if any(type(v) not in (str, int, float) for v in values):
        raise ValueError(f"{label} accepts only scalar values")
    return values


def _case(alias, config, group):
    # Output paths are not part of the experiment recipe.
    identity = deepcopy(config)
    for section, key in (("data", "artifact_dir"), ("runtime", "output_dir"), ("protocol", "output_dir")):
        identity[section].pop(key)
    return {"id": f"{alias}-{fingerprint(identity)[:16]}", "groups": [group],
            "model": alias, "config": config}


def build_plan(path):
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    _mapping(spec, ("models", "initializations", "data_fractions", "seeds", "baseline"),
             "study", optional=("overrides", "resolution", "embedding", "matched_control"))
    models = spec["models"]
    if not isinstance(models, dict) or not models or any(
            not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", key) or not isinstance(value, str)
            for key, value in models.items()):
        raise ValueError("models must map safe aliases to model YAML paths")
    choices = _list(spec["initializations"], "initializations")
    fractions = _list(spec["data_fractions"], "data_fractions")
    seeds = _list(spec["seeds"], "seeds")
    baseline = _mapping(spec["baseline"], ("input_size", "embedding_dim"), "baseline")
    overrides = spec.get("overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("overrides must be a mapping of run configuration sections")
    runs = {}

    def add(alias, config_path, initialization, fraction, seed, size, width, group):
        run_settings = deepcopy(overrides)
        run_settings.setdefault("model", {}).update(
            initialization=initialization, input_size=size, embedding_dim=width)
        run_settings.setdefault("runtime", {}).update(seed=seed)
        run_settings.setdefault("data", {}).update(subset_fraction=fraction)
        config = load_config(PROJECT_ROOT / config_path, run_settings)
        # Canonicalize numeric YAML spellings before hashing.
        config["data"]["subset_fraction"] = float(config["data"]["subset_fraction"])
        entry = _case(alias, config, group)
        existing = runs.setdefault(entry["id"], entry)
        if group not in existing["groups"]:
            existing["groups"].append(group)

    size, width = baseline["input_size"], baseline["embedding_dim"]
    for alias, initialization, fraction, seed in product(models, choices, fractions, seeds):
        add(alias, models[alias], initialization, fraction, seed, size, width, "core")
    if "resolution" in spec:
        resolution = _mapping(spec["resolution"], ("input_sizes", "initialization", "data_fraction"), "resolution")
        for alias, resolution_size, seed in product(models, _list(resolution["input_sizes"], "input_sizes"), seeds):
            if not any(r["model"] == alias and r["config"]["model"]["initialization"] == resolution["initialization"]
                       and r["config"]["data"]["subset_fraction"] == resolution["data_fraction"]
                       for r in runs.values() if "core" in r["groups"]):
                raise ValueError("Resolution study needs its baseline settings in the core matrix")
            add(alias, models[alias], resolution["initialization"], resolution["data_fraction"],
                seed, resolution_size, width, "resolution")
            add(alias, models[alias], resolution["initialization"], resolution["data_fraction"],
                seed, size, width, "resolution")
    if "matched_control" in spec:
        control = _mapping(spec["matched_control"], ("enabled", "config"), "matched_control")
        if type(control["enabled"]) is not bool or not isinstance(control["config"], str):
            raise ValueError("matched_control needs a boolean enabled flag and a YAML path")
        if control["enabled"]:
            if "convnext_matched" in models:
                raise ValueError("Use the matched_control section for convnext_matched")
            for fraction, seed in product(fractions, seeds):
                add("convnext_matched", control["config"], "scratch", fraction, seed, size, width, "matched")
    embedding = None
    if "embedding" in spec:
        embedding = _mapping(spec["embedding"], ("candidates", "dimensions", "data_fraction"), "embedding")
        candidates = _list(embedding["candidates"], "embedding.candidates")
        dimensions = _list(embedding["dimensions"], "embedding.dimensions")
        if any(alias not in models for alias in candidates) or embedding["data_fraction"] not in fractions:
            raise ValueError("Embedding candidates and data fraction must exist in the core matrix")
        if any(type(d) is not int or d < 1 or d == width for d in dimensions):
            raise ValueError("Embedding dimensions must be positive and differ from baseline")
        embedding = {"candidates": sorted(set(candidates)), "dimensions": sorted(set(dimensions)),
                     "data_fraction": embedding["data_fraction"]}
    # Study comparisons share one manifest, data policy, protocol, and subset grid.
    baseline_config = next(iter(runs.values()))["config"]
    for entry in runs.values():
        cfg = entry["config"]
        if (cfg["protocol"] != baseline_config["protocol"]
                or {k: v for k, v in cfg["data"].items() if k != "subset_fraction"}
                != {k: v for k, v in baseline_config["data"].items() if k != "subset_fraction"}):
            raise ValueError("All runs in a study must share data and protocol settings")
    return {"version": 1, "runs": sorted(runs.values(), key=lambda r: r["id"]),
            "embedding": embedding}


def run_dir(root, entry):
    return root / "runs" / entry["id"]


def all_runs(root, plan):
    if not (root / "embedding-selection.json").exists():
        return plan["runs"]
    selection = read_json(root / "embedding-selection.json")
    if selection["plan_id"] != fingerprint(plan):
        raise ValueError("Embedding selection belongs to a different plan")
    return selection["runs"]


def select_embedding(root, plan):
    if (root / "embedding-selection.json").exists():
        return all_runs(root, plan)
    spec = plan["embedding"]
    if spec is None:
        raise ValueError("This plan does not include an embedding study")
    candidates = {}
    for entry in plan["runs"]:
        cfg = entry["config"]
        if ("core" in entry["groups"] and entry["model"] in spec["candidates"]
                and cfg["data"]["subset_fraction"] == spec["data_fraction"]):
            report = run_dir(root, entry) / "val-closed.json"
            if not report.exists():
                raise ValueError(f"Missing closed-set validation for {entry['id']}")
            result = read_json(report)
            checkpoint = _check_trained(report.parent)
            if result["split"] != "val" or result["checkpoint_sha256"] != checkpoint_hash(checkpoint):
                raise ValueError(f"Closed-set validation does not match {entry['id']}")
            metric = result["macro"]
            if metric["fnmr"] is None or metric["rank1"] is None:
                raise ValueError(f"Missing FNMR or rank-1 for {entry['id']}")
            candidates.setdefault((entry["model"], cfg["model"]["initialization"]), []).append((entry, metric))

    def objective(item):
        alias, rows = item
        count = len(rows)
        return (sum(m["fnmr"] for _, m in rows) / count,
                -sum(m["rank1"] for _, m in rows) / count, alias)

    (model, initialization), winner = min(candidates.items(), key=objective)
    baselines = {entry["id"] for entry, _ in winner}
    runs = deepcopy(plan["runs"])
    for entry in runs:
        if entry["id"] in baselines:
            entry["groups"].append("embedding")
            for dimension in spec["dimensions"]:
                config = deepcopy(entry["config"])
                config["model"]["embedding_dim"] = dimension
                # Normalization/geometry do not depend on the embedding width.
                runs.append(_case(model, validate_config(config), "embedding"))
    store_once(root / "embedding-selection.json", {
        "plan_id": fingerprint(plan), "model": model, "initialization": initialization,
        "validation_fnmr": objective(((model, initialization), winner))[0],
        "validation_rank1": -objective(((model, initialization), winner))[1],
        "runs": sorted(runs, key=lambda r: r["id"])})
    return all_runs(root, plan)


def freeze_inputs(root, config):
    path = Path(config["data"]["manifest"])
    lock = PROJECT_ROOT / "uv.lock"
    store_once(root / "inputs.json", {"manifest_sha256": checkpoint_hash(path),
                                     "dependency_lock_sha256": checkpoint_hash(lock)})


def _protocol_config(root, config):
    return {**config, "protocol": {**config["protocol"], "output_dir": str(root / "protocols")}}


def study_protocols(root, config, split):
    index = root / f"{split}-protocols.json"
    if index.exists():
        paths = {}
        for name, frozen in read_json(index).items():
            path = root / frozen["path"]
            if not path.is_file() or checkpoint_hash(path) != frozen["sha256"]:
                raise ValueError(f"Frozen protocol is missing or changed: {path}")
            paths[name] = str(path)
        return paths
    config = _protocol_config(root, config)
    paths = prepare_protocols(config, (split,))
    store_once(index, {
        key: {"path": str(Path(value).relative_to(root)), "protocol_id": read_json(Path(value))["protocol_id"],
              "sha256": checkpoint_hash(value)}
        for key, value in paths.items()})
    return paths


def validation_paths(paths):
    return (paths.get("val-selection-closed", paths.get("val-closed")),
            paths.get("val-calibration-closed", paths.get("val-closed")))


def train_run(root, entry, paths):
    directory = run_dir(root, entry)
    marker = directory / "trained.json"
    latest, best = directory / "latest.pt", directory / "best.pt"
    if marker.exists():
        _check_trained(directory)
        return
    config, loader, _ = make_training_loader(entry["config"])
    selection, calibration = validation_paths(paths)
    validator = make_validator(load_protocol(selection, config), config["protocol"]["target_fmr"],
                               load_protocol(calibration, config))
    _, history = train(config, loader, directory, validate=validator, resume=latest if latest.exists() else None)
    if len(history) != config["training"]["max_epochs"] or not best.exists():
        raise ValueError(f"Training did not produce a complete checkpoint for {entry['id']}")
    store_once(marker, {"epochs": len(history), "checkpoint_sha256": checkpoint_hash(best)})


def _check_trained(directory):
    marker, best = directory / "trained.json", directory / "best.pt"
    if not marker.exists() or not best.exists() or read_json(marker)["checkpoint_sha256"] != checkpoint_hash(best):
        raise ValueError(f"Missing or inconsistent completed training: {directory}")
    return best


def evaluate_run(root, entry, validation, paths, split):
    directory = run_dir(root, entry)
    checkpoint = _check_trained(directory)
    checkpoint_id = read_json(directory / "trained.json")["checkpoint_sha256"]
    config = entry["config"]
    prefix = "val-selection" if split == "val" and "val-selection-closed" in paths else split
    expected = {kind: (directory / f"{split}-{kind}.json", paths[f"{prefix}-{kind}"])
                for kind in ("closed", "open")}
    model = None
    cached_path, cached_bundle = None, None

    def embeddings(path):
        nonlocal model, cached_path, cached_bundle
        if model is None:
            model, _ = load_model(checkpoint, config["runtime"]["device"])
        if cached_path != path:
            cached_path, cached_bundle = path, embed_protocol(model, load_protocol(path, config))
        return cached_bundle

    calibration_path = directory / "calibration.json"
    _, calibration_protocol = validation_paths(validation)
    calibration_id = read_json(Path(calibration_protocol))["protocol_id"]
    if calibration_path.exists():
        artifact = load_calibration(calibration_path, checkpoint_id)
        if artifact["protocol_id"] != calibration_id or any(
                value["target_fmr"] != config["protocol"]["target_fmr"] for value in artifact["databases"].values()):
            raise ValueError("Saved calibration uses a different validation protocol")
    else:
        artifact = calibrate(embeddings(calibration_protocol), checkpoint_id, config["protocol"]["target_fmr"])
        store_once(calibration_path, artifact)
    for output, protocol_path in expected.values():
        protocol_id = read_json(Path(protocol_path))["protocol_id"]
        if output.exists():
            previous = read_json(output)
            if (previous["checkpoint_sha256"], previous["protocol_id"], previous["calibration_protocol_id"]) != (
                    checkpoint_id, protocol_id, calibration_id):
                raise ValueError(f"Inconsistent saved evaluation: {output}")
            continue
        store_once(output, evaluate(embeddings(protocol_path), artifact, checkpoint_id))


def benchmark_run(root, entry, image, device, warmup, iterations):
    directory = run_dir(root, entry)
    checkpoint = _check_trained(directory)
    settings = {"image_sha256": checkpoint_hash(image),
                "warmup": warmup, "iterations": iterations,
                "checkpoint_sha256": read_json(directory / "trained.json")["checkpoint_sha256"]}
    model, _ = load_model(checkpoint, device)
    result = benchmark_extraction(model, image, warmup=warmup, iterations=iterations)
    cohort = {key: result[key] for key in ("device", "hardware", "dtype", "torch_num_threads",
                                          "torch_version", "torch_cuda_version", "float32_matmul_precision")}
    output = directory / f"latency-{fingerprint([settings, cohort])[:16]}.json"
    if not output.exists():
        store_once(output, {**result, **settings, "model": entry["model"]})
