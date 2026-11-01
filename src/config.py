"""Load shared defaults, a model YAML, and optional YAML overrides."""
from pathlib import Path

import yaml
from src.preprocessing import resolve_preprocessing

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a configuration mapping: {path}")
    return config


def _merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        result[key] = (_merge(result[key], value)
                       if isinstance(result.get(key), dict) and isinstance(value, dict) else value)
    return result


def load_config(path: str | Path, overrides: dict | None = None, *, overlays=()) -> dict:
    path = Path(path).resolve()
    config = _read_yaml(path)
    parent = config.pop("extends", None)
    base = _read_yaml(path.parent / parent) if parent else {}
    if "extends" in base:
        raise ValueError("Only one shared base config is supported")
    base = _merge(base, config)
    for overlay in overlays:
        base = _merge(base, _read_yaml(Path(overlay)))
    base = _merge(base, overrides or {})

    model, runtime = base["model"], base["runtime"]
    for key in ("name", "timm_name"):
        if not isinstance(model[key], str) or not model[key].strip():
            raise ValueError(f"model.{key} must be a nonempty string")
    if model["initialization"] not in ("scratch", "imagenet"):
        raise ValueError("model.initialization must be scratch or imagenet")
    if model["input_size"] not in (224, 288):
        raise ValueError("model.input_size must be 224 or 288")
    sizes = {key: model[key] for key in ("embedding_dim", "feature_dim")}
    sizes.update({key: runtime[key] for key in ("batch_size", "num_threads")})
    if model["num_classes"] is not None:
        sizes["num_classes"] = model["num_classes"]
    for key, value in sizes.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(runtime["seed"]) is not int or not 0 <= runtime["seed"] < 2**32:
        raise ValueError("runtime.seed must be an integer in [0, 2**32)")
    if "patch_size" in model["kwargs"]:
        patch = model["kwargs"]["patch_size"]
        if type(patch) is not int or patch <= 0 or model["input_size"] % patch:
            raise ValueError("patch_size must be a positive divisor of input_size")
    data, occlusion = base["data"], base["occlusion"]
    if data["split_policy"] != "existing_manifest":
        raise ValueError("Use existing_manifest splits; this pipeline does not resplit prepared data")
    if not 0 < data["subset_fraction"] <= 1:
        raise ValueError("data.subset_fraction must be in (0, 1]")
    if not data["subset_fractions"] or any(not 0 < f <= 1 for f in data["subset_fractions"]):
        raise ValueError("data.subset_fractions must be in (0, 1]")
    splits = list(data["splits"].values())
    if len(splits) != 3 or len(set(splits)) != 3:
        raise ValueError("Train/validation/test must select three different manifest splits")
    if type(occlusion["enabled"]) is not bool:
        raise ValueError("occlusion.enabled must be true or false")
    if not occlusion["types"] or set(occlusion["types"]) - {"block", "scattered"}:
        raise ValueError("occlusion.types must select block and/or scattered")
    if not occlusion["fractions"] or any(not 0 < f < 1 for f in occlusion["fractions"]):
        raise ValueError("occlusion.fractions must be in (0, 1)")
    if type(occlusion["placements"]) is not int or occlusion["placements"] < 1:
        raise ValueError("occlusion.placements must be positive")
    for section, keys in (("data", ("root", "manifest", "artifact_dir")), ("runtime", ("output_dir",)), ("protocol", ("output_dir",))):
        for key in keys:
            base[section][key] = str((PROJECT_ROOT / base[section][key]).resolve())
    base["preprocessing"] = resolve_preprocessing(model, base.get("preprocessing"))
    return base
