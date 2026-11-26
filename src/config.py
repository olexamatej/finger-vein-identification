"""Load and validate project YAML; timm owns validation of model.kwargs."""
from copy import deepcopy
import math
from pathlib import Path
import re

import yaml
from src.preprocessing import resolve_preprocessing

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_yaml(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a configuration mapping: {path}")
    return value


def _merge(base, override, *, preprocessing=False):
    result = dict(base)
    if preprocessing:
        if "roi" in override:
            # A new ROI choice supersedes inherited roi / lee_mask / roi_table wholesale.
            result.pop("roi", None)
            if "lee_mask" not in override:
                result.pop("lee_mask", None)
            if "roi_table" not in override:
                result.pop("roi_table", None)
        if "lee_mask" in override and "roi" not in override:
            result.pop("roi", None)
            result.pop("roi_table", None)
        if "roi_table" in override and "roi" not in override:
            result.pop("roi", None)
            result.pop("lee_mask", None)
        if "intensity" in override:
            result.pop("intensity", None)
    for key, value in override.items():
        result[key] = (_merge(result[key], value, preprocessing=key == "preprocessing")
                       if isinstance(result.get(key), dict) and isinstance(value, dict) else value)
    return result


def _check_keys(value, schema, prefix=""):
    if not isinstance(value, dict):
        raise ValueError(f"{prefix or 'config'} must be a mapping")
    for key in value.keys() - schema.keys():
        raise ValueError(f"Unknown configuration key: {prefix + '.' if prefix else ''}{key}")
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else key
        if path in ("model.kwargs", "parameter_gate_result", "protocol.gallery_sessions", "protocol.probe_sessions"):
            if not isinstance(item, dict):
                raise ValueError(f"{path} must be a mapping")
        elif isinstance(schema[key], dict):
            _check_keys(item, schema[key], path)


def _number(path, value, minimum=0, maximum=None, *, integer=False, inclusive=True):
    kinds = (int,) if integer else (int, float)
    if type(value) not in kinds or not math.isfinite(value):
        raise ValueError(f"{path} must be a finite {'integer' if integer else 'number'}")
    if value < minimum or (not inclusive and value == minimum) or (maximum is not None and value > maximum):
        raise ValueError(f"{path} is outside its supported range")


def _text(path, value, optional=False):
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a nonempty string")


def validate_config(config):
    config = deepcopy(config)
    # Older resolved configurations recorded this disabled placeholder.
    if "occlusion" in config:
        legacy = config.pop("occlusion")
        if not isinstance(legacy, dict) or legacy.keys() != {"enabled"} or legacy["enabled"] is not False:
            raise ValueError("occlusion.enabled was removed; use evaluation CLI options for occlusion")
    defaults = _read_yaml(PROJECT_ROOT / "configs/base.yaml")
    if isinstance(config.get("model"), dict):
        config["model"].setdefault("scratch_drop_path_rate", 0.0)
    if isinstance(config.get("runtime"), dict):
        for key in ("num_workers", "persistent_workers", "prefetch_factor", "pin_memory"):
            config["runtime"].setdefault(key, defaults["runtime"][key])
    if isinstance(config.get("training"), dict):
        legacy_training_defaults = {
            "lr_scheduler": "cosine", "min_lr_ratio": 0.0, "plateau_factor": 0.5,
            "plateau_patience": 10, "no_weight_decay_1d": False,
            "triplet_warmup_epochs": 0, "batch_mixing": "single_database",
            "freeze_backbone_bn": False, "arcface_scale": 30.0, "arcface_margin": 0.3,
        }
        for key, fallback in legacy_training_defaults.items():
            config["training"].setdefault(key, fallback)
    if isinstance(config.get("protocol"), dict):
        config["protocol"].setdefault("extra_target_fmrs", [])
    if isinstance(config.get("selector"), dict):
        config["selector"] = {**defaults["selector"], **config["selector"]}
    schema = deepcopy(defaults)
    schema["model"].update(name=None, timm_name=None, feature_dim=None, scratch_only=None, patch_transfer=None)
    schema["preprocessing"].update({k: None for k in
        ("version", "mean", "std", "interpolation", "input_size", "grayscale", "resize", "padding_value",
         "orientation", "roi", "intensity", "lee_mask", "roi_table")})
    schema["pilot"] = dict.fromkeys(("database", "pause_after_epochs", "max_cross_entropy", "min_training_accuracy", "output_dir"))
    schema["validation"] = dict.fromkeys(("protocol_id", "preprocessing_id", "target_fmr", "calibration_protocol_id", "selection_calibration_pool"))
    schema["data_provenance"] = dict.fromkeys(("manifest_sha256", "filter_id", "subset_id", "subset_fraction",
        "class_mapping_id", "sampler_id", "preprocessing_id", "augmentation_id", "subset_seed", "sampler_seed", "split_seed", "pilot_rows_id"))
    schema["input_kind"] = None
    schema["parameter_gate_result"] = {}  # Recorded measurement, never an experiment option.
    _check_keys(config, schema)
    for section in defaults:
        if section not in config:
            raise ValueError(f"Missing configuration section: {section}")
    if "input_kind" in config and config["input_kind"] not in ("manifest", "synthetic"):
        raise ValueError("input_kind is recorded manifest/synthetic provenance")
    m, r, d, t, p = (config[k] for k in ("model", "runtime", "data", "training", "protocol"))
    _check_keys(m, defaults["model"] | {"name": None, "timm_name": None, "feature_dim": None,
                                          "scratch_only": None, "patch_transfer": None}, "model")
    for key in ("name", "timm_name"):
        _text(f"model.{key}", m.get(key))
    if m["initialization"] not in ("scratch", "imagenet"):
        raise ValueError("model.initialization must be scratch or imagenet")
    if m.get("scratch_only", False) and m["initialization"] != "scratch":
        raise ValueError("This model is scratch-only")
    if "scratch_only" in m and type(m["scratch_only"]) is not bool:
        raise ValueError("model.scratch_only must be boolean")
    if type(m["input_size"]) is not int or m["input_size"] not in (224, 288):
        raise ValueError("model.input_size must be 224 or 288")
    for key in ("embedding_dim", "feature_dim"):
        _number(f"model.{key}", m.get(key), 1, integer=True)
    if m["num_classes"] is not None:
        _number("model.num_classes", m["num_classes"], 1, integer=True)
    _text("model.checkpoint_revision", m["checkpoint_revision"], optional=True)
    _number("model.scratch_drop_path_rate", m["scratch_drop_path_rate"], 0, 1)
    if m["scratch_drop_path_rate"] >= 1:
        raise ValueError("model.scratch_drop_path_rate must be in [0, 1)")
    if m["initialization"] == "scratch":
        m["checkpoint_revision"] = None
    # No hand-maintained timm argument allowlist.
    if not all(isinstance(k, str) for k in m["kwargs"]):
        raise ValueError("model.kwargs keys must be timm argument names")
    if "patch_size" in m["kwargs"]:
        patch = m["kwargs"]["patch_size"]
        _number("model.kwargs.patch_size", patch, 1, integer=True)
        if m["input_size"] % patch:
            raise ValueError("patch_size must divide input_size")
    transfer = m.get("patch_transfer")
    if transfer is not None:
        if "patch16_224" not in m["timm_name"]:
            raise ValueError("Patch transfer requires a named patch16_224 source topology")
        if not isinstance(transfer, dict) or set(transfer) != {"source_patch_size", "method"}:
            raise ValueError("model.patch_transfer needs source_patch_size and method")
        if transfer != {"source_patch_size": 16, "method": "bilinear"}:
            raise ValueError("Only bilinear patch-16-to-patch-8 transfer is supported")
        if m.get("kwargs", {}).get("patch_size") != 8:
            raise ValueError("model.patch_transfer requires model.kwargs.patch_size = 8")
    if "dynamic_img_size" in m["kwargs"] and type(m["kwargs"]["dynamic_img_size"]) is not bool:
        raise ValueError("model.kwargs.dynamic_img_size must be boolean")
    if m["timm_name"].startswith("deit_") and m["kwargs"].get("patch_size", 16) == 8 and transfer is None:
        raise ValueError("deit patch-8 requires explicit patch_transfer provenance, including scratch runs")
    for key in ("batch_size", "extraction_batch_size", "num_threads", "prefetch_factor"):
        _number(f"runtime.{key}", r[key], 1, integer=True)
    _number("runtime.num_workers", r["num_workers"], 0, integer=True)
    for key in ("persistent_workers", "pin_memory"):
        if type(r[key]) is not bool:
            raise ValueError(f"runtime.{key} must be boolean")
    if not isinstance(r["device"], str) or not re.fullmatch(r"cpu|mps|cuda(?::[0-9]+)?", r["device"]):
        raise ValueError("runtime.device must be cpu, mps, cuda, or cuda:N")
    for section, values, keys in (("runtime", r, ("seed",)), ("data", d, ("split_seed", "subset_seed", "sampler_seed", "protocol_seed"))):
        for key in keys:
            _number(f"{section}.{key}", values[key], 0, 2**32-1, integer=True)
    invariants = {"split_policy": "existing_manifest", "splits": {"train": "train", "validation": "val", "test": "test"},
        "person_column": "group", "identity_column": "identity", "subset_unit": "person", "stratify_by": "database",
        "nested_subsets": True, "exclude_nupt": True, "thu_view": "FV2", "mmcbnu_view": "ROIs", "fv_usm_view": "extractedvein"}
    for key, expected in invariants.items():
        if d[key] != expected or (type(expected) is bool and type(d[key]) is not bool):
            raise ValueError(f"data.{key} is a methodological invariant: {expected}")
    sources = {"finger_vein_database", "fv_usm", "mmcbnu", "thu"}
    if not isinstance(d["sources"], list) or not d["sources"] or any(not isinstance(s, str) or s not in sources for s in d["sources"]) or len(set(d["sources"])) != len(d["sources"]):
        raise ValueError("data.sources must select unique eligible vein databases")
    _number("data.subset_fraction", d["subset_fraction"], 0, 1, inclusive=False)
    if not isinstance(d["subset_fractions"], list) or not d["subset_fractions"]:
        raise ValueError("data.subset_fractions must be a nonempty grid")
    for value in d["subset_fractions"]:
        _number("data.subset_fractions", value, 0, 1, inclusive=False)
    if len(set(d["subset_fractions"])) != len(d["subset_fractions"]):
        raise ValueError("data.subset_fractions must not contain duplicates")
    supported_losses = ("cross_entropy_batch_hard_triplet", "arcface", "arcface_batch_hard_triplet")
    if t["optimizer"] != "adamw" or t["loss"] not in supported_losses:
        raise ValueError(f"training supports adamw and losses in {supported_losses}")
    _number("training.arcface_scale", t["arcface_scale"], 0, inclusive=False)
    _number("training.arcface_margin", t["arcface_margin"], 0, math.pi / 2)
    if t["arcface_margin"] >= math.pi / 2:
        raise ValueError("training.arcface_margin must be in [0, pi/2)")
    if t["lr_scheduler"] not in ("cosine", "plateau"):
        raise ValueError("training.lr_scheduler must be cosine or plateau")
    _number("training.min_lr_ratio", t["min_lr_ratio"], 0, 1)
    _number("training.plateau_factor", t["plateau_factor"], 0, 1, inclusive=False)
    if t["plateau_factor"] >= 1:
        raise ValueError("training.plateau_factor must be in (0, 1)")
    _number("training.plateau_patience", t["plateau_patience"], 1, integer=True)
    for key in ("no_weight_decay_1d", "freeze_backbone_bn"):
        if type(t[key]) is not bool:
            raise ValueError(f"training.{key} must be boolean")
    if t["batch_mixing"] not in ("single_database", "mixed_databases"):
        raise ValueError("training.batch_mixing must be single_database or mixed_databases")
    for key in ("max_epochs", "validation_interval"):
        _number(f"training.{key}", t[key], 1, integer=True)
    for key in ("warmup_epochs", "head_warmup_epochs", "triplet_warmup_epochs"):
        _number(f"training.{key}", t[key], 0, t["max_epochs"], integer=True)
    for key in ("identities_per_batch", "acquisitions_per_identity"):
        _number(f"training.{key}", t[key], 2, integer=True)
    if t["batches_per_epoch"] is not None:
        _number("training.batches_per_epoch", t["batches_per_epoch"], 1, integer=True)
    for key in ("scratch_lr", "backbone_lr", "head_lr", "gradient_clip_norm"):
        _number(f"training.{key}", t[key], 0, inclusive=False)
    for key in ("weight_decay", "triplet_margin", "triplet_weight"):
        _number(f"training.{key}", t[key], 0)
    if type(t["mixed_precision"]) is not bool:
        raise ValueError("training.mixed_precision must be boolean")
    if t.setdefault("amp_dtype", defaults["training"]["amp_dtype"]) not in ("float16", "bfloat16"):
        raise ValueError("training.amp_dtype must be float16 or bfloat16")
    _number("protocol.target_fmr", p["target_fmr"], 0)
    if p["target_fmr"] >= 1:
        raise ValueError("protocol.target_fmr must be in [0,1)")
    if not isinstance(p["extra_target_fmrs"], list):
        raise ValueError("protocol.extra_target_fmrs must be a list of FMR values in [0, 1)")
    for value in p["extra_target_fmrs"]:
        _number("protocol.extra_target_fmrs", value, 0)
        if value >= 1:
            raise ValueError("protocol.extra_target_fmrs entries must be in [0, 1)")
    if len(set(p["extra_target_fmrs"])) != len(p["extra_target_fmrs"]):
        raise ValueError("protocol.extra_target_fmrs must not contain duplicates")
    for key in ("enrolled_person_fraction", "validation_calibration_fraction"):
        if key == "enrolled_person_fraction" or p[key] is not None:
            _number(f"protocol.{key}", p[key], 0, inclusive=False)
            if p[key] >= 1:
                raise ValueError(f"protocol.{key} must be in (0,1)")
    for key, minimum in (("max_people_per_database", 2), ("max_probes_per_identity", 1)):
        if p[key] is not None:
            _number(f"protocol.{key}", p[key], minimum, integer=True)
    for key in ("gallery_sessions", "probe_sessions"):
        if not isinstance(p[key], dict) or set(p[key]) - sources:
            raise ValueError(f"protocol.{key} must map eligible database names to sessions")
        for session in p[key].values():
            _text(f"protocol.{key}", session)
    if set(p["gallery_sessions"]) != set(p["probe_sessions"]) or "fv_usm" not in p["gallery_sessions"]:
        raise ValueError("Session policy needs paired gallery/probe sessions, including FV-USM")
    if any(p["gallery_sessions"][db] == p["probe_sessions"][db] for db in p["gallery_sessions"]):
        raise ValueError("Gallery/probe sessions must differ")
    selector = config["selector"]
    if selector["mode"] not in ("none", "random", "guided"):
        raise ValueError("selector.mode supports none, random, or guided")
    if selector["mode"] != "none" and "deit" not in m["timm_name"]:
        raise ValueError("Subdivision currently supports only the DeiT VisionTransformer")
    _number("selector.fraction", selector["fraction"], 0, 1, inclusive=False)
    for key in ("subdivision_factor", "inference_draws"):
        _number(f"selector.{key}", selector[key], 1, integer=True)
    _number("selector.seed", selector["seed"], 0, 2**32-1, integer=True)
    if selector["subdivision_factor"] != 2:
        raise ValueError("This frozen subdivision contract requires subdivision_factor=2")
    if selector["inference_draws"] > 16:
        raise ValueError("selector.inference_draws must not exceed 16")
    invariants = {"rounding": "ceil", "eligibility": "any_content_pixel",
                  "position_interpolation": "bicubic", "image_interpolation": "bilinear",
                  "training_head_policy": "uniform_last_layer_head",
                  "inference_head_policy": "mean_cls_last_layer_heads",
                  "aggregation": "mean_normalized_embeddings_then_l2"}
    for key, expected in invariants.items():
        if selector[key] != expected:
            raise ValueError(f"Selector invariant {key} must be {expected!r}")
    if "patch_transfer" in m and m["initialization"] == "imagenet" and m["kwargs"].get("patch_size") == 8 and transfer is None:
        raise ValueError("ImageNet patch-8 initialization requires explicit model.patch_transfer provenance")
    tracking = config["tracking"]
    if type(tracking["enabled"]) is not bool or tracking["mode"] not in (None, "online", "offline", "disabled"):
        raise ValueError("Invalid tracking.enabled/mode")
    for key in ("project", "entity", "name"):
        _text(f"tracking.{key}", tracking[key], optional=key != "project")
    if not isinstance(tracking["tags"], list) or any(not isinstance(tag, str) for tag in tracking["tags"]):
        raise ValueError("tracking.tags must be a list of strings")
    gate = config["parameter_gate"]
    if type(gate["enabled"]) is not bool:
        raise ValueError("parameter_gate.enabled must be boolean")
    _number("parameter_gate.target", gate["target"], 0, inclusive=False)
    _number("parameter_gate.ceiling", gate["ceiling"], 0, inclusive=False)
    if not gate["target"] <= gate["ceiling"] < 1:
        raise ValueError("Parameter gate requires 0 < target <= ceiling < 1")
    for key in ("reference", "control"):
        _text(f"parameter_gate.{key}", gate[key])
    if not isinstance(gate["transformers"], list) or not gate["transformers"]:
        raise ValueError("parameter_gate.transformers must list canonical config paths")
    for path in gate["transformers"]:
        _text("parameter_gate.transformers", path)
    if "pilot" in config:
        pilot = config["pilot"]
        if pilot.keys() != schema["pilot"].keys():
            raise ValueError("pilot settings must include all pilot YAML fields")
        if pilot["database"] not in d["sources"]:
            raise ValueError("pilot.database must be an enabled data source")
        _number("pilot.pause_after_epochs", pilot["pause_after_epochs"], 1, t["max_epochs"]-1, integer=True)
        _number("pilot.max_cross_entropy", pilot["max_cross_entropy"], 0)
        _number("pilot.min_training_accuracy", pilot["min_training_accuracy"], 0, 1)
        _text("pilot.output_dir", pilot["output_dir"])
    for section, keys in (("data", ("root", "manifest", "artifact_dir")), ("runtime", ("output_dir",)), ("protocol", ("output_dir",))):
        for key in keys:
            _text(f"{section}.{key}", config[section][key])
            config[section][key] = str((PROJECT_ROOT / config[section][key]).resolve())
    config["preprocessing"] = resolve_preprocessing(m, config["preprocessing"])
    return config


def load_config(path, overrides=None, *, overlays=()):
    path = Path(path).resolve()
    config = _read_yaml(path)
    parent = config.pop("extends", None)
    base = _read_yaml(path.parent / parent) if parent else _read_yaml(PROJECT_ROOT / "configs/base.yaml")
    if "extends" in base:
        raise ValueError("Only one shared base config is supported")
    result = _merge(base, config)
    for overlay in overlays:
        result = _merge(result, _read_yaml(overlay))
    return validate_config(_merge(result, overrides or {}))


def extraction_override(paths):
    """Inference overrides may change batching, never the trained extractor."""
    size = None
    for path in paths:
        overlay = _read_yaml(path)
        if set(overlay) != {"runtime"} or not isinstance(overlay["runtime"], dict) or set(overlay["runtime"]) != {"extraction_batch_size"}:
            raise ValueError("Inference override supports only runtime.extraction_batch_size")
        size = overlay["runtime"]["extraction_batch_size"]
        _number("runtime.extraction_batch_size", size, 1, integer=True)
    return size


def resolve_extraction_batch_size(runtime, override=None):
    """Use an override, saved batch, or the shared YAML default for legacy files."""
    key = "extraction_batch_size"
    if key in runtime:
        _number(f"runtime.{key}", runtime[key], 1, integer=True)
    if override is not None:
        _number(f"runtime.{key} override", override, 1, integer=True)
        return override
    if key in runtime:
        return runtime[key]
    value = _read_yaml(PROJECT_ROOT / "configs/base.yaml")["runtime"][key]
    _number(f"runtime.{key}", value, 1, integer=True)
    return value
