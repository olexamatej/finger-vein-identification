"""Measure deployed parameter matching using model definitions from YAML."""
import torch

from src.config import PROJECT_ROOT, load_config
from src.models import build_model


def parameter_gate(config, model):
    settings = config.get("parameter_gate", {})
    if not settings.get("enabled", False):
        return {"enabled": False}
    target, ceiling = settings["target"], settings["ceiling"]
    if not 0 < target <= ceiling < 1:
        raise ValueError("Parameter gate needs 0 < target <= ceiling < 1")
    paths = [settings["reference"], settings["control"], *settings["transformers"]]
    counts = {}
    with torch.random.fork_rng(devices=[]):
        for path in paths:
            reference = load_config(PROJECT_ROOT / path, {"model": {
                "initialization": "scratch", "num_classes": None,
                "embedding_dim": config["model"]["embedding_dim"], "input_size": config["model"]["input_size"]}})
            candidate = build_model(reference["model"], preprocessing=reference["preprocessing"])
            counts[path] = candidate.parameter_counts()["deployed"]
            del candidate
    stock, control = counts[settings["reference"]], counts[settings["control"]]
    def comparison(parameters, reference):
        mismatch = abs(parameters - reference) / reference
        return {"relative_mismatch": mismatch, "within_target": mismatch <= target,
                "within_ceiling": mismatch <= ceiling}
    transformers = {path: {"deployed": counts[path], "stock": comparison(counts[path], stock),
                           "control": comparison(counts[path], control)} for path in settings["transformers"]}
    return {"enabled": True, "target": target, "ceiling": ceiling,
            "common_settings": {"input_size":config["model"]["input_size"], "embedding_dim":config["model"]["embedding_dim"]},
            "canonical_architectures": {"counts": counts,
            "transformers": transformers,
            "requires_scratch_control": any(not row["stock"]["within_ceiling"] for row in transformers.values()),
            "control_within_target": all(row["control"]["within_target"] for row in transformers.values())},
            "current_model": {"model_config_including_overrides": config["model"],
                              "deployed": model.parameter_counts()["deployed"],
                              "control": comparison(model.parameter_counts()["deployed"], control),
                              "stock": comparison(model.parameter_counts()["deployed"], stock)}}
