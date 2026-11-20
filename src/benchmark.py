"""Measure batch-one extraction latency and deployed parameter matching."""
from math import ceil
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import torch

from src.config import PROJECT_ROOT, load_config
from src.models import build_model
from src.preprocessing import prepare_images, preprocessing_id


def _measure_latency(operation, warmup, iterations, *, synchronize=None):
    for _ in range(warmup):
        operation()
    samples = []
    for _ in range(iterations):
        if synchronize is not None:
            synchronize()
        started = perf_counter_ns()
        operation()
        if synchronize is not None:
            synchronize()
        samples.append((perf_counter_ns() - started) / 1_000_000)
    return {"median_ms": median(samples),
            "p95_ms": sorted(samples)[ceil(.95 * len(samples)) - 1]}


def _cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.partition(":")[0].strip() in ("model name", "Hardware"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


@torch.inference_mode()
def benchmark_extraction(model, image_path, *, warmup=30, iterations=200):
    """Benchmark one model-resident tensor and time CPU image preparation separately."""
    if type(warmup) is not int or warmup < 0:
        raise ValueError("Warmup must be a nonnegative integer")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("Iterations must be a positive integer")

    model.eval()
    parameter = next(model.parameters())
    device = parameter.device
    hardware = {"cpu": _cpu_name(), "platform": platform.platform(),
                "architecture": platform.machine(), "accelerator": None}
    synchronize = None
    if device.type == "cuda":
        hardware["accelerator"] = torch.cuda.get_device_name(device)
        synchronize = lambda: torch.cuda.synchronize(device)
    elif device.type == "mps":
        hardware["accelerator"] = platform.machine() + " (Apple Metal)"
        synchronize = torch.mps.synchronize
    elif device.type != "cpu":
        raise ValueError(f"Unsupported benchmark device: {device}")

    def prepare():
        return prepare_images(image_path, model.preprocessing)[0]

    images = prepare().to(device=device, dtype=parameter.dtype)
    if images.ndim != 4 or images.shape[0] != 1:
        raise ValueError("Benchmark needs exactly one image")
    extraction = _measure_latency(lambda: model.encode(images), warmup, iterations, synchronize=synchronize)
    embedding = model.encode(images)
    if not torch.isfinite(embedding).all():
        raise ValueError("Model returned a nonfinite embedding")

    preprocessing = _measure_latency(prepare, warmup, iterations)
    return {
        "embedding": extraction, "preprocessing": preprocessing,
        "warmup": warmup, "iterations": iterations, "p95_method": "nearest_rank",
        "batch_size": 1, "input_shape": list(images.shape), "embedding_dim": embedding.shape[-1],
        "preprocessing_id": preprocessing_id(model.preprocessing),
        "device": str(device), "dtype": str(parameter.dtype).removeprefix("torch."),
        "torch_num_threads": torch.get_num_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_version": str(torch.__version__), "torch_cuda_version": torch.version.cuda,
        "hardware": hardware,
    }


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
