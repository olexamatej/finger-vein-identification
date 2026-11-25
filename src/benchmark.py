"""Measure batch-one extraction latency and deployed parameter matching."""
from copy import deepcopy
from math import ceil
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import timm.utils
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


def fuse_conv_bn_for_inference(model):
    """Return a deep-copied model with Conv+BatchNorm layers fused, plus count of fused BN layers."""
    bn_types = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)
    before = sum(isinstance(module, bn_types) for module in model.backbone.modules())
    if before == 0:
        return None, 0
    fused = deepcopy(model).eval()
    fused.backbone = timm.utils.reparameterize_model(fused.backbone, inplace=True)
    after = sum(isinstance(module, bn_types) for module in fused.backbone.modules())
    fused_layers = before - after
    if fused_layers <= 0:
        return None, 0
    return fused, fused_layers


@torch.inference_mode()
def benchmark_extraction(model, image_path, *, warmup=30, iterations=200, precision="fp32"):
    """Benchmark resident encode and end-to-end inference, with fixed measurable boundaries."""
    if type(warmup) is not int or warmup < 0:
        raise ValueError("Warmup must be a nonnegative integer")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("Iterations must be a positive integer")

    if precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("Benchmark precision must be fp32, bf16, or fp16")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    model.eval()
    model.to(dtype=dtype)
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

    process_rss_before = _process_peak_rss()

    from src.caching import sha256_file
    image_sha256 = sha256_file(image_path)
    keys = [image_sha256]

    def prepare():
        return prepare_images(image_path, model.preprocessing)[0]

    cpu_images, content_masks, _ = prepare_images(image_path, model.preprocessing)
    content_masks = content_masks[:, 0]
    def encode_tensor(images):
        return model.encode(images, keys=keys, content_masks=content_masks)
    images = cpu_images.to(device=device, dtype=dtype)
    if images.ndim != 4 or images.shape[0] != 1:
        raise ValueError("Benchmark needs exactly one image")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    extraction = _measure_latency(lambda: encode_tensor(images), warmup, iterations, synchronize=synchronize)
    memory = {
        "scope": "Resident batch-1 encode including baseline allocations and warmup, before FLOP profiling",
        "device_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "device_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "device_allocated_bytes": torch.cuda.memory_allocated(device) if device.type == "cuda" else None,
        "device_reserved_bytes": torch.cuda.memory_reserved(device) if device.type == "cuda" else None,
        "process_peak_rss_bytes": _process_peak_rss(),
        "process_peak_rss_before_bytes": process_rss_before,
        "model_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
    }
    transfer = _measure_latency(lambda: cpu_images.to(device=device, dtype=dtype), warmup, iterations,
                                synchronize=synchronize)
    def end_to_end():
        encode_tensor(prepare().to(device=device, dtype=dtype))
    complete = _measure_latency(end_to_end, warmup, iterations, synchronize=synchronize)
    embedding = encode_tensor(images)
    if not torch.isfinite(embedding).all():
        raise ValueError("Model returned a nonfinite embedding")

    preprocessing = _measure_latency(prepare, warmup, iterations)
    from torch.utils.flop_counter import FlopCounterMode
    counter = FlopCounterMode(display=False)
    with counter:
        encode_tensor(images)
    flops = counter.get_total_flops()
    if not isinstance(flops, int) or flops <= 0:
        raise ValueError("Compute profiler did not count model operations; do not compare zero FLOPs")
    fused_bn = None
    fused_model, fused_layers = fuse_conv_bn_for_inference(model)
    if fused_model is not None:
        fused_model = fused_model.to(device=device, dtype=dtype)
        def encode_fused(batch):
            return fused_model.encode(batch, keys=keys, content_masks=content_masks)
        fused_out = encode_fused(images)
        max_abs_diff = float((embedding.float() - fused_out.float()).abs().max().item())
        if not torch.isfinite(fused_out).all() or max_abs_diff > 1e-2:
            raise ValueError(f"Fused Conv+BN model diverged from unfused output (max_abs_diff={max_abs_diff})")
        fused_extraction = _measure_latency(lambda: encode_fused(images), warmup, iterations, synchronize=synchronize)
        fused_complete = _measure_latency(
            lambda: encode_fused(prepare().to(device=device, dtype=dtype)), warmup, iterations, synchronize=synchronize)
        fused_bn = {
            "fused_layers": fused_layers,
            "embedding": fused_extraction,
            "end_to_end": fused_complete,
            "speedup_vs_unfused": extraction["median_ms"] / fused_extraction["median_ms"] if fused_extraction["median_ms"] > 0 else None,
            "max_abs_diff": max_abs_diff,
        }
    report = {
        "embedding": extraction, "preprocessing": preprocessing, "device_transfer": transfer,
        "end_to_end": complete,
        "precision": precision, "parameter_counts": model.parameter_counts(), "memory": memory,
        "compute": {"forward_flops": flops, "forward_macs": None,
                    "method": "torch.utils.flop_counter.FlopCounterMode",
                    "scope": "one batch-1 normalized model.encode call",
                    "warning": "Counts include intercepted operations; custom/unregistered kernels need source inspection. MACs are not inferred by dividing FLOPs."},
        "warmup": warmup, "iterations": iterations, "p95_method": "nearest_rank",
        "batch_size": 1, "input_shape": list(images.shape), "embedding_dim": embedding.shape[-1],
        "preprocessing_id": preprocessing_id(model.preprocessing),
        "image_sha256": image_sha256, "selector": getattr(model, "selector", None),
        "device": str(device), "dtype": str(parameter.dtype).removeprefix("torch."),
        "torch_num_threads": torch.get_num_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_version": str(torch.__version__), "torch_cuda_version": torch.version.cuda,
        "hardware": hardware,
    }
    if fused_bn is not None:
        report["fused_bn"] = fused_bn
    return report


def _process_peak_rss():
    """Process-lifetime high-water RSS, explicitly not an isolated model allocation."""
    import resource
    import sys
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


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
