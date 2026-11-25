"""Manifest training with checkpoint/resume and frozen validation protocols."""
import json
import math
from pathlib import Path
import random
from datetime import datetime, timezone
from time import perf_counter, time

import numpy as np
import torch
import yaml

from src.artifacts import atomic_write_text
from src.config import validate_config
from src.data import ManifestDataset, fingerprint
from src.checkpoints import loader_sampler, load_model, restore_random_state, save_checkpoint
from src.losses import embedding_loss
from src.models import build_model
from src.benchmark import parameter_gate
from src.tracking import log_epoch, tracking_run
from src.subdivision import selector_settings


def _training_precision(settings, device):
    if device.type != "cuda" or not settings["mixed_precision"]:
        return "float32"
    precision = settings["amp_dtype"]
    if precision == "bfloat16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                return "float32"
    return precision


def _step_optimizer(model, optimizer, scaler, max_grad_norm):
    scaler.unscale_(optimizer)
    amp = scaler.is_enabled()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=not amp)
    if amp and not torch.isfinite(norm):
        # unscale_ records overflows. Discard this step and let the scaler back off.
        previous_scale = scaler.get_scale()
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            raise RuntimeError("Nonfinite gradient norm without an AMP overflow")
        return False
    scaler.step(optimizer)
    scaler.update()
    return True


def _split_decay_params(module, weight_decay, no_decay_1d):
    if not no_decay_1d or weight_decay == 0:
        return list(module.parameters()), []
    skip = set(module.no_weight_decay()) if hasattr(module, "no_weight_decay") else set()
    skip.update({"pos_embed", "cls_token", "dist_token", "mask_token"})
    decay, no_decay = [], []
    for name, param in module.named_parameters():
        if param.ndim <= 1 or name.endswith(".bias") or name in skip or name.split(".")[-1] in skip:
            no_decay.append(param)
        else:
            decay.append(param)
    return decay, no_decay


def _build_optimizer_groups(model, settings, *, transfer):
    backbone_lr = settings["backbone_lr"] if transfer else settings["scratch_lr"]
    head_lr = settings["head_lr"] if transfer else settings["scratch_lr"]
    wd = settings["weight_decay"]
    no_decay_1d = settings.get("no_weight_decay_1d", False)
    groups = []
    b_decay, b_nodecay = _split_decay_params(model.backbone, wd, no_decay_1d)
    if b_decay:
        groups.append({"params": b_decay, "lr": backbone_lr, "weight_decay": wd, "role": "backbone"})
    if b_nodecay:
        groups.append({"params": b_nodecay, "lr": backbone_lr, "weight_decay": 0.0, "role": "backbone"})
    h_decay, h_nodecay = [], []
    for module in (model.projection, model.classifier):
        d, nd = _split_decay_params(module, wd, no_decay_1d)
        h_decay.extend(d)
        h_nodecay.extend(nd)
    if h_decay:
        groups.append({"params": h_decay, "lr": head_lr, "weight_decay": wd, "role": "head"})
    if h_nodecay:
        groups.append({"params": h_nodecay, "lr": head_lr, "weight_decay": 0.0, "role": "head"})
    return groups


def _role_learning_rates(optimizer):
    backbone_lr = next(g["lr"] for g in optimizer.param_groups if g.get("role") == "backbone")
    head_lr = next(g["lr"] for g in optimizer.param_groups if g.get("role") == "head")
    return [backbone_lr, head_lr]


def train(config: dict, loader, output_dir: str | Path, *, validate=None, resume=None, stop_after=None,
          synthetic=False, wall_deadline=None):
    """Train; optionally select best by validation fnmr, then rank1.

    `validate(model)` must use validation-only embedding protocols and return
    {'fnmr': macro_fnmr_at_calibrated_fmr, 'rank1': macro_closed_set_rank1}.
    Without it, only latest.pt is saved. stop_after permits epoch-boundary pauses.
    """
    config = validate_config(config)
    if not synthetic:
        dataset = getattr(loader, "dataset", None)
        sampler = loader_sampler(loader)
        provenance = config.get("data_provenance")
        if not isinstance(dataset, ManifestDataset) or not dataset.training or not provenance:
            raise ValueError("Production training requires a manifest loader with data provenance; synthetic=True is tests/dry-run only")
        mapping = {identity: i for i, identity in enumerate(sorted({r["identity"] for r in dataset.rows}))}
        if dataset.class_mapping != mapping or len(mapping) != config["model"]["num_classes"]:
            raise ValueError("Training label/class mapping contract changed")
        if any(r["split"] != "train" for r in dataset.rows):
            raise ValueError("Production training requires train rows only")
        if not hasattr(sampler, "metadata") or sampler.metadata["rows_id"] != fingerprint(dataset.rows):
            raise ValueError("Training acquisition fingerprint differs from sampler")
        if provenance["class_mapping_id"] != fingerprint(mapping) or provenance["sampler_id"] != fingerprint(sampler.metadata):
            raise ValueError("Training class mapping or sampler provenance changed")
        if validate is not None and not isinstance(getattr(validate, "metadata", None), dict):
            raise ValueError("Production validation requires frozen-protocol metadata")
    if config.get("validation") and (validate is None or getattr(validate, "metadata", None) != config["validation"]):
        raise ValueError("Recorded validation requires the actual matching validator; pass --validation")
    if validate is not None and hasattr(validate, "metadata"):
        if validate.metadata.get("target_fmr") != config["protocol"]["target_fmr"]:
            raise ValueError("Configured validation protocol target_fmr differs from protocol.target_fmr")
        config = {**config, "validation": validate.metadata}
    dataset_preprocessing = getattr(getattr(loader, "dataset", None), "preprocessing", config["preprocessing"])
    if dataset_preprocessing != config["preprocessing"]:
        raise ValueError("Training loader preprocessing differs from model/checkpoint configuration")
    settings = config["training"]
    epochs, warmup = settings["max_epochs"], settings["warmup_epochs"]
    interval = settings["validation_interval"]
    if config["model"]["num_classes"] is None:
        raise ValueError("Set model.num_classes to the number of training identities")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    output = Path(output_dir)
    if not resume and (output / "latest.pt").exists():
        raise FileExistsError("Run already exists; resume it or choose another output directory")
    output.mkdir(parents=True, exist_ok=True)
    from src.artifacts import write_text_once
    from src.runtime import binding, environment_metadata
    environment = environment_metadata()
    environment_path = output / "environment.json"
    if environment_path.exists():
        if binding(json.loads(environment_path.read_text())) != binding(environment):
            raise ValueError("Resume requires the recorded code, Python/package versions and dependency lock. "
                             "Use the original checkout/environment or start a new run if provenance was not recorded.")
    else:
        write_text_once(environment_path, json.dumps(environment, indent=2, sort_keys=True, allow_nan=False) + "\n")
    observations = getattr(loader, "runtime_observations", None)
    if observations is not None:
        print(json.dumps({"event": "loader_runtime", **observations}, allow_nan=False), flush=True)
    device = torch.device(config["runtime"]["device"])
    torch.set_num_threads(config["runtime"]["num_threads"])
    seed = config["runtime"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if wall_deadline is not None and (not math.isfinite(wall_deadline) or wall_deadline <= 0):
        raise ValueError("wall_deadline must be a finite Unix timestamp")
    checkpoint = None
    if resume:
        model, checkpoint = load_model(resume, str(device), extraction_batch_size=config["runtime"]["extraction_batch_size"])
        expected = checkpoint["config"]
        if checkpoint.get("environment_binding") != binding(environment):
            raise ValueError("Checkpoint lacks matching executable and dependency provenance; use the original version.")
        if selector_settings(config) != selector_settings(expected):
            raise ValueError("Resume must use the saved selector settings")
        requested_revision = config["model"]["checkpoint_revision"]
        if (config["model"]["initialization"] == "imagenet" and requested_revision is not None
                and requested_revision != expected["model"]["checkpoint_revision"]):
            raise ValueError("Resume must use the saved pretrained checkpoint revision")
        if expected.get("input_kind") != ("synthetic" if synthetic else "manifest"):
            raise ValueError("Resume input kind/provenance contract differs")
        if expected.get("validation") and (validate is None or getattr(validate, "metadata", None) != expected["validation"]):
            raise ValueError("Resume validation protocol requires the actual matching validator; pass --validation")
        if config.get("data_provenance") != expected.get("data_provenance") or config["runtime"]["seed"] != expected["runtime"]["seed"]:
            raise ValueError("Resume data fingerprint, subset, preprocessing, sampler or training seed changed")
        if checkpoint.get("class_mapping") != getattr(getattr(loader, "dataset", None), "class_mapping", None):
            raise ValueError("Resume training class mapping changed")
        if config.get("preprocessing") != expected.get("preprocessing", config.get("preprocessing")):
            raise ValueError("Resume preprocessing or training augmentation changed")
        if config.get("parameter_gate") != expected.get("parameter_gate"):
            raise ValueError("Resume parameter gate policy changed")
        if config.get("validation") != expected.get("validation"):
            raise ValueError("Resume must use the saved validation protocol")
        if {**config["model"], "checkpoint_revision": expected["model"]["checkpoint_revision"]} != expected["model"] or settings != expected["training"]:
            raise ValueError("Resume must use the saved model and training settings")
    else:
        model = build_model(config["model"], preprocessing=config["preprocessing"], extraction_batch_size=config["runtime"]["extraction_batch_size"],
                            selector=config.get("selector")).to(device)
    torch.set_num_threads(config["runtime"]["num_threads"])
    deadline = wall_deadline if wall_deadline is not None else (checkpoint or {}).get("wall_deadline")
    checkpoint_metadata = {"wall_deadline": deadline, "environment_binding": binding(environment)}
    resolved = {**config, "input_kind": "synthetic" if synthetic else "manifest", "model": {**config["model"], "checkpoint_revision": model.checkpoint_revision}}
    gate = parameter_gate(config, model)
    atomic_write_text(output / "parameter-gate.json", json.dumps(gate, indent=2, allow_nan=False) + "\n")
    resolved["parameter_gate_result"] = gate
    transfer = config["model"]["initialization"] == "imagenet"
    optimizer = torch.optim.AdamW(_build_optimizer_groups(model, settings, transfer=transfer))
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    scheduler_kind = settings.get("lr_scheduler", "cosine")
    min_lr_ratio = settings.get("min_lr_ratio", 0.0)
    if scheduler_kind == "plateau":
        if validate is None:
            raise ValueError("training.lr_scheduler='plateau' requires a validation protocol")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=settings.get("plateau_factor", 0.5),
            patience=settings.get("plateau_patience", 10),
            min_lr=[lr * min_lr_ratio for lr in base_lrs],
        )
    else:
        def lr_factor(epoch):
            if warmup and epoch < warmup:
                return (epoch + 1) / warmup
            progress = min(1.0, (epoch - warmup) / max(1, epochs - warmup))
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    precision = _training_precision(settings, device)
    amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(precision)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "float16")
    with tracking_run(resolved, output, resume=bool(resume)) as run:
        if run is not None:
            run.summary.update({f"parameters/{key}": value for key, value in model.parameter_counts().items()})
        start, history, best = 0, [], None
        pending = None
        if checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
            pending = checkpoint.get("validation_pending")
            start = checkpoint["epoch"] if pending is not None else checkpoint["epoch"] + 1
            history, best = checkpoint["history"], checkpoint["best"]
            if pending is not None:
                if pending.get("epoch") != start or not history or "validation" in history[-1]:
                    raise ValueError("Resume has an inconsistent pending-validation marker")
            restore_random_state(checkpoint, loader)
        atomic_write_text(output / "resolved-config.yaml", yaml.safe_dump(resolved, sort_keys=False))
        end = min(epochs, start + stop_after) if stop_after is not None else epochs
        stopped_reason = "completed"
        best_epoch = next((row["epoch"] for row in history if "validation" in row
                           and (-row["validation"]["fnmr"], row["validation"]["rank1"]) == best), None)
        for epoch in range(start, end):
            resuming_validation = pending is not None
            # Validation is never interrupted between measuring candidates and publishing best/latest.
            if not resuming_validation and deadline is not None:
                previous_seconds = max((item["seconds"] + item.get("validation_seconds", 0)
                                        + item.get("checkpoint_seconds", 0) for item in history), default=0)
                if time() + previous_seconds >= deadline:
                    stopped_reason = "wall_deadline"
                    break
            improved = False
            due = validate is not None and ((epoch + 1) % interval == 0 or epoch + 1 == epochs)
            if resuming_validation:
                if not due or validate is None:
                    raise ValueError("Pending validation requires the original validator at the saved epoch")
                row = history[-1]
            else:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                began = perf_counter()
                model.train()
                frozen = epoch < settings["head_warmup_epochs"]
                model.backbone.requires_grad_(not frozen)
                if frozen:
                    model.backbone.eval()
                elif settings.get("freeze_backbone_bn", False):
                    for module in model.backbone.modules():
                        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                            module.eval()
                if scheduler_kind == "plateau" and warmup and epoch < warmup:
                    scale = (epoch + 1) / warmup
                    for group, base_lr in zip(optimizer.param_groups, base_lrs):
                        group["lr"] = base_lr * scale
                triplet_warmup = settings.get("triplet_warmup_epochs", 0)
                if triplet_warmup > 0 and epoch < triplet_warmup:
                    epoch_settings = {**settings, "triplet_weight": settings["triplet_weight"] * (epoch / triplet_warmup)}
                else:
                    epoch_settings = settings
                sampler = loader_sampler(loader)
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)
                totals = {"loss": 0.0, "cross_entropy": 0.0, "triplet": 0.0}
                samples, updates, skipped = 0, 0, 0
                for batch in loader:
                    images, labels = batch[:2]
                    images, labels = images.to(device), labels.to(device)
                    if len(batch) == 4:
                        if getattr(model, "selector", {}).get("mode", "none") == "none":
                            raise ValueError("Content-mask training batches require an active selector")
                        model.backbone.set_selector_context(batch[3], batch[2].to(device), draw=0)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        losses = embedding_loss(
                            model(images), labels, epoch_settings,
                            classifier_weight=model.classifier.weight if model.classifier is not None else None,
                        )
                    if not torch.isfinite(losses["loss"]):
                        raise RuntimeError("Nonfinite training loss")
                    scaler.scale(losses["loss"]).backward()
                    if _step_optimizer(model, optimizer, scaler, settings["gradient_clip_norm"]):
                        updates += 1
                    else:
                        skipped += 1
                    samples += len(labels)
                    for key in totals:
                        totals[key] += float(losses[key].detach()) * len(labels)
                if not samples:
                    raise ValueError("Training loader yielded no samples")
                if not updates:
                    raise RuntimeError(f"AMP skipped all {skipped} optimizer steps in epoch {epoch + 1}")
                row = {"epoch": epoch, **{k: v / samples for k, v in totals.items()},
                       "updates": updates, "image_exposures": samples,
                       "learning_rates": _role_learning_rates(optimizer), "precision": precision,
                       "seconds": perf_counter() - began}
                if amp_dtype is not None:
                    row["amp_skipped_updates"] = skipped
                if device.type == "cuda":
                    row["training_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    row["training_cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                usage = getattr(sampler, "last_usage", None)
                if usage is not None:
                    # Per-identity details are reproducible via planned_usage(epoch); checkpoints keep compact counts.
                    row["sampler_usage"] = {key: value for key, value in usage.items() if key != "identity_image_exposures"}
                history.append(row)
                if scheduler_kind != "plateau":
                    scheduler.step()
                # Recovery revalidates this exact epoch before advancing; no update is lost or repeated.
                checkpoint_began = perf_counter()
                save_checkpoint(output / "latest.pt", model, optimizer, scheduler, scaler, resolved,
                                epoch, history, best, loader,
                                extra={**checkpoint_metadata, "validation_pending": ({"epoch": epoch} if due else None)})
                row["checkpoint_seconds"] = perf_counter() - checkpoint_began
            if due:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                validation_began = perf_counter()
                model.eval()
                # Calibration remains fixed across candidates. Supplying a disjoint validation
                # calibration protocol avoids reusing images for calibration; otherwise the shared-val
                # selection bias stays documented and test remains untouched until everything freezes.
                with torch.inference_mode():
                    metrics = validate(model)
                if any(not math.isfinite(metrics[k]) or not 0 <= metrics[k] <= 1 for k in ("fnmr", "rank1")):
                    raise ValueError("Validation fnmr/rank1 must be finite fractions")
                score = (-metrics["fnmr"], metrics["rank1"])
                improved = best is None or score > best
                if improved:
                    best, best_epoch = score, epoch
                row["validation"] = metrics
                row["validation_seconds"] = perf_counter() - validation_began
                if device.type == "cuda":
                    row["validation_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    row["validation_cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                telemetry = getattr(validate, "last_telemetry", None)
                if telemetry is not None:
                    row["validation_telemetry"] = telemetry
                if scheduler_kind == "plateau" and epoch >= warmup:
                    scheduler.step(metrics["fnmr"])
                pending = None
            log_epoch(run, row)
            checkpoint_began = perf_counter()
            if improved:
                save_checkpoint(output / "best.pt", model, optimizer, scheduler, scaler, resolved,
                                epoch, history, best, loader,
                                extra={**checkpoint_metadata, "validation_pending": None})
            if due:
                save_checkpoint(output / "latest.pt", model, optimizer, scheduler, scaler, resolved,
                                epoch, history, best, loader,
                                extra={**checkpoint_metadata, "validation_pending": None})
            row["checkpoint_seconds"] = row.get("checkpoint_seconds", 0) + perf_counter() - checkpoint_began
            atomic_write_text(output / "history.json", json.dumps(history, indent=2, allow_nan=False) + "\n")
            if deadline is not None and time() >= deadline:
                stopped_reason = "wall_deadline"
                break
        else:
            if end < epochs:
                stopped_reason = "epoch_boundary"
        atomic_write_text(output / "history.json", json.dumps(history, indent=2, allow_nan=False) + "\n")
        stopping = {"version": 1, "reason": stopped_reason, "last_saved_epoch": history[-1]["epoch"] if history else None,
                    "best_validation_epoch": best_epoch,
                    "best_selection": list(best) if best is not None else None,
                    "completed_epochs": len(history), "requested_epochs": epochs,
                    "validation_pending": pending,
                    "wall_deadline_utc": (datetime.fromtimestamp(deadline, timezone.utc).isoformat()
                                           if deadline is not None else None),
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
        atomic_write_text(output / "stopping.json", json.dumps(stopping, indent=2, allow_nan=False) + "\n")
        return model.eval(), history
