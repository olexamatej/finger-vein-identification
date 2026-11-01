"""A plain training loop over caller-supplied (images, labels) batches."""
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
import yaml

from src.config import validate_config
from src.data import ManifestDataset, fingerprint
from src.checkpoints import loader_sampler, load_model, restore_random_state, save_checkpoint
from src.losses import embedding_loss
from src.models import build_model
from src.benchmark import parameter_gate
from src.preprocessing import resolve_preprocessing
from src.tracking import log_epoch, tracking_run


def train(config: dict, loader, output_dir: str | Path, *, validate=None, resume=None, stop_after=None, synthetic=False):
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
        config = {**config, "validation": validate.metadata}
    config = {**config, "preprocessing": resolve_preprocessing(config["model"], config.get("preprocessing"))}
    dataset_preprocessing = getattr(getattr(loader, "dataset", None), "preprocessing", config["preprocessing"])
    if dataset_preprocessing != config["preprocessing"]:
        raise ValueError("Training loader preprocessing differs from model/checkpoint configuration")
    settings = config["training"]
    if settings["optimizer"] != "adamw" or settings["loss"] != "cross_entropy_batch_hard_triplet":
        raise ValueError("Supported training setup: adamw and cross_entropy_batch_hard_triplet")
    epochs, warmup = settings["max_epochs"], settings["warmup_epochs"]
    interval = settings.get("validation_interval", 1)
    if type(interval) is not int or interval < 1:
        raise ValueError("validation_interval must be a positive integer")
    if epochs < 1 or not 0 <= warmup <= epochs or not 0 <= settings["head_warmup_epochs"] <= epochs:
        raise ValueError("Epoch counts must be positive; warmup must fit within max_epochs")
    if settings["triplet_margin"] < 0 or settings["triplet_weight"] < 0 or settings["gradient_clip_norm"] <= 0:
        raise ValueError("Invalid triplet settings or gradient clipping norm")
    if config["model"]["num_classes"] is None:
        raise ValueError("Set model.num_classes to the number of training identities")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    output = Path(output_dir)
    if not resume and (output / "latest.pt").exists():
        raise FileExistsError("Run already exists; resume it or choose another output directory")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(config["runtime"]["device"])
    torch.set_num_threads(config["runtime"]["num_threads"])
    seed = config["runtime"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    checkpoint = None
    if resume:
        model, checkpoint = load_model(resume, str(device))
        expected = checkpoint["config"]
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
        model = build_model(config["model"], preprocessing=config["preprocessing"], extraction_batch_size=config["runtime"]["extraction_batch_size"]).to(device)
    resolved = {**config, "input_kind": "synthetic" if synthetic else "manifest", "model": {**config["model"], "checkpoint_revision": model.checkpoint_revision}}
    gate = parameter_gate(config, model)
    (output / "parameter-gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    resolved["parameter_gate_result"] = gate
    heads = list(model.projection.parameters()) + list(model.classifier.parameters())
    transfer = config["model"]["initialization"] == "imagenet"
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": settings["backbone_lr"] if transfer else settings["scratch_lr"]},
        {"params": heads, "lr": settings["head_lr"] if transfer else settings["scratch_lr"]},
    ], weight_decay=settings["weight_decay"])

    def lr_factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = min(1.0, (epoch - warmup) / max(1, epochs - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    amp = settings["mixed_precision"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    with tracking_run(resolved, output, resume=bool(resume)) as run:
        if run is not None:
            run.summary.update({f"parameters/{key}": value for key, value in model.parameter_counts().items()})
        start, history, best = 0, [], None
        if checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
            start, history, best = checkpoint["epoch"] + 1, checkpoint["history"], checkpoint["best"]
            restore_random_state(checkpoint, loader)
        (output / "resolved-config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
        end = min(epochs, start + stop_after) if stop_after is not None else epochs
        for epoch in range(start, end):
            began = perf_counter()
            model.train()
            frozen = epoch < settings["head_warmup_epochs"]
            model.backbone.requires_grad_(not frozen)
            if frozen:
                model.backbone.eval()
            sampler = loader_sampler(loader)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            totals = {"loss": 0.0, "cross_entropy": 0.0, "triplet": 0.0}
            samples, updates = 0, 0
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    losses = embedding_loss(model(images), labels, settings)
                if not torch.isfinite(losses["loss"]):
                    raise RuntimeError("Nonfinite training loss")
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                samples += len(labels)
                updates += 1
                for key in totals:
                    totals[key] += float(losses[key].detach()) * len(labels)
            if not samples:
                raise ValueError("Training loader yielded no samples")
            row = {"epoch": epoch, **{k: v / samples for k, v in totals.items()},
                   "updates": updates, "image_exposures": samples,
                   "learning_rates": scheduler.get_last_lr(), "precision": "float16" if amp else "float32"}
            improved = False
            if validate is not None and ((epoch + 1) % interval == 0 or epoch + 1 == epochs):
                model.eval()
                with torch.inference_mode():
                    metrics = validate(model)
                if any(not math.isfinite(metrics[k]) or not 0 <= metrics[k] <= 1 for k in ("fnmr", "rank1")):
                    raise ValueError("Validation fnmr/rank1 must be finite fractions")
                score = (-metrics["fnmr"], metrics["rank1"])
                improved = best is None or score > best
                if improved:
                    best = score
                row["validation"] = metrics
            row["seconds"] = perf_counter() - began
            history.append(row)
            log_epoch(run, row)
            scheduler.step()
            save_checkpoint(output / "latest.pt", model, optimizer, scheduler, scaler, resolved, epoch, history, best, loader)
            if improved:
                save_checkpoint(output / "best.pt", model, optimizer, scheduler, scaler, resolved, epoch, history, best, loader)
            (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        return model.eval(), history
