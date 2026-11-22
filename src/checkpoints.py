"""Save full training state; rebuild saved models offline for inference/resume."""
from pathlib import Path
import random

import numpy as np
import torch

from src.artifacts import atomic_torch_save
from src.config import resolve_extraction_batch_size
from src.models import build_model
from src.preprocessing import preprocessing_id


def load_model(path: str | Path, device: str = "cpu", *, extraction_batch_size=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    size = resolve_extraction_batch_size(config["runtime"], extraction_batch_size)
    torch.set_num_threads(config["runtime"]["num_threads"])
    # All trained weights are in the checkpoint; do not fetch ImageNet again.
    model = build_model({**config["model"], "initialization": "scratch"},
                        preprocessing=checkpoint.get("preprocessing") or config.get("preprocessing"),
                        extraction_batch_size=size, selector=config.get("selector"))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.checkpoint_revision = config["model"]["checkpoint_revision"]
    from src.artifacts import sha256
    model.checkpoint_sha256 = sha256(path)
    return model.to(device).eval(), checkpoint


def loader_sampler(loader):
    batch_sampler = getattr(loader, "batch_sampler", None)
    if hasattr(batch_sampler, "state_dict"):
        return batch_sampler
    return getattr(loader, "sampler", None)


def save_checkpoint(path, model, optimizer, scheduler, scaler, config, epoch, history, best, loader, *, extra=None):
    numpy_state = np.random.get_state()
    generator = getattr(loader, "generator", None)
    sampler = loader_sampler(loader)
    state = {
        "config": config, "class_mapping": getattr(getattr(loader, "dataset", None), "class_mapping", None), "epoch": epoch, "history": history, "best": best,
        "model": model.state_dict(), "preprocessing": model.preprocessing,
        "preprocessing_id": preprocessing_id(model.preprocessing), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                "numpy": (numpy_state[0], torch.tensor(numpy_state[1].astype(np.int64)), *numpy_state[2:]),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        "loader_generator": generator.get_state() if generator is not None else None,
        "sampler": sampler.state_dict() if hasattr(sampler, "state_dict") else None,
    }
    if extra:
        if set(extra) & set(state):
            raise ValueError("Checkpoint extension cannot overwrite core training fields")
        state.update(extra)
    atomic_torch_save(path, state)


def restore_random_state(checkpoint, loader):
    rng = checkpoint["rng"]
    torch.set_rng_state(rng["torch"])
    random.setstate(rng["python"])
    numpy_state = rng["numpy"]
    np.random.set_state((numpy_state[0], numpy_state[1].numpy().astype(np.uint32), *numpy_state[2:]))
    if rng["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    if checkpoint["loader_generator"] is not None:
        if getattr(loader, "generator", None) is None:
            raise ValueError("Resume requires a loader with its own torch.Generator, as before")
        loader.generator.set_state(checkpoint["loader_generator"])
    sampler = loader_sampler(loader)
    if checkpoint["sampler"] is not None:
        if not hasattr(sampler, "load_state_dict"):
            raise ValueError("Resume requires a sampler supporting load_state_dict")
        sampler.load_state_dict(checkpoint["sampler"])
