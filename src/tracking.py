"""Optional W&B run lifecycle and epoch metrics."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from uuid import uuid4


@contextmanager
def tracking_run(config: dict, output: Path, *, resume=False):
    settings = config.get("tracking", {})
    if not settings.get("enabled", False):
        yield None
        return
    import wandb

    metadata_path = output / "wandb-run.json"
    previous = json.loads(metadata_path.read_text()) if resume and metadata_path.exists() else {}
    with wandb.init(
        id=previous.get("id") or uuid4().hex[:8],
        project=previous.get("project") or os.getenv("WANDB_PROJECT") or settings["project"],
        entity=previous.get("entity") or os.getenv("WANDB_ENTITY") or settings.get("entity"),
        name=settings.get("name"), tags=settings.get("tags", []),
        mode=settings.get("mode"), resume="allow" if previous else None,
        dir=str(output.resolve()), save_code=False,
        settings=wandb.Settings(disable_git=True, console="off"),
        config={"model": config["model"], "training": config["training"],
                "seed": config["runtime"]["seed"], "device": config["runtime"]["device"]},
    ) as run:
        metadata_path.write_text(json.dumps({"id": run.id, "project": run.project,
                                            "entity": run.entity, "url": run.url}, indent=2) + "\n")
        yield run


def log_epoch(run, row: dict):
    if run is None:
        return
    metrics = {f"train/{key}": row[key] for key in
               ("loss", "cross_entropy", "triplet", "updates", "image_exposures")}
    metrics.update({"epoch": row["epoch"], "epoch_seconds": row["seconds"],
                    "lr/backbone": row["learning_rates"][0], "lr/head": row["learning_rates"][1]})
    metrics.update({f"validation/{key}": value for key, value in row.get("validation", {}).items()})
    run.log(metrics, step=row["epoch"])
