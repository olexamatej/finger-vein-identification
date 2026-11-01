"""Small real-data overfit/resume/validation pilot; never evaluates test data."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from src.checkpoints import load_model
from src.config import PROJECT_ROOT
from src.data import PKBatchSampler, build_training_loader, select_training_rows
from src.evaluation import calibrate, embed_protocol, evaluate, make_validator, write_result
from src.inference import checkpoint_hash, enroll_protocol, match
from src.models import build_model
from src.protocols import load_protocol, prepare_protocols
from src.training import train


@torch.inference_mode()
def _training_metrics(model, images, labels):
    model.eval()
    device = next(model.parameters()).device
    logits = model(images.to(device))["logits"].cpu()
    return {"cross_entropy": float(F.cross_entropy(logits, labels)),
            "accuracy": float((logits.argmax(dim=1) == labels).float().mean())}


def run_pilot(config, output):
    output = Path(output)
    report_dir = PROJECT_ROOT / config["pilot"]["output_dir"] / output.name
    if (output.exists() and any(output.iterdir())) or report_dir.exists():
        raise FileExistsError("Choose fresh pilot output/report directories")
    settings = config["pilot"]
    pause = settings["pause_after_epochs"]
    if not 0 < pause < config["training"]["max_epochs"]:
        raise ValueError("Pilot pause must be between the first and last epochs")
    if config["preprocessing"]["augmentation"]["enabled"]:
        raise ValueError("The overfit check requires augmentation disabled")
    torch.set_num_threads(config["runtime"]["num_threads"])
    config, train_rows, audit, subsets = select_training_rows(config)
    source_rows = [r for r in train_rows if r["database"] == settings["database"]]
    p, k = config["training"]["identities_per_batch"], config["training"]["acquisitions_per_identity"]
    selected = next(iter(PKBatchSampler(source_rows, p, k, config["data"]["sampler_seed"], max_batches=1)))
    rows = [source_rows[i] for i in selected]
    config, loader, _ = build_training_loader(config, rows, audit, subsets, pilot=True)
    dataset, mapping = loader.dataset, loader.dataset.class_mapping
    images = torch.stack([dataset.sample(i)["image"] for i in range(len(dataset))])
    labels = torch.tensor([mapping[r["identity"]] for r in rows])
    torch.manual_seed(config["runtime"]["seed"])
    initial_model = build_model(config["model"], preprocessing=config["preprocessing"], extraction_batch_size=config["runtime"]["extraction_batch_size"]).to(config["runtime"]["device"])
    before = _training_metrics(initial_model, images, labels)
    del initial_model
    paths = prepare_protocols(config, ("val",))
    separate = config["protocol"]["validation_calibration_fraction"] is not None
    closed_path = paths["val-selection-closed" if separate else "val-closed"]
    open_path = paths["val-selection-open" if separate else "val-open"]
    calibration_path = paths["val-calibration-closed"] if separate else closed_path
    closed = load_protocol(closed_path, config)
    calibration_protocol = load_protocol(calibration_path, config)
    validate = make_validator(closed, config["protocol"]["target_fmr"], calibration_protocol)
    train(config, loader, output, validate=validate, stop_after=pause)
    final_model, history = train(config, loader, output, validate=validate, resume=output/"latest.pt")
    after = _training_metrics(final_model, images, labels)
    model, checkpoint = load_model(output/"best.pt", config["runtime"]["device"])
    extractor = checkpoint_hash(output/"best.pt")
    artifact = calibrate(embed_protocol(model, calibration_protocol), extractor, config["protocol"]["target_fmr"])
    report_dir.mkdir(parents=True)
    write_result(report_dir/"calibration.json", artifact)
    results = {}
    for kind, path in (("closed", closed_path), ("open", open_path)):
        bundle = load_protocol(path, config)
        results[kind] = evaluate(embed_protocol(model, bundle), artifact, extractor)
        write_result(report_dir/f"val-{kind}.json", results[kind])
    gallery_path = report_dir/"gallery.pt"
    gallery = enroll_protocol(output/"best.pt", open_path, gallery_path, settings["database"])
    open_protocol = load_protocol(open_path, config)["databases"][settings["database"]]
    probe = next(row for row in open_protocol["probes"]["rows"] if row["identity"] in gallery["identities"])
    decisions = match(output/"best.pt", [Path(config["data"]["root"])/probe["path"]], gallery_path,
                      database=settings["database"], calibration_path=report_dir/"calibration.json")
    passed = after["cross_entropy"] <= settings["max_cross_entropy"] and after["accuracy"] >= settings["min_training_accuracy"]
    report = {"purpose": "training-only tiny-batch overfit and held-out validation smoke",
              "overfit_passed": passed, "before": before, "after": after,
              "training_images": len(dataset), "training_classes": len(mapping),
              "epochs": len(history), "updates": sum(row["updates"] for row in history),
              "selected_epoch": checkpoint["epoch"], "checkpoint": str(output/"best.pt"),
              "validation_scope": {"max_people_per_database": config["protocol"]["max_people_per_database"],
                                   "max_probes_per_identity": config["protocol"]["max_probes_per_identity"]},
              "validation_closed": results["closed"]["macro"], "validation_open": results["open"]["macro"],
              "matching_completed": len(decisions) == 1, "test_evaluation_run": False,
              "report_dir": str(report_dir)}
    write_result(report_dir/"report.json", report)
    return report
