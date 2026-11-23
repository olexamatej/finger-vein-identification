"""Measure letterbox padding and probe its influence on validation checkpoints."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checkpoints import load_model
from src.config import PROJECT_ROOT, load_config
from src.data import read_manifest
from src.evaluation import calibrate, embed_protocol, load_calibration, write_result
from src.padding_audit import measure_padding, probe_padding
from src.protocols import load_protocol
from src.relocation import relocate_data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("measure", help="Measure real masks at 224 and 288 without a checkpoint")
    measure.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/experiments/deit_tiny.yaml")
    measure.add_argument("--override", type=Path, action="append", default=[])
    measure.add_argument("--split", choices=("train", "val"), default="val")
    measure.add_argument("--samples-per-database", type=int,
                         help="Sample across the aspect-ratio range (default: all eligible images)")
    probe = commands.add_parser("probe", help="Change only validation-probe padding for a saved checkpoint")
    probe.add_argument("--checkpoint", type=Path, required=True)
    probe.add_argument("--closed-protocol", type=Path, required=True)
    probe.add_argument("--open-protocol", type=Path, required=True)
    calibration_options = probe.add_mutually_exclusive_group(required=True)
    calibration_options.add_argument("--calibration", type=Path, help="Saved validation calibration")
    calibration_options.add_argument("--calibration-protocol", type=Path,
                                     help="Calibrate the checkpoint on this frozen closed-set validation protocol")
    probe.add_argument("--device", default="cpu")
    probe.add_argument("--batch-size", type=int, help="Override checkpoint extraction batch size")
    for command in (measure, probe):
        command.add_argument("--output", type=Path, required=True, help="New directory for report.json and PNGs")
        command.add_argument("--data-root", type=Path)
        command.add_argument("--data-manifest", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.data_manifest is not None and args.data_root is None:
        parser.error("--data-manifest requires --data-root")
    if args.command == "measure":
        if args.samples_per_database is not None and args.samples_per_database < 1:
            parser.error("--samples-per-database must be positive")
        config = relocate_data(load_config(args.config, overlays=args.override), args.data_root, args.data_manifest)
        data = config["data"]
        torch.set_num_threads(config["runtime"]["num_threads"])
        rows, audit = read_manifest(data)
        rows = [row for row in rows if row["split"] == args.split]
        if not rows:
            parser.error(f"No eligible rows in split {args.split}")
        args.output.mkdir(parents=True, exist_ok=False)
        report = {"split": args.split, "manifest_sha256": audit["manifest_sha256"],
                  "filter_id": audit["filter_id"], "samples_per_database_limit": args.samples_per_database,
                  "resolutions": {str(size): measure_padding(
                      rows, data["root"], {**config["preprocessing"], "input_size": size}, args.output,
                      sample_limit=args.samples_per_database) for size in (224, 288)}}
    else:
        model, checkpoint = load_model(args.checkpoint, args.device, extraction_batch_size=args.batch_size)
        config = relocate_data(checkpoint["config"], args.data_root, args.data_manifest)
        manifest = read_manifest(config["data"])
        validation = config.get("validation") or {}
        bundles = {}
        for kind, path in (("closed", args.closed_protocol), ("open", args.open_protocol)):
            bundle = load_protocol(path, config, manifest=manifest)
            if (bundle["split"], bundle["protocol_kind"]) != ("val", kind):
                parser.error(f"--{kind}-protocol requires a {kind}-set validation protocol")
            bundles[kind] = bundle
        closed, opened = bundles["closed"], bundles["open"]
        if closed["pool"] not in ("selection", "shared"):
            parser.error("Probe protocols must use the validation selection or shared pool")
        if (closed["pool"], closed["origin"]) != (opened["pool"], opened["origin"]):
            parser.error("Both validation protocols must use the same frozen pool and protocol policy")
        if validation.get("protocol_id", closed["protocol_id"]) != closed["protocol_id"]:
            parser.error("Closed-set protocol differs from the checkpoint's validation selection")
        expected_calibration_id = validation.get("calibration_protocol_id")
        if closed["pool"] == "shared":
            expected_calibration_id = closed["protocol_id"]
        if args.calibration is not None:
            calibration = load_calibration(args.calibration, model.checkpoint_sha256,
                                           preprocessing_id=closed["preprocessing_id"])
            if expected_calibration_id and calibration["protocol_id"] != expected_calibration_id:
                parser.error("Saved calibration uses a different validation calibration protocol")
            if "target_fmr" in validation and any(
                row.get("target_fmr") != validation["target_fmr"] for row in calibration["databases"].values()
            ):
                parser.error("Saved calibration uses a different target FMR from the checkpoint")
        else:
            calibration_bundle = load_protocol(args.calibration_protocol, config, manifest=manifest)
            expected_pool = "calibration" if closed["pool"] == "selection" else "shared"
            if (calibration_bundle["split"], calibration_bundle["protocol_kind"], calibration_bundle["pool"],
                calibration_bundle["origin"]) != ("val", "closed", expected_pool, closed["origin"]):
                parser.error("--calibration-protocol requires the matching closed-set validation calibration pool")
            if expected_calibration_id and calibration_bundle["protocol_id"] != expected_calibration_id:
                parser.error("Calibration protocol differs from the checkpoint's validation calibration")
            calibration = calibrate(embed_protocol(model, calibration_bundle), model.checkpoint_sha256,
                                    config["protocol"]["target_fmr"])
        args.output.mkdir(parents=True, exist_ok=False)
        if args.calibration_protocol is not None:
            write_result(args.output / "calibration.json", calibration)
        report = {"split": "val", "model": config["model"], "protocol_pool": closed["pool"],
                  "protocol_origin": closed["origin"],
                  "protocol_ids": {kind: bundle["protocol_id"] for kind, bundle in bundles.items()},
                  "protocols": {kind: probe_padding(model, bundle, calibration, model.checkpoint_sha256, args.output)
                                for kind, bundle in bundles.items()}}
    write_result(args.output / "report.json", report)
    print(f"Saved padding diagnostics to {args.output}")


if __name__ == "__main__":
    main()
