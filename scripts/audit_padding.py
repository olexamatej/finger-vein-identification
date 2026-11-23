"""Measure letterbox padding and probe its influence on validation checkpoints."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checkpoints import load_model
from src.config import PROJECT_ROOT, load_config
from src.data import read_manifest
from src.evaluation import load_calibration, write_result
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
    probe.add_argument("--calibration", type=Path, required=True)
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
        bundles = {}
        for kind, path in (("closed", args.closed_protocol), ("open", args.open_protocol)):
            bundle = load_protocol(path, config)
            if (bundle["split"], bundle["protocol_kind"]) != ("val", kind):
                parser.error(f"--{kind}-protocol requires a {kind}-set validation protocol")
            bundles[kind] = bundle
        if bundles["closed"]["pool"] != bundles["open"]["pool"]:
            parser.error("Both validation protocols must use the same pool")
        calibration = load_calibration(args.calibration, model.checkpoint_sha256,
                                       preprocessing_id=bundles["closed"]["preprocessing_id"])
        args.output.mkdir(parents=True, exist_ok=False)
        report = {"split": "val", "model": config["model"], "protocol_pool": bundles["closed"]["pool"],
                  "protocols": {kind: probe_padding(model, bundle, calibration, model.checkpoint_sha256, args.output)
                                for kind, bundle in bundles.items()}}
    write_result(args.output / "report.json", report)
    print(f"Saved padding diagnostics to {args.output}")


if __name__ == "__main__":
    main()
