"""Train from the existing manifest, or an explicit synthetic dry run."""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.training import train
from src.evaluation import make_validator
from src.data import make_training_loader
from src.protocols import load_protocol
from src.relocation import relocate_data
from time import time


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--override", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--validation", type=Path, help="Frozen validation JSON protocol")
    parser.add_argument("--calibration-protocol", type=Path, help="Optional frozen validation calibration JSON protocol")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-wall-hours", type=float, help="New/extended wall deadline for this process")
    parser.add_argument("--stop-after", type=int, help="Pause after this many epochs in this invocation")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--data-manifest", type=Path)
    args = parser.parse_args(argv)
    if args.data_manifest is not None and args.data_root is None:
        parser.error("--data-manifest requires --data-root")
    if args.max_wall_hours is not None and (not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0):
        parser.error("--max-wall-hours must be positive")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive")
    deadline = time() + args.max_wall_hours * 3600 if args.max_wall_hours is not None else None
    if args.dry_run and args.resume:
        parser.error("--dry-run cannot be combined with --resume")
    if args.calibration_protocol and not args.validation:
        parser.error("--calibration-protocol requires --validation")
    for option, path in (("--validation", args.validation), ("--calibration-protocol", args.calibration_protocol)):
        if path is not None and path.suffix.lower() != ".json":
            parser.error(f"{option} requires a frozen JSON protocol (.json); tensor bundles are not supported")
    config = relocate_data(load_config(args.config, overlays=args.override), args.data_root, args.data_manifest)
    if args.dry_run:
        config["model"].update(initialization="scratch", num_classes=2)
        config["training"].update(max_epochs=1, warmup_epochs=0, head_warmup_epochs=0, triplet_warmup_epochs=0)
        generator = torch.Generator().manual_seed(config["runtime"]["seed"])
        size = config["model"]["input_size"]
        batches = [(torch.randn(4, 3, size, size, generator=generator), torch.tensor([0, 0, 1, 1]))]
        if (config["training"]["mixed_precision"] and config["training"]["amp_dtype"] == "float16"
                and torch.device(config["runtime"]["device"]).type == "cuda"):
            # Give GradScaler several chances to reduce its initial scale.
            batches *= 8
    else:
        config, batches, _ = make_training_loader(config)
    validate = None
    if args.validation:
        try:
            bundle = load_protocol(args.validation, config)
            calibration = load_protocol(args.calibration_protocol, config) if args.calibration_protocol else None
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            parser.error(f"Validation/calibration protocol must contain valid JSON: {error}")
        validate = make_validator(bundle, config["protocol"]["target_fmr"], calibration)
    _, history = train(config, batches, args.output, resume=args.resume, validate=validate, synthetic=args.dry_run,
                       stop_after=args.stop_after,
                       wall_deadline=deadline)
    print(json.dumps({"synthetic": args.dry_run, "checkpoint": str(args.output / "latest.pt"),
                      "history": history}, indent=2))


if __name__ == "__main__":
    main()
