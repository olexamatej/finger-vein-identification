"""Train from the existing manifest, supplied tensor batches, or a synthetic dry run."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.training import train
from src.evaluation import make_validator
from src.data import make_training_loader
from src.protocols import load_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--override", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batches", type=Path, help="A torch-saved list of (preprocessed images, labels) batches")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--validation", type=Path, help="Prepared validation image protocol bundle")
    parser.add_argument("--calibration-protocol", type=Path, help="Optional separate validation calibration pool")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run and (args.batches or args.resume):
        parser.error("--dry-run cannot be combined with --batches or --resume")
    if args.calibration_protocol and not args.validation:
        parser.error("--calibration-protocol requires --validation")
    config = load_config(args.config, overlays=args.override)
    if args.dry_run:
        config["model"].update(initialization="scratch", num_classes=2)
        config["training"].update(max_epochs=1, warmup_epochs=0, head_warmup_epochs=0)
        generator = torch.Generator().manual_seed(config["runtime"]["seed"])
        size = config["model"]["input_size"]
        batches = [(torch.randn(4, 3, size, size, generator=generator), torch.tensor([0, 0, 1, 1]))]
    elif args.batches:
        batches = torch.load(args.batches, map_location="cpu", weights_only=True)
    else:
        config, batches, _ = make_training_loader(config)
    validate = None
    if args.validation:
        bundle = load_protocol(args.validation, config) if args.validation.suffix == ".json" else torch.load(args.validation, map_location="cpu", weights_only=True)
        calibration = load_protocol(args.calibration_protocol, config) if args.calibration_protocol else None
        validate = make_validator(bundle, config["protocol"]["target_fmr"], calibration)
    _, history = train(config, batches, args.output, resume=args.resume, validate=validate)
    print(json.dumps({"synthetic": args.dry_run, "checkpoint": str(args.output / "latest.pt"),
                      "history": history}, indent=2))


if __name__ == "__main__":
    main()
