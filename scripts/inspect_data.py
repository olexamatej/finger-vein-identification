"""Audit the saved manifest, nested person subsets, and P x K sampler."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.data import make_training_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--override", action="append", default=[], type=Path)
    args = parser.parse_args()
    config, loader, audit = make_training_loader(load_config(args.config, overlays=args.override))
    print(json.dumps({"counts": audit["filtered_counts"], "selected_training": audit["selected_counts"],
                      "excluded": audit["exclusions"], "classes": audit["training_classes"],
                      "batches_per_epoch": len(loader), "provenance": config["data_provenance"]}, indent=2))


if __name__ == "__main__":
    main()
