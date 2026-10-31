"""CLI for the initial backbone loading and embedding forward pipeline."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.model_pipeline import inspect_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--override", action="append", default=[], type=Path, help="YAML overrides; repeat to combine presets")
    parser.add_argument("--initialization", choices=("scratch", "imagenet"))
    parser.add_argument("--input-size", type=int, choices=(224, 288))
    parser.add_argument("--embedding-dim", type=int)
    parser.add_argument("--num-classes", type=int, help="Optional training head size; no identities are inferred")
    parser.add_argument("--device")
    parser.add_argument("--image", type=Path, help="One local image; otherwise uses synthetic input")
    args = parser.parse_args()
    overrides = {"model": {}, "runtime": {}}
    for name in ("initialization", "input_size", "embedding_dim", "num_classes"):
        value = getattr(args, name)
        if value is not None:
            overrides["model"][name] = value
    if args.device is not None:
        overrides["runtime"]["device"] = args.device
    report, output = inspect_model(load_config(args.config, overrides, overlays=args.override), args.image)
    print(json.dumps({"report": report, "artifacts": str(output)}, indent=2))


if __name__ == "__main__":
    main()
