"""Save fixed closed/open assignments; never run test evaluation."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.protocols import prepare_protocols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--override", action="append", default=[], type=Path)
    parser.add_argument("--split", choices=("val", "test", "both"), default="both")
    args = parser.parse_args()
    paths = prepare_protocols(load_config(args.config, overlays=args.override),
                              ("val", "test") if args.split == "both" else (args.split,))
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
