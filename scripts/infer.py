"""Enroll or match already-preprocessed tensor batches using a saved checkpoint."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference import enroll, match


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("enroll", "match"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--gallery", required=True, type=Path)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--database")
    parser.add_argument("--preprocessing-id")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    inputs = torch.load(args.input, map_location="cpu", weights_only=True)
    if args.mode == "enroll":
        gallery = enroll(args.checkpoint, inputs, args.gallery, device=args.device, preprocessing_id=args.preprocessing_id)
        print(json.dumps({"gallery": str(args.gallery), "acquisitions": len(gallery["identities"])}))
    else:
        print(json.dumps(match(args.checkpoint, inputs, args.gallery,
                               threshold=args.threshold, device=args.device, calibration_path=args.calibration,
                               database=args.database, preprocessing_id=args.preprocessing_id), indent=2))


if __name__ == "__main__":
    main()
