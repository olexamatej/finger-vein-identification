"""Calibrate or evaluate externally prepared image/embedding protocol bundles."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checkpoints import load_model
from src.config import extraction_override
from src.evaluation import calibrate, embed_protocol, evaluate, load_calibration, write_result
from src.inference import checkpoint_hash
from src.protocols import load_protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--override", action="append", default=[], type=Path, help="Runtime extraction YAML only")
    parser.add_argument("--mode", required=True, choices=("calibrate", "evaluate"))
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--target-fmr", type=float)
    parser.add_argument("--final-test", action="store_true", help="Explicitly permit final test evaluation")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.mode == "calibrate" and (args.split != "val" or args.calibration is not None):
        parser.error("Calibrate uses --split val and creates a new artifact")
    if args.mode == "evaluate" and args.calibration is None:
        parser.error("Evaluation requires --calibration")
    if args.mode == "evaluate" and args.target_fmr is not None:
        parser.error("Evaluation uses the saved threshold; --target-fmr is calibration-only")
    if args.split == "test" and not args.final_test:
        parser.error("Test evaluation requires an explicit --final-test phase")
    size = extraction_override(args.override)
    model, checkpoint = load_model(args.checkpoint, args.device, extraction_batch_size=size)
    if args.input.suffix == ".json":
        bundle = load_protocol(args.input, checkpoint["config"])
    else:
        bundle = torch.load(args.input, map_location="cpu", weights_only=True)
    if bundle["split"] != args.split:
        parser.error("--split does not match the protocol bundle")
    fingerprint = checkpoint_hash(args.checkpoint)
    if any("images" in protocol[partition] or "rows" in protocol[partition] for protocol in bundle["databases"].values()
           for partition in ("gallery", "probes")):
        bundle = embed_protocol(model, bundle)
    elif bundle.get("checkpoint_sha256") != fingerprint:
        parser.error("Cached embeddings need the matching checkpoint_sha256")
    if args.mode == "calibrate":
        result = calibrate(bundle, fingerprint, args.target_fmr if args.target_fmr is not None else checkpoint["config"]["protocol"]["target_fmr"])
    else:
        artifact = load_calibration(args.calibration, fingerprint, preprocessing_id=bundle["preprocessing_id"])
        result = evaluate(bundle, artifact, fingerprint)
    result["extraction_batch_size"] = model.extraction_batch_size
    write_result(args.output, result)
    print(f"Saved {args.mode} result to {args.output}")


if __name__ == "__main__":
    main()
