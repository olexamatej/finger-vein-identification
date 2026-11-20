"""Calibrate or evaluate externally prepared image/embedding protocol bundles."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checkpoints import load_model
from src.config import extraction_override
from src.evaluation import calibrate, embed_protocol, evaluate, evaluate_occlusion, load_calibration, write_result
from src.explanation_evaluation import evaluate_explanations
from src.inference import checkpoint_hash
from src.occlusion import RectangleOcclusion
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
    parser.add_argument("--occlusion-percent", type=float, help="Total percent of probe content to cover")
    parser.add_argument("--occlusion-rectangles", type=int, help="Number of nonoverlapping rectangles per probe")
    parser.add_argument("--verify-explanations", choices=("attention", "score"),
                        help="Compare removal of top, bottom, and random regions")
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
    if args.verify_explanations and (args.mode != "evaluate" or args.input.suffix != ".json"):
        parser.error("Explanation verification needs --mode evaluate with a frozen JSON protocol")
    occlusion = None
    if args.occlusion_percent is not None or args.occlusion_rectangles is not None:
        if args.occlusion_percent is None or args.occlusion_rectangles is None:
            parser.error("Supply both --occlusion-percent and --occlusion-rectangles")
        if args.mode != "evaluate" or args.input.suffix != ".json":
            parser.error("Occlusion needs --mode evaluate with a frozen JSON protocol")
        try:
            occlusion = RectangleOcclusion(args.occlusion_percent, args.occlusion_rectangles)
        except ValueError as error:
            parser.error(str(error))
    size = extraction_override(args.override)
    model, checkpoint = load_model(args.checkpoint, args.device, extraction_batch_size=size)
    if args.input.suffix == ".json":
        bundle = load_protocol(args.input, checkpoint["config"])
    else:
        bundle = torch.load(args.input, map_location="cpu", weights_only=True)
    if bundle["split"] != args.split:
        parser.error("--split does not match the protocol bundle")
    original_bundle = bundle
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
        if occlusion is not None:
            result["occlusion"] = evaluate_occlusion(model, original_bundle, bundle, artifact, fingerprint, occlusion)
        if args.verify_explanations:
            result["explanations"] = evaluate_explanations(
                model, original_bundle, bundle, artifact, fingerprint, score=args.verify_explanations == "score")
    result["extraction_batch_size"] = model.extraction_batch_size
    write_result(args.output, result)
    print(f"Saved {args.mode} result to {args.output}")


if __name__ == "__main__":
    main()
