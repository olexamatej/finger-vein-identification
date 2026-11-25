"""Calibrate or evaluate externally prepared image/embedding protocol bundles."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checkpoints import load_model
from src.artifacts import value_hash
from src.config import extraction_override
from src.evaluation import (calibrate, embed_protocol, evaluate_occlusion, evaluate_with_scores,
                            load_calibration, write_raw_scores, write_result)
from src.explanation_evaluation import evaluate_explanations
from src.inference import checkpoint_hash
from src.occlusion import RectangleOcclusion
from src.protocols import load_protocol
from src.relocation import relocate_data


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
    parser.add_argument("--final-test", action="store_true", help="Use a frozen final-test manifest")
    parser.add_argument("--final-manifest", type=Path, help="Study final-test.json authorizing this exact checkpoint/protocol")
    parser.add_argument("--bootstrap", type=int, help="Person-bootstrap samples (default: 100 val, 200 test; 0 disables)")
    parser.add_argument("--scores-output", type=Path, help="Raw-score path (default: content-addressed scores/ beside OUTPUT)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root", type=Path, help="Relocated prepared-data root for frozen JSON protocols")
    parser.add_argument("--data-manifest", type=Path)
    args = parser.parse_args(argv)
    if args.data_manifest is not None and args.data_root is None:
        parser.error("--data-manifest requires --data-root")
    if args.mode == "calibrate" and (args.split != "val" or args.calibration is not None):
        parser.error("Calibrate uses --split val and creates a new artifact")
    if args.mode == "evaluate" and args.calibration is None:
        parser.error("Evaluation requires --calibration")
    if args.mode == "evaluate" and args.target_fmr is not None:
        parser.error("Evaluation uses the saved threshold; --target-fmr is calibration-only")
    if args.split == "test" and (not args.final_test or args.final_manifest is None):
        parser.error("Test evaluation requires --final-test and --final-manifest")
    if args.final_test and args.split != "test":
        parser.error("--final-test requires --split test")
    if args.final_manifest is not None and (args.split != "test" or not args.final_test):
        parser.error("--final-manifest is valid only with --split test --final-test")
    if args.bootstrap is not None and args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    if args.mode == "calibrate" and (args.scores_output is not None or args.bootstrap is not None):
        parser.error("Raw scores/bootstrap are evaluation outputs, not calibration options")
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
        bundle = load_protocol(args.input, relocate_data(checkpoint["config"], args.data_root, args.data_manifest))
    else:
        bundle = torch.load(args.input, map_location="cpu", weights_only=True)
    if bundle["split"] != args.split:
        parser.error("--split does not match the protocol bundle")
    original_bundle = bundle
    fingerprint = checkpoint_hash(args.checkpoint)
    calibration_sha256 = None
    if args.final_test:
        import json
        manifest = json.loads(args.final_manifest.read_text(encoding="utf-8"))
        calibration_sha256 = checkpoint_hash(args.calibration)
        if manifest.get("version") != 2 or not any(
            checkpoint_id == fingerprint and manifest.get("calibrations", {}).get(run_id) == calibration_sha256
            for run_id, checkpoint_id in manifest.get("runs", {}).items()
        ):
            parser.error("Final-test manifest does not authorize this checkpoint and calibration together")
        protocol_sha256 = checkpoint_hash(args.input)
        if not any(item.get("protocol_id") == bundle["protocol_id"] and item.get("sha256") == protocol_sha256
                   for item in manifest.get("test_protocols", {}).values()):
            parser.error("Input protocol file differs from the frozen final-test bytes")
        final_manifest_id = checkpoint_hash(args.final_manifest)
    if args.mode == "evaluate":
        artifact = load_calibration(args.calibration, fingerprint, preprocessing_id=bundle["preprocessing_id"],
                                    file_sha256=calibration_sha256)
    if any("images" in protocol[partition] or "rows" in protocol[partition] for protocol in bundle["databases"].values()
           for partition in ("gallery", "probes")):
        bundle = embed_protocol(model, bundle)
    elif bundle.get("checkpoint_sha256") != fingerprint:
        parser.error("Cached embeddings need the matching checkpoint_sha256")
    if args.mode == "calibrate":
        result = calibrate(
            bundle, fingerprint,
            args.target_fmr if args.target_fmr is not None else checkpoint["config"]["protocol"]["target_fmr"],
            extra_target_fmrs=checkpoint["config"]["protocol"].get("extra_target_fmrs", ()),
        )
    else:
        result, raw = evaluate_with_scores(bundle, artifact, fingerprint,
                                          bootstrap=args.bootstrap if args.bootstrap is not None else (200 if args.split == "test" else 100),
                                          bootstrap_seed=checkpoint["config"]["runtime"]["seed"])
        if environment := checkpoint.get("environment_binding"):
            result["code_revision"] = environment["code"]["git_revision"]
            result["source_sha256"] = environment["code"]["source_sha256"]
            result["dependency_hash"] = environment["dependency_lock_sha256"]
        if args.scores_output is None:
            score_id = value_hash([fingerprint, bundle["protocol_id"], artifact])[:24]
            score_path = args.output.parent / "scores" / f"{score_id}.pt"
        else:
            score_path = args.scores_output
        raw_provenance = write_raw_scores(score_path, result, raw)
        result["raw_scores"] = {"path": str(score_path), "sha256": raw_provenance["sha256"]}
        if args.final_test:
            result["final_test_manifest_sha256"] = final_manifest_id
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
