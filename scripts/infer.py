"""Encode, enroll, or match images with checkpoint preprocessing (or prepared tensors)."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checkpoints import load_model
from src.config import extraction_override
from src.explain import export_explanations
from src.artifacts import write_torch_once
from src.inference import checkpoint_hash, encode_images, enroll, enroll_protocol, match, predict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--override", action="append", default=[], type=Path, help="Runtime extraction YAML only")
    parser.add_argument("mode", choices=("encode", "enroll", "match", "predict"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Already-preprocessed tensor bundle")
    source.add_argument("--image", action="append", type=Path, help="Raw image path; repeat for multiple images")
    source.add_argument("--protocol", type=Path, help="Frozen enrollment protocol")
    parser.add_argument("--identity", action="append", help="Stable finger ID for each --image during enrollment")
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--output", type=Path, help="Embedding file for encode, or new result directory for predict")
    parser.add_argument("--explanation-dir", type=Path, help="New directory for probe overlays and maps")
    parser.add_argument("--explanation-method", choices=("attention", "score"), default="attention")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--database")
    parser.add_argument("--preprocessing-id")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root", type=Path, help="Relocated prepared-data root for protocol enrollment")
    parser.add_argument("--data-manifest", type=Path)
    args = parser.parse_args(argv)
    if args.data_manifest is not None and args.data_root is None:
        parser.error("--data-manifest requires --data-root")
    if args.explanation_dir and (not args.image or args.mode == "enroll"):
        parser.error("--explanation-dir requires raw --image input in encode, match or predict mode")
    if args.explanation_method == "score" and (not args.explanation_dir or args.mode not in ("match", "predict")):
        parser.error("Score attribution requires match/predict and --explanation-dir")
    if args.mode == "predict" and (not args.image or not args.gallery or not args.output):
        parser.error("predict requires --image, --gallery, and a new --output directory")
    if args.mode == "predict" and (args.protocol or args.identity):
        parser.error("predict accepts only raw images, not enrollment options")
    size = extraction_override(args.override)
    if args.mode == "encode":
        if not args.image or not args.output:
            parser.error("encode requires --image and --output")
        model, _ = load_model(args.checkpoint, args.device, extraction_batch_size=size)
        encoded = encode_images(model, args.image)
        encoded["checkpoint_sha256"] = checkpoint_hash(args.checkpoint)
        if args.explanation_dir:
            encoded["explanations"] = export_explanations(model, args.image, args.explanation_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_torch_once(args.output, encoded)
        result = {"output": str(args.output), "embedding_shape": list(encoded["embeddings"].shape),
                  "mask_shape": list(encoded["content_masks"].shape), "preprocessing_id": encoded["preprocessing_id"]}
        if args.explanation_dir:
            result["explanations"] = encoded["explanations"]
        print(json.dumps(result))
        return
    if not args.gallery:
        parser.error("enroll/match requires --gallery")
    if args.protocol:
        if args.mode != "enroll" or not args.database:
            parser.error("--protocol requires enroll and --database")
        gallery = enroll_protocol(args.checkpoint, args.protocol, args.gallery, args.database, device=args.device,
                                  extraction_batch_size=size, data_root=args.data_root, data_manifest=args.data_manifest)
        print(json.dumps({"gallery": str(args.gallery), "database": gallery["database"],
                          "acquisitions": len(gallery["identities"])}))
        return
    inputs = torch.load(args.input, map_location="cpu", weights_only=True) if args.input else args.image
    if args.mode == "enroll":
        if not args.database:
            parser.error("Enrollment requires --database")
        if args.image:
            if not args.identity or len(args.identity) != len(args.image):
                parser.error("Enrollment requires one --identity for each --image")
            inputs = [(args.image, args.identity)]
        gallery = enroll(args.checkpoint, inputs, args.gallery, device=args.device, preprocessing_id=args.preprocessing_id, database=args.database, extraction_batch_size=size)
        print(json.dumps({"gallery": str(args.gallery), "acquisitions": len(gallery["identities"]),
                          "preprocessing_id": gallery["preprocessing_id"]}))
    elif args.mode == "match":
        print(json.dumps(match(args.checkpoint, inputs, args.gallery,
                               threshold=args.threshold, device=args.device, calibration_path=args.calibration,
                               database=args.database, preprocessing_id=args.preprocessing_id, extraction_batch_size=size,
                               explanation_dir=args.explanation_dir,
                               score_explanation=args.explanation_method == "score"), indent=2))
    else:
        print(json.dumps(predict(args.checkpoint, args.image, args.gallery, args.output,
                                 threshold=args.threshold, device=args.device, calibration_path=args.calibration,
                                 database=args.database, preprocessing_id=args.preprocessing_id, extraction_batch_size=size,
                                 explanation_dir=args.explanation_dir,
                                 score_explanation=args.explanation_method == "score"), indent=2))


if __name__ == "__main__":
    main()
