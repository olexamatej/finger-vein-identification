"""Measure batch-one embedding and image preparation latency from a checkpoint."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.benchmark import benchmark_extraction
from src.checkpoints import load_model
from src.evaluation import write_result
from src.inference import checkpoint_hash


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, cuda:N, or mps")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--num-threads", type=int, help="Override CPU threads saved in the checkpoint")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iterations < 1:
        parser.error("--warmup must be nonnegative and --iterations must be positive")
    if args.num_threads is not None and args.num_threads < 1:
        parser.error("--num-threads must be positive")
    if args.output.exists():
        parser.error("--output must be a new file")

    model, checkpoint = load_model(args.checkpoint, args.device)
    if args.num_threads is not None:
        torch.set_num_threads(args.num_threads)
    report = benchmark_extraction(model, args.image, warmup=args.warmup, iterations=args.iterations,
                                  precision=args.precision)
    report["model"] = checkpoint["config"]["model"]["name"]
    report["checkpoint_sha256"] = checkpoint_hash(args.checkpoint)
    write_result(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
