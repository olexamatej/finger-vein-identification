"""Freeze a study, run selected phases, and regenerate its comparison reports."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import fingerprint
from src.artifacts import sha256
from src.experiments import (all_runs, benchmark_run, build_plan, evaluate_run, freeze_inputs,
                             read_json, run_dir, select_embedding, store_once, study_protocols, train_run)
from src.relocation import relocate_data
from src.reporting import generate_report


@contextmanager
def _lock(path, *, shared=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    # NFS requires read access for a shared flock and write access for an exclusive flock.
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f"Another process holds {path}. Submit this phase again after it exits.") from exc
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("plan", "train", "evaluate", "select", "benchmark", "report", "plots"))
    parser.add_argument("--manifest", type=Path, help="Study YAML, required for plan")
    parser.add_argument("--output", type=Path, required=True, help="Study directory under runs/")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--run-id", action="append", help="Limit train, evaluate val, or benchmark to named runs")
    parser.add_argument("--image", type=Path, help="One image for benchmark mode")
    parser.add_argument("--device", default="cpu", help="Benchmark device")
    parser.add_argument("--warmup", type=int, default=30, help="Benchmark warmup iterations")
    parser.add_argument("--iterations", type=int, default=200, help="Benchmark measured iterations")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--max-wall-hours", type=float, help="Explicit new/extended per-run training deadline")
    parser.add_argument("--staged-training", action="store_true",
                        help="Keep training data artifacts in the staged run and fail if training pauses")
    parser.add_argument("--full-data-only", action="store_true", help="Benchmark only 100%%-data runs")
    parser.add_argument("--data-root", type=Path, help="Copied/scratch prepared-data root (keeps artifact hashes)")
    parser.add_argument("--data-manifest", type=Path, help="Manifest under the relocated data layout")
    args = parser.parse_args(argv)
    if args.data_manifest is not None and args.data_root is None:
        parser.error("--data-manifest requires --data-root")
    if args.staged_training and (args.mode != "train" or args.data_root is None):
        parser.error("--staged-training requires --mode train and --data-root")
    if args.full_data_only and args.mode != "benchmark":
        parser.error("--full-data-only requires --mode benchmark")
    if args.max_wall_hours is not None and (not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0):
        parser.error("--max-wall-hours must be positive")
    if args.mode == "plan" and args.manifest is None:
        parser.error("plan requires --manifest")
    if args.mode != "plan" and args.manifest is not None:
        parser.error("Use --manifest with plan; other modes read the frozen plan")
    if args.split == "test" and (args.mode != "evaluate" or not args.final_test or args.run_id):
        parser.error("Final test requires --mode evaluate --split test --final-test and the full frozen run list")
    if args.final_test and args.split != "test":
        parser.error("--final-test requires --split test")
    if args.run_id and args.mode not in ("train", "evaluate", "benchmark"):
        parser.error("--run-id is supported by train, evaluate val, and benchmark")
    if args.mode == "benchmark" and (args.image is None or args.warmup < 0 or args.iterations < 1):
        parser.error("benchmark requires --image, nonnegative warmup, and positive iterations")

    root = args.output.resolve()
    with _lock(root / ".lock", shared=bool(args.run_id)):
        deadline = time.time() + args.max_wall_hours * 3600 if args.max_wall_hours is not None else None
        plan_file = root / "study.json"
        if args.mode == "plan":
            store_once(plan_file, build_plan(args.manifest, data_root=args.data_root, data_manifest=args.data_manifest))
        plan = read_json(plan_file)
        runs = all_runs(root, plan)
        if args.mode == "plan":
            pending = 0
            if plan["embedding"] and not (root / "embedding-selection.json").exists():
                seeds = {entry["config"]["runtime"]["seed"] for entry in runs if "core" in entry["groups"]}
                pending = len(plan["embedding"]["dimensions"]) * len(seeds)
            result = {"runs": len(runs), "pending_embedding_runs": pending,
                      "run_ids": [entry["id"] for entry in runs]}
        elif args.mode in ("report", "plots"):
            result = generate_report(root, runs, root / "report", plan.get("analysis"))
        elif args.mode == "select":
            config = relocate_data(runs[0]["config"], args.data_root, args.data_manifest)
            freeze_inputs(root, config, plan, verify_data=args.data_root is not None)
            result = {"runs": len(select_embedding(root, plan))}
        else:
            if args.run_id:
                requested = set(args.run_id)
                runs = [entry for entry in runs if entry["id"] in requested]
                if len(runs) != len(requested):
                    parser.error("Unknown --run-id; use plan to list available IDs")
            if args.data_root is not None:
                runs = [{**entry, "config": relocate_data(entry["config"], args.data_root, args.data_manifest)}
                        for entry in runs]
            config = runs[0]["config"]
            freeze_inputs(root, config, plan, verify_data=args.mode != "benchmark")
            if args.mode == "benchmark":
                if args.full_data_only:
                    runs = [entry for entry in runs if entry["config"]["data"]["subset_fraction"] == 1.0]
                for entry in runs:
                    with _lock(run_dir(root, entry) / ".lock"):
                        benchmark_run(root, entry, args.image, args.device, args.warmup, args.iterations, args.precision)
            else:
                validation = study_protocols(root, config, "val")
                if args.mode == "train":
                    for entry in runs:
                        print(f"Train/resume {entry['id']}", flush=True)
                        directory = run_dir(root, entry)
                        if args.staged_training:
                            entry["config"]["data"]["artifact_dir"] = str(directory / "data")
                        with _lock(directory / ".lock"):
                            if not train_run(root, entry, validation, wall_deadline=deadline):
                                print(f"Paused at wall-time budget: {entry['id']}", flush=True)
                                if args.staged_training:
                                    raise SystemExit(75)
                                break
                else:
                    paths = validation
                    final_manifest = None
                    if args.split == "test":
                        if plan["embedding"] and not (root / "embedding-selection.json").exists():
                            parser.error("Complete embedding selection before final test")
                        for entry in runs:
                            directory = run_dir(root, entry)
                            if not all((directory / f"val-{kind}.json").is_file() for kind in ("closed", "open")):
                                parser.error(f"Complete validation first for {entry['id']}")
                            evaluate_run(root, entry, validation, validation, "val", plan.get("analysis"))
                        paths = study_protocols(root, config, "test")
                        final_manifest = {
                            "version": 2,
                            "plan_id": fingerprint(plan),
                            "runs": {entry["id"]: read_json(run_dir(root, entry) / "trained.json")["checkpoint_sha256"]
                                     for entry in runs},
                            "calibrations": {entry["id"]: sha256(run_dir(root, entry) / "calibration.json")
                                             for entry in runs},
                            "validation_protocols": read_json(root / "val-protocols.json"),
                            "test_protocols": read_json(root / "test-protocols.json"),
                        }
                        store_once(root / "final-test.json", final_manifest)
                    for entry in runs:
                        print(f"Evaluate {args.split} {entry['id']}", flush=True)
                        with _lock(run_dir(root, entry) / ".lock"):
                            evaluate_run(root, entry, validation, paths, args.split, plan.get("analysis"),
                                         final_manifest=final_manifest)
            result = {"runs": len(runs), "mode": args.mode, "split": args.split}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
