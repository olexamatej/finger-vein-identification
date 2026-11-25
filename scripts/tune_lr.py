#!/usr/bin/env python3
"""Validation-only LR and scheduler tuner (supports Optuna or built-in grid search).

Strictly uses frozen validation protocols (val-selection-closed + val-calibration-closed);
test protocols are rejected by design.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import make_training_loader
from src.evaluation import make_validator
from src.protocols import load_protocol
from src.training import train


def _build_overrides(args, *, lr, scheduler, triplet_warmup, batch_mixing, freeze_bn):
    training = {
        "max_epochs": args.epochs,
        "lr_scheduler": scheduler,
        "min_lr_ratio": args.min_lr_ratio,
        "no_weight_decay_1d": True,
        "batch_mixing": batch_mixing,
        "triplet_warmup_epochs": min(triplet_warmup, args.epochs),
        "freeze_backbone_bn": freeze_bn,
        "warmup_epochs": min(args.warmup_epochs, args.epochs),
    }
    if args.initialization == "imagenet":
        training["backbone_lr"] = lr
        training["head_lr"] = max(lr * 3.0, 3e-4)
    else:
        training["scratch_lr"] = lr
    override = {
        "model": {"initialization": args.initialization},
        "data": {"subset_fraction": args.subset_fraction},
        "runtime": {"seed": args.seed, "device": args.device, "num_threads": args.num_threads},
        "training": training,
    }
    if args.data_root:
        override["data"]["root"] = args.data_root
        override["data"]["manifest"] = str(Path(args.data_root) / "manifest.csv")
    return override


def _run_trial(args, trial_name, params, output_root):
    override = _build_overrides(args, **params)
    cfg = load_config(args.config, override, overlays=args.override)
    cfg, loader, _ = make_training_loader(cfg)
    val_bundle = load_protocol(args.validation, cfg)
    cal_bundle = load_protocol(args.calibration_protocol, cfg) if args.calibration_protocol else None
    if val_bundle["split"] != "val" or (cal_bundle is not None and cal_bundle["split"] != "val"):
        raise ValueError("Tuning strictly accepts validation protocols only; test split is forbidden")
    validator = make_validator(val_bundle, cfg["protocol"]["target_fmr"], cal_bundle)
    trial_dir = output_root / trial_name
    _, history = train(cfg, loader, trial_dir, validate=validator)
    best_row = min(history, key=lambda r: (r["validation"]["fnmr"], -r["validation"]["rank1"]))
    return {
        "trial": trial_name,
        "params": params,
        "best_epoch": best_row["epoch"],
        "best_fnmr": best_row["validation"]["fnmr"],
        "best_rank1": best_row["validation"]["rank1"],
        "best_fmr": best_row["validation"]["fmr"],
        "terminal_loss": history[-1]["loss"],
        "terminal_ce": history[-1]["cross_entropy"],
        "terminal_triplet": history[-1]["triplet"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Model YAML (e.g. configs/experiments/shvit_s1.yaml)")
    parser.add_argument("--override", action="append", default=[], help="Optional extra YAML overlays (e.g. configs/preprocessing/lee_mask.yaml)")
    parser.add_argument("--validation", required=True, help="Frozen val-selection-closed.json path")
    parser.add_argument("--calibration-protocol", help="Optional disjoint val-calibration-closed.json path")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for tuning trials & summary")
    parser.add_argument("--initialization", choices=("imagenet", "scratch"), default="imagenet")
    parser.add_argument("--engine", choices=("auto", "optuna", "grid"), default="auto")
    parser.add_argument("--trials", type=int, default=8, help="Optuna trial budget (ignored in grid mode)")
    parser.add_argument("--epochs", type=int, default=80, help="Epochs per tuning trial")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--subset-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--data-root", help="Optional relocated prepared data directory")
    parser.add_argument("--lrs", type=float, nargs="+", help="Explicit LR grid (defaults depend on initialization)")
    parser.add_argument("--schedulers", nargs="+", default=["cosine", "plateau"], choices=("cosine", "plateau"))
    parser.add_argument("--triplet-warmups", type=int, nargs="+", default=[0, 15])
    parser.add_argument("--batch-mixing", default="mixed_databases", choices=("single_database", "mixed_databases"))
    parser.add_argument("--freeze-bn", action="store_true", help="Keep backbone BatchNorm in eval mode")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    default_lrs = [3e-5, 1e-4, 3e-4] if args.initialization == "imagenet" else [3e-4, 6e-4, 1e-3]
    lrs = args.lrs or default_lrs

    use_optuna = False
    if args.engine in ("auto", "optuna"):
        try:
            import optuna  # type: ignore
            use_optuna = True
        except ImportError:
            if args.engine == "optuna":
                raise SystemExit("Optuna is not installed. Run `uv pip install optuna` or pass --engine grid.")

    results = []
    if use_optuna:
        import optuna  # type: ignore
        sampler = optuna.samplers.TPESampler(seed=args.seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)

        def objective(trial):
            lr_low, lr_high = (2e-5, 5e-4) if args.initialization == "imagenet" else (2e-4, 1.5e-3)
            params = {
                "lr": trial.suggest_float("lr", lr_low, lr_high, log=True),
                "scheduler": trial.suggest_categorical("scheduler", args.schedulers),
                "triplet_warmup": trial.suggest_categorical("triplet_warmup", args.triplet_warmups),
                "batch_mixing": args.batch_mixing,
                "freeze_bn": args.freeze_bn,
            }
            record = _run_trial(args, f"trial-{trial.number:03d}", params, args.output)
            results.append(record)
            return record["best_fnmr"]

        study.optimize(objective, n_trials=args.trials)
    else:
        grid = list(itertools.product(lrs, args.schedulers, args.triplet_warmups))
        for idx, (lr, sched, tw) in enumerate(grid):
            params = {
                "lr": lr, "scheduler": sched, "triplet_warmup": tw,
                "batch_mixing": args.batch_mixing, "freeze_bn": args.freeze_bn,
            }
            record = _run_trial(args, f"grid-{idx:03d}", params, args.output)
            results.append(record)
            print(json.dumps(record), flush=True)

    ranked = sorted(results, key=lambda r: (r["best_fnmr"], -r["best_rank1"]))
    summary = {"engine": "optuna" if use_optuna else "grid", "best": ranked[0] if ranked else None, "trials": ranked}
    summary_path = args.output / "tuning-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {summary_path}")
    if ranked:
        print("Best validation trial:", json.dumps(ranked[0], indent=2))


if __name__ == "__main__":
    main()
