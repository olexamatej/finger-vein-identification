"""Create tables and figures without loading model checkpoints or image data."""
from collections import defaultdict
import csv
import json
from statistics import mean, stdev

from src.evaluation import RATES
from src.experiments import read_json, run_dir

SETTINGS = ("model", "initialization", "data_fraction", "input_size", "embedding_dim")
CONDITIONS = (*SETTINGS, "split", "protocol", "database")
LATENCY = ("median_ms", "p95_ms", "preprocessing_median_ms")


def _write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _settings(entry):
    cfg = entry["config"]
    return dict(zip(SETTINGS, (entry["model"], cfg["model"]["initialization"],
                    cfg["data"]["subset_fraction"], cfg["model"]["input_size"], cfg["model"]["embedding_dim"])))


def _summary(rows, metrics):
    result = {}
    for metric in metrics:
        values = [row[metric] for row in rows if row.get(metric) is not None]
        result[f"{metric}_mean"] = mean(values) if values else None
        result[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        result[f"{metric}_n"] = len(values)
    return result


def _metric_fields(metrics):
    return [f"{metric}_{suffix}" for metric in metrics for suffix in ("mean", "std", "n")]


def generate_report(root, entries, output):
    output.mkdir(parents=True, exist_ok=True)
    runs, records, latencies = [], [], []
    for entry in entries:
        directory = run_dir(root, entry)
        settings = _settings(entry)
        marker = directory / "trained.json"
        checkpoint = read_json(marker)["checkpoint_sha256"] if marker.exists() else None
        run = {"run_id": entry["id"], **settings, "seed": entry["config"]["runtime"]["seed"],
               "studies": " ".join(entry["groups"]), "train": "complete" if checkpoint else (
                   "partial" if (directory / "latest.pt").exists() else "missing")}
        for split in ("val", "test"):
            for protocol in ("closed", "open"):
                path = directory / f"{split}-{protocol}.json"
                run[f"{split}_{protocol}"] = "missing"
                if not path.exists():
                    continue
                result = read_json(path)
                if not checkpoint or (result["checkpoint_sha256"], result["split"]) != (checkpoint, split):
                    raise ValueError(f"Evaluation provenance differs: {path}")
                run[f"{split}_{protocol}"] = "complete"
                for database, values in {"macro": result["macro"], **result["databases"]}.items():
                    records.append({"run_id": entry["id"], **settings, "seed": run["seed"], "split": split,
                                    "protocol": protocol, "database": database,
                                    **{key: values.get(key) for key in RATES}})
        latency_files = sorted(directory.glob("latency-*.json"))
        run["latency_reports"] = len(latency_files)
        runs.append(run)
        for file in latency_files:
            result = read_json(file)
            if not checkpoint or result["checkpoint_sha256"] != checkpoint:
                raise ValueError(f"Benchmark provenance differs: {file}")
            # Compare identical measurement setups, including the probe and software stack.
            cohort = {key: result[key] for key in (
                "image_sha256", "device", "hardware", "dtype", "torch_num_threads", "warmup",
                "iterations", "torch_version", "torch_cuda_version", "float32_matmul_precision")}
            latencies.append({"run_id": entry["id"], **settings, "seed": run["seed"],
                              "cohort": json.dumps(cohort, sort_keys=True),
                              **result["embedding"], "preprocessing_median_ms": result["preprocessing"]["median_ms"]})

    _write_csv(output / "runs.csv", list(runs[0]), runs)
    _write_csv(output / "metrics.csv", ("run_id", *SETTINGS, "seed", "split", "protocol", "database", *RATES), records)
    _write_csv(output / "latency.csv", ("run_id", *SETTINGS, "seed", "cohort", *LATENCY), latencies)

    groups = defaultdict(list)
    planned = defaultdict(int)
    for run in runs:
        planned[tuple(run[k] for k in SETTINGS)] += 1
    for row in records:
        groups[tuple(row[k] for k in CONDITIONS)].append(row)
    scopes = {(row["split"], row["protocol"], row["database"]) for row in records}
    scopes.update((split, protocol, "macro") for split in ("val", "test") for protocol in ("closed", "open"))
    summary = []
    for setting in sorted(planned):
        for scope in sorted(scopes):
            key = (*setting, *scope)
            values = groups[key]
            summary.append({**dict(zip(CONDITIONS, key)), "completed": len(values), "planned": planned[setting],
                            **_summary(values, RATES)})
    _write_csv(output / "summary.csv", (*CONDITIONS, "completed", "planned", *_metric_fields(RATES)), summary)

    groups = defaultdict(list)
    for row in latencies:
        groups[tuple(row[k] for k in (*SETTINGS, "cohort"))].append(row)
    latency_summary = [{**dict(zip((*SETTINGS, "cohort"), key)), **_summary(values, LATENCY)}
                       for key, values in sorted(groups.items())]
    _write_csv(output / "latency-summary.csv", (*SETTINGS, "cohort", *_metric_fields(LATENCY)), latency_summary)
    _plot(output, summary, latency_summary, entries)
    return {"runs": len(runs), "evaluations": sum(
        row[f"{split}_{kind}"] == "complete" for row in runs
        for split in ("val", "test") for kind in ("closed", "open")), "latency_reports": len(latencies)}


def _plot(output, summary, latencies, entries):
    if not any(row["completed"] for row in summary) and not latencies:
        return
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    membership = defaultdict(set)
    for entry in entries:
        membership[tuple(_settings(entry).values())].update(entry["groups"])
    charts = {"core": ("data_fraction", "Training data fraction"),
              "matched": ("data_fraction", "Training data fraction"),
              "resolution": ("input_size", "Input resolution (pixels)"),
              "embedding": ("embedding_dim", "Embedding dimension")}
    for group, (axis, label) in charts.items():
        for split in ("val", "test"):
            for protocol, metric in (("closed", "rank1"), ("closed", "fnmr"), ("open", "dir"), ("open", "fpir")):
                series = defaultdict(list)
                for row in summary:
                    if (row["split"], row["protocol"], row["database"]) != (split, protocol, "macro"):
                        continue
                    if row[f"{metric}_mean"] is None or group not in membership[tuple(row[k] for k in SETTINGS)]:
                        continue
                    fixed = tuple(f"{key}={row[key]}" for key in SETTINGS if key != axis)
                    series[fixed].append(row)
                if not series:
                    continue
                figure = Figure(figsize=(10, 5), layout="constrained")
                FigureCanvasAgg(figure)
                ax = figure.subplots()
                for fixed, rows in sorted(series.items()):
                    rows.sort(key=lambda row: row[axis])
                    ax.errorbar([r[axis] for r in rows], [r[f"{metric}_mean"] for r in rows],
                                yerr=[r[f"{metric}_std"] or 0 for r in rows],
                                marker="o", label=", ".join(fixed))
                ax.set(xlabel=label, ylabel=metric.upper(), title=f"{split} / {protocol}: {metric.upper()}")
                ax.legend(fontsize="x-small")
                figure.savefig(output / f"{group}-{split}-{protocol}-{metric}.png")

    cohorts = defaultdict(list)
    for row in latencies:
        cohorts[row["cohort"]].append(row)
    for index, rows in enumerate(cohorts.values(), 1):
        figure = Figure(figsize=(9, max(3, len(rows) * .3)), layout="constrained")
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        labels = [" / ".join(str(row[k]) for k in SETTINGS) for row in rows]
        positions = range(len(rows))
        ax.scatter([row["median_ms_mean"] for row in rows], positions, label="Median")
        ax.scatter([row["p95_ms_mean"] for row in rows], positions, label="p95")
        ax.set_yticks(list(positions), labels)
        ax.set(xlabel="Embedding latency (ms)", title=f"Comparable hardware and settings · cohort {index}")
        ax.legend()
        figure.savefig(output / f"latency-{index}.png")
