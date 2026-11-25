"""Create tables and figures without loading model checkpoints or image data."""
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, stdev

from src.artifacts import atomic_write_text, sha256
from src.evaluation import RATES
from src.experiments import analysis_for, read_json, run_dir

SETTINGS = ("model", "initialization", "data_fraction", "input_size", "embedding_dim", "selector_mode")
CONDITIONS = (*SETTINGS, "split", "protocol", "database")
LATENCY = ("median_ms", "p95_ms", "preprocessing_median_ms", "device_transfer_median_ms",
           "end_to_end_median_ms", "end_to_end_p95_ms", "peak_allocated_bytes", "forward_flops",
           "fused_median_ms", "fused_p95_ms", "fused_end_to_end_median_ms", "fused_bn_layers")
INTERVAL_FIELDS = tuple(f"{metric}_{bound}" for metric in RATES if metric != "eer" for bound in ("ci_lower", "ci_upper"))
DELTA_FIELDS = tuple(f"{metric}_delta_vs_clean" for metric in RATES)
ANALYSIS_COMMON = ("run_id", *SETTINGS, "seed", "split", "protocol", "database")


def _write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _settings(entry):
    cfg = entry["config"]
    return dict(zip(SETTINGS, (entry["model"], cfg["model"]["initialization"],
                    cfg["data"]["subset_fraction"], cfg["model"]["input_size"], cfg["model"]["embedding_dim"],
                    (cfg.get("selector") or {}).get("mode", "none"))))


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


OCCLUSION_FIELDS = (*ANALYSIS_COMMON, "type", "percent", "rectangles", "placement_count",
                    "covered_percent_mean", "covered_percent_min", "covered_percent_max",
                    *_metric_fields(RATES), *DELTA_FIELDS)
EXPLANATION_FIELDS = (*ANALYSIS_COMMON, "method", "fill", "region", "random_repetitions",
                      "requested_percent", "covered_percent_mean", "covered_percent_min", "covered_percent_max",
                      *_metric_fields(RATES), "genuine_score_delta", "impostor_score_delta",
                      "fixed_clean_match_score_delta", *DELTA_FIELDS)


def generate_report(root, entries, output, analysis=None):
    output.mkdir(parents=True, exist_ok=True)
    runs, records, latencies, provenance, curves, operating_points = [], [], [], [], [], []
    occlusion_records, explanation_records = [], []
    for entry in entries:
        directory = run_dir(root, entry)
        settings = _settings(entry)
        marker = directory / "trained.json"
        checkpoint = read_json(marker)["checkpoint_sha256"] if marker.exists() else None
        run = {"run_id": entry["id"], **settings, "seed": entry["config"]["runtime"]["seed"],
               "studies": " ".join(entry["groups"]), "train": "complete" if checkpoint else (
                   "partial" if (directory / "latest.pt").exists() else "missing"),
               "analysis_required": analysis_for(entry, analysis) is not None}
        main_results = {}
        for split in ("val", "test"):
            for protocol in ("closed", "open"):
                path = directory / f"{split}-{protocol}.json"
                run[f"{split}_{protocol}"] = "missing"
                if not path.exists():
                    continue
                result = read_json(path)
                main_results[split, protocol] = result
                if not checkpoint or (result["checkpoint_sha256"], result["split"]) != (checkpoint, split):
                    raise ValueError(f"Evaluation provenance differs: {path}")
                run[f"{split}_{protocol}"] = "complete"
                raw_scores = result.get("raw_scores")
                if raw_scores:
                    raw_path = directory / raw_scores["path"] if not Path(raw_scores["path"]).is_absolute() else Path(raw_scores["path"])
                    if not raw_path.is_file() or sha256(raw_path) != raw_scores["sha256"]:
                        raise ValueError(f"Raw-score provenance differs: {raw_path}")
                provenance.append({"run_id": entry["id"], "split": split, "protocol": protocol,
                                   "checkpoint_sha256": checkpoint, "protocol_id": result["protocol_id"],
                                   "calibration_protocol_id": result["calibration_protocol_id"],
                                   "calibration_sha256": result.get("calibration_sha256"),
                                   "preprocessing_id": result["preprocessing_id"],
                                   "raw_scores_path": str(raw_scores["path"]) if raw_scores else None,
                                   "raw_scores_sha256": raw_scores["sha256"] if raw_scores else None,
                                   "code_revision": result.get("code_revision"),
                                   "source_sha256": result.get("source_sha256"),
                                   "dependency_hash": result.get("dependency_hash"),
                                   "final_test_manifest_sha256": result.get("final_test_manifest_sha256")})
                for database, values in {"macro": result["macro"], **result["databases"]}.items():
                    intervals = values.get("uncertainty", {})
                    records.append({"run_id": entry["id"], **settings, "seed": run["seed"], "split": split,
                                    "protocol": protocol, "database": database,
                                    **{key: values.get(key) for key in RATES},
                                    **{f"{key}_{bound}": intervals.get(key, {}).get("lower" if bound == "ci_lower" else "upper")
                                       for key in RATES if key != "eer" for bound in ("ci_lower", "ci_upper")}})
                    curves.append({"run_id": entry["id"], **settings, "seed": run["seed"],
                                   "split": split, "protocol": protocol, "database": database,
                                   **{key: values.get(key) for key in ("roc", "det", "cmc", "open_set_curve")}})
                    for label, point in sorted((values.get("operating_points") or {}).items()):
                        operating_points.append({
                            "run_id": entry["id"], **settings, "seed": run["seed"],
                            "split": split, "protocol": protocol, "database": database,
                            "target_fmr": label,
                            "threshold": point.get("threshold"),
                            **{k: point.get(k) for k in ("fmr", "fnmr", "dir", "fpir", "unknown_rejection")},
                        })
        for method in ("occlusion", "explanations"):
            for split in ("val", "test"):
                for protocol in ("closed", "open"):
                    key = f"{method}_{split}_{protocol}"
                    path = directory / f"{method}-{split}-{protocol}.json"
                    run[key] = "missing"
                    if not path.exists():
                        continue
                    document = read_json(path)
                    reference = main_results.get((split, protocol))
                    if (not reference or document["checkpoint_sha256"] != checkpoint
                            or document["protocol_id"] != reference["protocol_id"]
                            or document["calibration_sha256"] != reference["calibration_sha256"]):
                        raise ValueError(f"Analysis provenance differs: {path}")
                    run[key] = "complete"
                    if method == "occlusion":
                        occlusion_records.extend(_occlusion_rows(entry, run, document, reference))
                    else:
                        explanation_records.extend(_explanation_rows(entry, run, document, reference))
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
                "iterations", "torch_version", "torch_cuda_version", "float32_matmul_precision",
                *(('precision',) if "precision" in result else ()))}
            if "precision" in result:
                cohort["precision"] = result["precision"]
            fused = result.get("fused_bn") or {}
            latencies.append({"run_id": entry["id"], **settings, "seed": run["seed"],
                              "cohort": json.dumps(cohort, sort_keys=True),
                              **result["embedding"], "preprocessing_median_ms": result["preprocessing"]["median_ms"],
                              "device_transfer_median_ms": result.get("device_transfer", {}).get("median_ms"),
                              "end_to_end_median_ms": result.get("end_to_end", {}).get("median_ms"),
                              "end_to_end_p95_ms": result.get("end_to_end", {}).get("p95_ms"),
                              "peak_allocated_bytes": result.get("memory", {}).get("device_peak_allocated_bytes"),
                              "forward_flops": result.get("compute", {}).get("forward_flops"),
                              "fused_median_ms": fused.get("embedding", {}).get("median_ms"),
                              "fused_p95_ms": fused.get("embedding", {}).get("p95_ms"),
                              "fused_end_to_end_median_ms": fused.get("end_to_end", {}).get("median_ms"),
                              "fused_bn_layers": fused.get("fused_layers")})

    _write_csv(output / "runs.csv", list(runs[0]), runs)
    _write_csv(output / "metrics.csv", ("run_id", *SETTINGS, "seed", "split", "protocol", "database", *RATES, *INTERVAL_FIELDS), records)
    _write_csv(output / "operating-points.csv",
               ("run_id", *SETTINGS, "seed", "split", "protocol", "database", "target_fmr",
                "threshold", "fmr", "fnmr", "dir", "fpir", "unknown_rejection"), operating_points)
    _write_csv(output / "latency.csv", ("run_id", *SETTINGS, "seed", "cohort", *LATENCY), latencies)
    _write_csv(output / "occlusion.csv", OCCLUSION_FIELDS, occlusion_records)
    _write_csv(output / "explanations.csv", EXPLANATION_FIELDS, explanation_records)
    _write_csv(output / "provenance.csv", ("run_id", "split", "protocol", "checkpoint_sha256", "protocol_id",
                                            "calibration_protocol_id", "calibration_sha256", "preprocessing_id",
                                            "raw_scores_path", "raw_scores_sha256", "code_revision", "source_sha256",
                                            "dependency_hash", "final_test_manifest_sha256"), provenance)
    paired = _paired_deltas(records)
    _write_csv(output / "paired-deltas.csv", ("seed", "split", "protocol", "database", "initialization",
                                               "data_fraction", "input_size", "embedding_dim", "left_model",
                                               "right_model", "metric", "left", "right", "delta_right_minus_left"), paired)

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

    op_metrics = ("fmr", "fnmr", "dir", "fpir", "unknown_rejection")
    op_groups = defaultdict(list)
    for row in operating_points:
        op_groups[tuple(row[k] for k in (*CONDITIONS, "target_fmr"))].append(row)
    op_summary = [{**dict(zip((*CONDITIONS, "target_fmr"), key)), **_summary(values, op_metrics)}
                  for key, values in sorted(op_groups.items())]
    _write_csv(output / "operating-points-summary.csv",
               (*CONDITIONS, "target_fmr", *_metric_fields(op_metrics)), op_summary)

    groups = defaultdict(list)
    for row in latencies:
        groups[tuple(row[k] for k in (*SETTINGS, "cohort"))].append(row)
    latency_summary = [{**dict(zip((*SETTINGS, "cohort"), key)), **_summary(values, LATENCY)}
                       for key, values in sorted(groups.items())]
    _write_csv(output / "latency-summary.csv", (*SETTINGS, "cohort", *_metric_fields(LATENCY)), latency_summary)
    warnings = [{"type": "incomplete_run", "run_id": run["run_id"], "train": run["train"],
                 "val_closed": run["val_closed"], "val_open": run["val_open"]}
                for run in runs if run["train"] != "complete" or any(
                    run[f"val_{kind}"] != "complete" for kind in ("closed", "open"))]
    warnings.extend({"type": "analysis_missing", "run_id": run["run_id"], "analysis": method,
                     "split": "val", "protocol": protocol}
                    for entry, run in zip(entries, runs)
                    if (rule := analysis_for(entry, analysis))
                    for method in ("occlusion", "explanations") if rule[method]
                    for protocol in ("closed", "open") if run[f"{method}_val_{protocol}"] != "complete")
    warnings.extend({"type": "person_bootstrap_missing", "run_id": row["run_id"],
                     "split": row["split"], "protocol": row["protocol"], "database": row["database"]}
                    for row in records if row["fnmr_ci_lower"] is None)
    atomic_write_text(output / "warnings.json", json.dumps(warnings, indent=2) + "\n")
    _plot(output, summary, latency_summary, entries)
    _plot_biometric_curves(output, curves)
    _plot_analysis(output, occlusion_records, explanation_records)
    return {"runs": len(runs), "evaluations": sum(
        row[f"{split}_{kind}"] == "complete" for row in runs
        for split in ("val", "test") for kind in ("closed", "open")), "latency_reports": len(latencies),
            "warnings": len(warnings), "occlusion_rows": len(occlusion_records),
            "explanation_rows": len(explanation_records)}


def _scope(document, database):
    return document["macro"] if database == "macro" else document["databases"][database]


def _clean_deltas(stats, clean):
    return {f"{metric}_delta_vs_clean": (stats[f"{metric}_mean"] - clean[metric]
                                         if stats[f"{metric}_mean"] is not None and clean.get(metric) is not None else None)
            for metric in RATES}


def _coverage(values, database):
    if database != "macro":
        return values[database]
    return {"mean": mean(item["mean"] for item in values.values()),
            "min": min(item["min"] for item in values.values()),
            "max": max(item["max"] for item in values.values())}


def _analysis_identity(entry, run, document, database):
    return {"run_id": entry["id"], **_settings(entry), "seed": run["seed"],
            "split": document["split"], "protocol": document["protocol_kind"], "database": database}


def _occlusion_rows(entry, run, document, clean):
    rows = []
    for condition in document["conditions"]:
        scopes = ["macro", *condition["placements"][0]["databases"]]
        coverage = [{"mean": mean(place["covered_percent"][db]["mean"] for db in place["covered_percent"]),
                     "min": min(place["covered_percent"][db]["min"] for db in place["covered_percent"]),
                     "max": max(place["covered_percent"][db]["max"] for db in place["covered_percent"])}
                    for place in condition["placements"]]
        for database in scopes:
            observations = [_scope(place, database) for place in condition["placements"]]
            stats = _summary(observations, RATES)
            covered = _coverage(condition["placements"][0]["covered_percent"], database)
            all_coverage = coverage if database == "macro" else [place["covered_percent"][database]
                                                                 for place in condition["placements"]]
            covered = {"mean": mean(item["mean"] for item in all_coverage),
                       "min": min(item["min"] for item in all_coverage),
                       "max": max(item["max"] for item in all_coverage)}
            rows.append({**_analysis_identity(entry, run, document, database), "type": condition["type"],
                         "percent": condition["percent"], "rectangles": condition["rectangles"],
                         "placement_count": len(condition["placements"]),
                         "covered_percent_mean": covered["mean"], "covered_percent_min": covered["min"],
                         "covered_percent_max": covered["max"], **stats, **_clean_deltas(stats, _scope(clean, database))})
    return rows


def _explanation_rows(entry, run, document, clean):
    rows = []
    databases = ["macro", *document["fills"]["zero"]["top"]["databases"]]
    coverage = {}
    for database in databases:
        covered = _coverage(document["covered_percent"], database)
        coverage[database] = covered
    for fill, variants in document["fills"].items():
        for region in ("top", "bottom", "random_mean"):
            keys = [f"random_{index}" for index in range(document["random_repeats"])] if region == "random_mean" else [region]
            for database in databases:
                observations = [_scope(variants[key], database) for key in keys]
                stats = _summary(observations, RATES)
                deltas = []
                for key in keys:
                    values = variants[key].get("score_delta_by_database", {})
                    if database != "macro" and database in values:
                        deltas.append(values[database])
                def score_mean(name):
                    values = [row[name] for row in deltas if row.get(name) is not None]
                    return mean(values) if values else None
                rows.append({**_analysis_identity(entry, run, document, database), "method": document["method"],
                             "fill": fill, "region": region,
                             "random_repetitions": len(keys) if region == "random_mean" else 0,
                             "requested_percent": document["requested_percent"],
                             "covered_percent_mean": coverage[database]["mean"],
                             "covered_percent_min": coverage[database]["min"],
                             "covered_percent_max": coverage[database]["max"], **stats,
                             "genuine_score_delta": score_mean("genuine_mean"),
                             "impostor_score_delta": score_mean("impostor_mean"),
                             "fixed_clean_match_score_delta": score_mean("fixed_clean_match_mean"),
                             **_clean_deltas(stats, _scope(clean, database))})
    return rows


def _plot_analysis(output, occlusion, explanations):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    groups = defaultdict(list)
    for row in occlusion:
        if row["database"] == "macro":
            key = (row["split"], row["protocol"], row["type"], row["model"], row["initialization"],
                   row["data_fraction"], row["input_size"], row["embedding_dim"])
            groups[key].append(row)
    for key, rows in groups.items():
        split, protocol, kind, model = key[:4]
        figure = Figure(figsize=(8, 5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2)
        percentages = sorted({row["percent"] for row in rows})
        for column, metric in enumerate(("fnmr", "rank1")):
            values = [[row[f"{metric}_mean"] for row in rows if row["percent"] == percent
                       and row[f"{metric}_mean"] is not None] for percent in percentages]
            if all(values):
                axes[column].errorbar(percentages, [mean(items) for items in values], marker="o")
            axes[column].set(xlabel="Occluded content (%)", ylabel=metric.upper(), ylim=(0, 1))
        figure.suptitle(f"{split}/{protocol} {kind}: {model}; mean over placements and seeds")
        stem = f"occlusion-{split}-{protocol}-{kind}-{model}-{key[4]}-{key[5]}-{key[6]}-{key[7]}"
        figure.savefig(output / f"{stem}.png")
    groups = defaultdict(list)
    for row in explanations:
        if row["database"] == "macro":
            key = (row["split"], row["protocol"], row["model"], row["fill"])
            groups[key].append(row)
    for (split, protocol, model, fill), rows in groups.items():
        figure = Figure(figsize=(8, 5), layout="constrained")
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        ordered = sorted(rows, key=lambda row: (row["region"], row["seed"]))
        labels = [f"{row['region']} / seed {row['seed']}" for row in ordered]
        ax.bar(range(len(ordered)), [row["fnmr_mean"] for row in ordered])
        ax.set_xticks(range(len(ordered)), labels, rotation=35, ha="right")
        ax.set(ylabel="Macro FNMR", ylim=(0, 1), title=f"{split}/{protocol}: {model}, {fill} fill")
        figure.savefig(output / f"explanation-{split}-{protocol}-{model}-{fill}.png")


def _paired_deltas(records):
    groups = defaultdict(list)
    for row in records:
        key = tuple(row[key] for key in ("seed", "split", "protocol", "database", "initialization",
                                        "data_fraction", "input_size", "embedding_dim"))
        groups[key].append(row)
    output = []
    for key, rows in sorted(groups.items()):
        for left, right in combinations(sorted(rows, key=lambda row: row["model"]), 2):
            if left["model"] == right["model"] or left["run_id"] == right["run_id"]:
                continue
            for metric in RATES:
                if left[metric] is not None and right[metric] is not None:
                    output.append({**dict(zip(("seed", "split", "protocol", "database", "initialization",
                                               "data_fraction", "input_size", "embedding_dim"), key)),
                                   "left_model": left["model"], "right_model": right["model"],
                                   "metric": metric, "left": left[metric], "right": right[metric],
                                   "delta_right_minus_left": right[metric] - left[metric]})
    return output


def _primary_curve_groups(groups):
    """Focus crowded multi-study curve plots on primary full-data baseline models."""
    if len(groups) <= 8:
        return groups
    max_frac = max(setting[2] for setting in groups)
    min_size = min(setting[3] for setting in groups)
    dims = sorted({setting[4] for setting in groups})
    base_dim = 256 if 256 in dims else dims[len(dims) // 2]
    filtered = {
        setting: rows for setting, rows in groups.items()
        if setting[2] == max_frac and setting[3] == min_size and setting[4] == base_dim and setting[5] == "none"
    }
    return filtered if len(filtered) >= 2 else groups


def _curve_label(setting):
    model, init, frac, size, dim, sel = setting
    parts = [model, init]
    if frac != 1.0:
        parts.append(f"{int(round(frac * 100))}%")
    if size != 224:
        parts.append(f"{size}px")
    if dim != 256:
        parts.append(f"d={dim}")
    if sel != "none":
        parts.append(sel)
    return " · ".join(parts)


def _plot_biometric_curves(output, records):
    if not records:
        return
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    for kind in ("roc", "det", "cmc", "open_set_curve"):
        scopes = sorted({(row["split"], row["protocol"], row["database"]) for row in records if row.get(kind)})
        for split, protocol, database in scopes:
            groups = defaultdict(list)
            for row in records:
                if (row["split"], row["protocol"], row["database"]) == (split, protocol, database) and row.get(kind):
                    groups[tuple(row[key] for key in SETTINGS)].append(row[kind])
            if not groups:
                continue
            groups = _primary_curve_groups(groups)
            figure = Figure(figsize=(10.5, 5.5), layout="constrained")
            FigureCanvasAgg(figure)
            ax = figure.subplots()
            if kind == "cmc":
                for setting, rows in sorted(groups.items()):
                    width = max(len(row) for row in rows)
                    arrays = [[row[min(index, len(row) - 1)] for index in range(width)] for row in rows]
                    values = np.mean(np.asarray(arrays), axis=0)
                    limit = min(width, 20)
                    ax.plot(np.arange(1, limit + 1), values[:limit], marker="o", markersize=3, label=_curve_label(setting))
                ax.set(xlabel="Rank", ylabel="Identification Rate (CMC)",
                       title=f"{split} / {protocol}: {database} CMC (mean over seeds)")
                ax.set_ylim(0, 1.02)
            elif kind == "open_set_curve":
                grid = np.linspace(0, 0.25, 251)
                for setting, rows in sorted(groups.items()):
                    arrays = [np.interp(grid, np.asarray(row["fpir"]), np.asarray(row["dir"])) for row in rows]
                    ax.plot(grid, np.mean(np.asarray(arrays), axis=0), label=_curve_label(setting))
                ax.axvline(0.05, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
                ax.axvline(0.01, color="gray", linestyle=":", linewidth=0.9, alpha=0.7)
                ax.set(xlabel="FPIR", ylabel="DIR", xlim=(-0.003, 0.25), ylim=(0, 1.02),
                       title=f"{split} / {protocol}: {database} Open-Set DIR vs FPIR (mean over seeds)")
            else:
                grid = np.linspace(0, 0.10, 201)
                x_name, y_name = ("fmr", "tmar") if kind == "roc" else ("fmr", "fnmr")
                for setting, rows in sorted(groups.items()):
                    arrays = [np.interp(grid, np.asarray(row[x_name]), np.asarray(row[y_name])) for row in rows]
                    ax.plot(grid, np.mean(np.asarray(arrays), axis=0), label=_curve_label(setting))
                ax.axvline(0.01, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
                ax.axvline(0.001, color="gray", linestyle=":", linewidth=0.9, alpha=0.7)
                ax.set(xlabel="FMR (low-FMR region)",
                       ylabel="1 - FNMR" if kind == "roc" else "FNMR",
                       xlim=(-0.002, 0.10),
                       ylim=(0, 1.02) if kind == "roc" else (-0.01, 1.02),
                       title=f"{split} / {protocol}: {database} {kind.upper()} (mean over seeds)")
            ax.grid(alpha=.25)
            ax.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True)
            suffix = "" if database == "macro" else f"-{database}"
            stem = "fpir-dir" if kind == "open_set_curve" else kind
            figure.savefig(output / f"{stem}-{split}-{protocol}{suffix}.png")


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
            for protocol, metric in (("closed", "rank1"), ("closed", "fnmr"), ("closed", "fmr"),
                                     ("closed", "eer"), ("open", "dir"), ("open", "fpir")):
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
                figure = Figure(figsize=(10.5, 5), layout="constrained")
                FigureCanvasAgg(figure)
                ax = figure.subplots()
                for fixed, rows in sorted(series.items()):
                    rows.sort(key=lambda row: row[axis])
                    ax.errorbar([r[axis] for r in rows], [r[f"{metric}_mean"] for r in rows],
                                yerr=[r[f"{metric}_std"] or 0 for r in rows],
                                marker="o", label=", ".join(fixed))
                if metric == "fmr":
                    ax.axhline(0.01, color="gray", linestyle="--", linewidth=1.0, alpha=0.75, label="target FMR = 1%")
                ax.set(xlabel=label, ylabel=metric.upper(), title=f"{split} / {protocol}: {metric.upper()}")
                ax.grid(alpha=.25)
                ax.legend(fontsize="x-small", loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True)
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
