"""Generate supplementary vector figures from the frozen ROI test report."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from generate_doc_figures import MODELS, OUTPUT, ROOT, prettify, read_report, seed_values
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


def plot_data_deltas(metrics, output):
    fractions = (25, 50, 100)
    figure, axes = plt.subplots(1, 3, figsize=(9, 2.9), layout="constrained", sharey=True)
    panels = ("Fine-tuned (FT)", "From scratch", "FT − Scratch")
    for ax, title in zip(axes, panels):
        prettify(ax)
        ax.axhline(0, color=".5", lw=0.8)
        ax.set_title(title)
    intervals = ("50 − 25", "100 − 50", "100 − 25")
    for ax in axes[:2]:
        ax.set_xticks(range(3), intervals)
        ax.set_xlabel("Training share comparison [%]")
    axes[2].set_xticks(range(3), ("25", "50", "100"))
    axes[2].set_xlabel("Training share [%]")
    axes[0].set_ylabel("Rank-1 difference [pp]")

    for index, (model, (name, color, marker)) in enumerate(MODELS.items()):
        ft, scratch = (
            [
                mean(seed_values(
                    [row for row in metrics if row["model"] == model
                     and row["initialization"] == init
                     and float(row["data_fraction"]) == fraction / 100],
                    "rank1",
                ))
                for fraction in fractions
            ] for init in ("imagenet", "scratch")
        )
        for ax, values in zip(axes[:2], (ft, scratch)):
            deltas = values[1] - values[0], values[2] - values[1], values[2] - values[0]
            ax.bar([i + 0.24 * (index - 1) for i in range(3)], deltas,
                   width=0.23, color=color, label=name)
        axes[2].plot(range(3), [a - b for a, b in zip(ft, scratch)],
                     marker=marker, color=color, lw=1.8)
    axes[0].set_ylim(-4, 29)
    figure.suptitle("Rank-1 gains on the held-out test · 224 px · d = 256", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    figure.savefig(output / "training-data-deltas.pdf")
    plt.close(figure)


def plot_open_occlusion(rows, output):
    coverage = (10, 25, 40, 60)
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", sharey=True)
    for ax, (kind, title) in zip(axes, (("block", "Single block"), ("scattered", "Five scattered rectangles"))):
        curves = {}
        for model, (name, color, marker) in MODELS.items():
            curves[model] = [
                mean(seed_values([r for r in rows if r["model"] == model and r["type"] == kind
                                  and int(r["percent"]) == percent], "dir_mean"))
                for percent in coverage
            ]
            ax.plot(coverage, curves[model], marker=marker, color=color, lw=1.8, label=f"{name} (FT)")
        dei, conv = curves["deit_tiny"], curves["convnext_femto"]
        ax.text(0.96, 0.95, f"DeiT / ConvNeXt DIR\n40%: {dei[2] / conv[2]:.2f}×   60%: {dei[3] / conv[3]:.2f}×",
                ha="right", va="top", transform=ax.transAxes, fontsize=8.5)
        prettify(ax)
        ax.set(title=title, xticks=coverage, xlabel="Occluded probe content [%]", ylim=(0, 103))
    axes[0].set_ylabel("Open-set DIR [%]")
    figure.suptitle("Held-out test · 1% FMR calibration · 224 px · d = 256", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    figure.savefig(output / "open-set-occlusion.pdf")
    plt.close(figure)


def plot_operating_points(primary, strict, output):
    configurations = (
        ("convnext_femto", "imagenet", "224", "256", "ConvNeXt-Femto FT", "#256b70", "-"),
        ("convnext_femto", "imagenet", "288", "256", "ConvNeXt-Femto FT, 288 px", "#256b70", ":"),
        ("deit_tiny", "imagenet", "224", "512", "DeiT-Tiny FT, d = 512", "#b94a24", "-"),
        ("deit_tiny", "imagenet", "224", "256", "DeiT-Tiny FT, d = 256", "#b94a24", "--"),
        ("deit_tiny", "imagenet", "224", "128", "DeiT-Tiny FT, d = 128", "#b94a24", ":"),
        ("shvit_s1", "imagenet", "224", "256", "SHViT-S1 FT", "#55458b", "-"),
        ("shvit_s1", "scratch", "224", "256", "SHViT-S1 from scratch", "#55458b", "--"),
        ("convnext_matched", "scratch", "224", "256", "ConvNeXt-Matched from scratch", "#525a63", "-"),
    )
    figure, ax = plt.subplots(figsize=(8.7, 3.6), layout="constrained")
    lines = []
    for model, init, px, width, label, color, style in configurations:
        key = (model, init, px, width)
        points = [
            (100 * float(report[key]["fpir_mean"]), 100 * float(report[key]["dir_mean"]))
            for report in (primary, strict)
        ]
        ax.annotate("", xy=points[1], xytext=points[0],
                    arrowprops={"arrowstyle": "->", "color": color, "linestyle": style, "lw": 1.6})
        for point, marker in zip(points, ("o", "D")):
            ax.scatter(*point, color=color, edgecolors="white", linewidths=0.45,
                       marker=marker, s=33, zorder=3)
        lines.append(Line2D([], [], color=color, linestyle=style, label=label))
    lines.extend([
        Line2D([], [], color=".28", marker="o", linestyle="none", label="1% FMR target"),
        Line2D([], [], color=".28", marker="D", linestyle="none", label="0.1% FMR target"),
    ])
    prettify(ax)
    ax.grid(axis="x", alpha=0.2)
    ax.set(xlabel="False positive identification rate, FPIR [%]",
           ylabel="Detection and identification rate, DIR [%]", xlim=(0, 47), ylim=(79, 99))
    ax.set_title("Open-set operating points on the held-out test", loc="left")
    ax.legend(handles=lines, loc="center left", bbox_to_anchor=(1.015, 0.5), frameon=False, fontsize=8.5)
    figure.savefig(output / "open-set-fmr-tradeoff.pdf")
    plt.close(figure)


def plot_per_database(metrics, output):
    databases = {
        "mmcbnu": "MMCBNU-6000", "thu": "THU-FVFDT\nCross-session",
        "fv_usm": "FV-USM\nCross-session", "finger_vein_database": "SDUMLA-HMT\nDeskewed ROI",
    }
    configurations = (
        ("convnext_femto", "imagenet", "256", "ConvNeXt-Femto FT"),
        ("deit_tiny", "imagenet", "512", "DeiT-Tiny FT, d = 512"),
        ("deit_tiny", "imagenet", "256", "DeiT-Tiny FT, d = 256"),
        ("shvit_s1", "imagenet", "256", "SHViT-S1 FT"),
        ("convnext_femto", "scratch", "256", "ConvNeXt-Femto from scratch"),
        ("shvit_s1", "scratch", "256", "SHViT-S1 from scratch"),
        ("deit_tiny", "scratch", "256", "DeiT-Tiny from scratch"),
        ("deit_patch8", "imagenet", "256", "DeiT-Patch8 FT"),
    )
    values = [
        [mean(seed_values([r for r in metrics if r["model"] == model and r["initialization"] == init
                          and r["embedding_dim"] == width and r["database"] == db], "rank1"))
         for db in databases] for model, init, width, _ in configurations
    ]
    figure, ax = plt.subplots(figsize=(7.2, 3.55), layout="constrained")
    mesh = ax.imshow(values, cmap="YlGnBu", vmin=70, vmax=100, aspect="auto", interpolation="nearest")
    cbar = figure.colorbar(mesh, ax=ax, shrink=0.9, pad=0.035)
    cbar.set_label("Closed-set Rank-1 [%]")
    ax.set_xticks(range(len(databases)), databases.values())
    ax.set_yticks(range(len(configurations)), [item[-1] for item in configurations])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row, scores in enumerate(values):
        for col, value in enumerate(scores):
            ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if value >= 91 else "#182835")
    ax.set_title("Held-out Rank-1 by database · 224 px · full training data", loc="left")
    figure.savefig(output / "per-database-rank1.pdf")
    plt.close(figure)


def plot_deletion_by_database(rows, output):
    databases = {
        "mmcbnu": "MMCBNU", "thu": "THU",
        "fv_usm": "FV-USM", "finger_vein_database": "SDUMLA",
    }
    figure, ax = plt.subplots(figsize=(3.55, 1.6), layout="constrained")
    bar_width = 0.23
    for index, (model, (name, color, _)) in enumerate(MODELS.items()):
        gaps = []
        for database in databases:
            subset = [r for r in rows if r["database"] == database and r["model"] == model]
            top, random = [
                mean(seed_values([r for r in subset if r["region"] == region], "rank1_delta_vs_clean"))
                for region in ("top", "random_mean")
            ]
            gaps.append(random - top)
        ax.bar([i + (index - 1) * bar_width for i in range(len(databases))], gaps,
               width=bar_width, color=color, label=name)
    prettify(ax)
    ax.set(xlabel="Database", ylabel="Extra Rank-1 loss [pp]",
           xticks=range(len(databases)), xticklabels=databases.values(), yticks=(0, 1, 2, 3, 4))
    figure.legend(loc="outside upper center", ncol=3, frameon=False, fontsize=7,
                  handletextpad=0.35, columnspacing=1.2)
    figure.savefig(output / "deletion-by-database.pdf")
    plt.close(figure)


def plot_appendix(closed_occlusion, open_occlusion, primary, strict, output):
    leaders = (
        ("convnext_femto", "256", "ConvNeXt-Femto"),
        ("deit_tiny", "512", "DeiT-Tiny"),
    )
    with plt.rc_context({"font.size": 7.5}):
        figure, ax = plt.subplots(figsize=(3.55, 1.25), layout="constrained")
        for model, width, name in leaders:
            _, color, _ = MODELS[model]
            key = (model, "imagenet", "224", width)
            start, end = [
                (100 * float(report[key]["fpir_mean"]), 100 * float(report[key]["dir_mean"]))
                for report in (primary, strict)
            ]
            ax.annotate("", xy=end, xytext=start,
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2})
            ax.scatter(*start, color=color, marker="o", s=13, label=name, zorder=3)
            ax.scatter(*end, color=color, marker="D", s=13, zorder=3)
        prettify(ax)
        ax.set(xlabel="False positive identification rate [%]", ylabel="DIR [%]",
               xlim=(0, 46), ylim=(89, 98.5), yticks=(90, 94, 98))
        ax.legend(loc="lower right", frameon=False, fontsize=7, ncol=2, handletextpad=0.25)
        figure.savefig(output / "appendix-fmr.pdf")
        plt.close(figure)

        figure, axes = plt.subplots(1, 2, figsize=(3.55, 1.92))
        coverage = (10, 25, 40, 60)
        mask_styles = (("block", "-", "One block"), ("scattered", "--", "Five scattered rectangles"))
        closed_macro = [r for r in closed_occlusion if r["database"] == "macro"]
        for ax, rows, metric in zip(axes, (closed_macro, open_occlusion), ("rank1_delta_vs_clean", "dir_mean")):
            for model, (name, color, marker) in MODELS.items():
                for kind, style, _ in mask_styles:
                    values = [
                        mean(seed_values([r for r in rows if r["model"] == model and r["type"] == kind
                                          and int(r["percent"]) == percent], metric))
                        for percent in coverage
                    ]
                    ax.plot(coverage, values, color=color, marker=marker, markersize=2.5,
                            ls=style, lw=1.05, label=name if kind == "block" else None)
            prettify(ax)
            ax.set(xticks=coverage)
        axes[0].set(title="(a) Closed-set", ylabel="Rank-1 change [pp]", yticks=(-100, -50, 0))
        axes[1].set(title="(b) Open-set", ylabel="DIR [%]", yticks=(0, 50, 100))
        figure.subplots_adjust(left=0.17, right=0.975, bottom=0.39, top=0.86, wspace=0.58)
        figure.supxlabel("Occluded probe content [%]", y=0.235, fontsize=7.5)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.105), frameon=False,
                      fontsize=7, ncol=3, handletextpad=0.3, columnspacing=0.9)
        mask_handles = [Line2D([], [], color="0.2", ls=style, lw=1.05, label=label)
                        for _, style, label in mask_styles]
        figure.legend(handles=mask_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
                      frameon=False, fontsize=7, ncol=2, handletextpad=0.4)
        figure.savefig(output / "appendix-occlusion.pdf")
        plt.close(figure)

        databases = {
            "mmcbnu": "MMCBNU-6000", "thu": "THU-FVFDT",
            "fv_usm": "FV-USM", "finger_vein_database": "SDUMLA-HMT",
        }
        block = [r for r in closed_occlusion if r["type"] == "block" and r["percent"] == "40"]
        positions = range(len(databases))
        values = {
            model: [
                mean(seed_values([r for r in block if r["model"] == model and r["database"] == db], "rank1_mean"))
                for db in databases
            ]
            for model, _, _ in leaders
        }
        figure, ax = plt.subplots(figsize=(3.55, 1.25), layout="constrained")
        ax.hlines(positions, values["convnext_femto"], values["deit_tiny"], color=".7", lw=1.1)
        for model, _, name in leaders:
            _, color, marker = MODELS[model]
            ax.scatter(values[model], positions, color=color, marker=marker, s=16, label=name, zorder=3)
        prettify(ax)
        ax.grid(axis="x", alpha=0.24, linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.set(xlabel="Closed-set Rank-1 [%]", xlim=(0, 100), xticks=(0, 25, 50, 75, 100),
               yticks=positions, yticklabels=databases.values(), ylim=(3.5, -0.5))
        ax.tick_params(axis="y", length=0)
        figure.legend(loc="outside upper center", ncol=2, frameon=False,
                      fontsize=7, handletextpad=0.35, columnspacing=1.2)
        figure.savefig(output / "appendix-databases.pdf")
        plt.close(figure)


def plot_val_test_parity(report, output):
    rows = {}
    with (report / "summary.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["protocol"] != "closed" or row["database"] != "macro" or row["selector_mode"] != "none":
                continue
            key = (row["model"], row["initialization"], float(row["data_fraction"]),
                   int(row["input_size"]), int(row["embedding_dim"]))
            rows.setdefault(key, {})[row["split"]] = 100.0 * float(row["rank1_mean"])

    styles = {
        **{k: (name, color) for k, (name, color, _) in MODELS.items()},
        "convnext_matched": ("ConvNeXt-Femto", MODELS["convnext_femto"][1]),
        "deit_patch8": ("DeiT-Tiny", MODELS["deit_tiny"][1]),
    }
    figure, axis = plt.subplots(figsize=(4.9, 3.65), layout="constrained")
    axis.plot((58, 100), (58, 100), "--", color=".55", linewidth=1.0, zorder=1)
    for (model, init, frac, _, _), splits in sorted(rows.items()):
        if "val" not in splits or "test" not in splits:
            continue
        _, color = styles[model]
        marker = "o" if init == "imagenet" else "^"
        size = 46 if frac == 1.0 else 30
        axis.scatter(splits["val"], splits["test"], color=color, marker=marker, s=size,
                     edgecolors="white", linewidths=0.5, alpha=0.92, zorder=3)
    handles = [
        plt.Line2D([], [], linestyle="--", color=".55", linewidth=1.0, label="Test = Val"),
        *[plt.Line2D([], [], linestyle="none", marker="o", markersize=6, color=color, label=name)
          for _, (name, color, _) in MODELS.items()],
        plt.Line2D([], [], linestyle="none", marker="o", markersize=5.5, color=".35", label="Fine-tuned"),
        plt.Line2D([], [], linestyle="none", marker="^", markersize=5.5, color=".35", label="From scratch"),
    ]
    prettify(axis)
    axis.set(
        xlabel="Validation Rank-1 [%]",
        ylabel="Held-out test Rank-1 [%]",
        xlim=(58, 100.5),
        ylim=(58, 100.5),
        xticks=range(60, 101, 10),
        yticks=range(60, 101, 10),
    )
    axis.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor=".85", fontsize=8.5)
    figure.savefig(output / "val-test-parity.pdf")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "runs/final-roi-study-2026-11-27/report")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--appendix", action="store_true", help="Render the compact paper appendix figures.")
    args = parser.parse_args()

    def rows(name):
        with (args.report / name).open(encoding="utf-8", newline="") as source:
            return [r for r in csv.DictReader(source) if r["split"] == "test" and r["selector_mode"] == "none"]

    def open_points(data):
        return {
            (r["model"], r["initialization"], r["input_size"], r["embedding_dim"]): r
            for r in data if r["protocol"] == "open" and r["database"] == "macro"
            and float(r["data_fraction"]) == 1 and r["dir_n"] == r["fpir_n"] == "3"
        }

    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    occlusion = [r for r in rows("occlusion.csv") if r["initialization"] == "imagenet" and r["input_size"] == "224"
                 and r["embedding_dim"] == "256" and float(r["data_fraction"]) == 1]
    open_occlusion = [r for r in occlusion if r["protocol"] == "open" and r["database"] == "macro"]
    primary = open_points(rows("summary.csv"))
    strict = open_points([
        r for r in rows("operating-points-summary.csv") if float(r["target_fmr"]) == 0.001
    ])
    if args.appendix:
        closed_occlusion = [r for r in occlusion if r["protocol"] == "closed"]
        plot_appendix(closed_occlusion, open_occlusion, primary, strict, args.output)
        plot_val_test_parity(args.report, args.output)
    else:
        metrics = [r for r in rows("metrics.csv") if r["protocol"] == "closed" and r["input_size"] == "224"
                   and float(r["data_fraction"]) == 1]
        plot_data_deltas(read_report(args.report / "metrics.csv"), args.output)
        plot_open_occlusion(open_occlusion, args.output)
        plot_operating_points(primary, strict, args.output)
        plot_per_database(metrics, args.output)
        deletion = [r for r in rows("explanations.csv") if r["protocol"] == "closed" and r["fill"] == "blur"
                    and r["initialization"] == "imagenet" and r["input_size"] == "224"
                    and r["embedding_dim"] == "256" and float(r["data_fraction"]) == 1]
        plot_deletion_by_database(deletion, args.output)


if __name__ == "__main__":
    main()
