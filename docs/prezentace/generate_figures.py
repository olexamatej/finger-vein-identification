"""Build slide figures from frozen study aggregates and optional local validation scans."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / "runs/final-roi-study-2026-11-27/report"

sys.path.insert(0, str(HERE.parent / "doku"))
from generate_doc_appendix_figures import plot_val_test_parity
from generate_doc_figures import MODELS, SAMPLE_PATHS, plt, prettify, read_report, seed_values, synthetic_sample
from PIL import Image


def test_rows(report, name):
    with (report / name).open(encoding="utf-8", newline="") as source:
        return [
            row for row in csv.DictReader(source)
            if row["split"] == "test" and row["protocol"] == "closed"
            and row["database"] == "macro" and row["selector_mode"] == "none"
            and row["initialization"] == "imagenet" and float(row["data_fraction"]) == 1
            and row["input_size"] == "224" and row["embedding_dim"] == "256"
        ]


def illustrative_scans():
    sample = synthetic_sample()
    roi = sample.crop((8, 32, 312, 92))
    raw = Image.new("L", (320, 240), color=40)
    raw.paste(sample, (0, 56))
    raw = raw.rotate(8, resample=Image.Resampling.BICUBIC, fillcolor=40)
    portrait = roi.transpose(Image.Transpose.ROTATE_270)
    return raw, roi.resize((128, 60)), portrait.resize((100, 300)), portrait.resize((100, 200))


def plot_databases(images, output):
    labels = (
        ("SDUMLA-HMT", "Raw frame"),
        ("MMCBNU-6000", "Horizontal crop"),
        ("FV-USM", "Portrait crop"),
        ("THU-FVFDT2", "Portrait crop"),
    )
    figure, axes = plt.subplots(1, 4, figsize=(9, 2.2))
    for axis, image, (name, description) in zip(axes, images, labels):
        scale = 2 * max(image.size)
        half_width, half_height = image.width / scale, image.height / scale
        axis.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                    extent=(-half_width, half_width, -half_height, half_height))
        axis.set(xlim=(-0.5, 0.5), ylim=(-0.5, 0.5))
        size = rf"${image.width}\times{image.height}$"
        axis.set_title(f"{name}\n{description} · {size}", fontsize=10, linespacing=1.55, pad=8)
        axis.axis("off")
    figure.subplots_adjust(left=0.01, right=0.99, top=0.79, bottom=0.02, wspace=0.06)
    figure.savefig(output / "database-formats.pdf", dpi=200)
    plt.close(figure)


def plot_training(metrics, output):
    fractions = (25, 50, 100)
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.35), sharey=True, layout="constrained")
    for axis, (model, (name, color, marker)) in zip(axes, MODELS.items()):
        series = [
            (model, "imagenet", "-", color, marker, "ImageNet fine-tuning"),
            (model, "scratch", "--", color, marker, "From scratch"),
        ]
        if model == "convnext_femto":
            series.append(("convnext_matched", "scratch", ":", ".35", "D", "ConvNeXt-Matched (scratch)"))
        for key, init, style, series_color, symbol, label in series:
            values = [
                mean(seed_values(
                    [row for row in metrics if row["model"] == key
                     and row["initialization"] == init and float(row["data_fraction"]) == fraction / 100],
                    "rank1",
                ))
                for fraction in fractions
            ]
            axis.plot(fractions, values, style, color=series_color, marker=symbol, label=label)
        prettify(axis)
        axis.set(title=name, xticks=fractions, yticks=range(55, 101, 15),
                 xlim=(17, 108), ylim=(51, 102))
    axes[0].set_ylabel("Closed-set Rank-1 [%]")
    figure.supxlabel("Share of training subjects [%]")
    handles, labels = axes[0].get_legend_handles_labels()
    legend = figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    for line in legend.get_lines()[:2]:
        line.set_color(".25")
        line.set_marker("")
    figure.savefig(output / "training-data.pdf")
    plt.close(figure)


def plot_occlusion(metrics, rows, output):
    coverage = (10, 25, 40, 60)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.35), sharey=True, layout="constrained")
    for axis, (kind, title) in zip(axes, (("block", "One block"), ("scattered", "Five scattered rectangles"))):
        for model, (name, color, marker) in MODELS.items():
            clean = mean(seed_values([r for r in metrics if r["model"] == model
                                      and r["initialization"] == "imagenet"
                                      and float(r["data_fraction"]) == 1], "rank1"))
            occluded = [
                mean(seed_values([r for r in rows if r["model"] == model and r["type"] == kind
                                  and int(r["percent"]) == percent], "rank1_mean"))
                for percent in coverage
            ]
            axis.plot((0, *coverage), (clean, *occluded), color=color, marker=marker, label=name)
        prettify(axis)
        axis.set(title=title, xticks=(0, *coverage), ylim=(0, 103))
    axes[0].set_ylabel("Closed-set Rank-1 [%]")
    figure.supxlabel("Probe content occluded [%]")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    figure.savefig(output / "occlusion-results.pdf")
    plt.close(figure)


def plot_deletion(rows, output):
    figure, axis = plt.subplots(figsize=(8, 2.8), layout="constrained")
    for region, label, offset, color in (
        ("top", "Highest-ranked regions", -0.2, "#17578a"),
        ("random_mean", "Random regions", 0.2, "#b7c8d9"),
    ):
        losses = [
            -mean(seed_values([r for r in rows if r["model"] == model and r["fill"] == "blur"
                               and r["region"] == region and float(r["requested_percent"]) == 20],
                              "rank1_delta_vs_clean"))
            for model in MODELS
        ]
        bars = axis.bar([i + offset for i in range(len(MODELS))], losses,
                        width=0.36, color=color, label=label)
        axis.bar_label(bars, fmt="%.2f", padding=3)
    prettify(axis)
    axis.set(xticks=range(len(MODELS)), xticklabels=[name for name, _, _ in MODELS.values()],
             ylabel="Rank-1 loss [pp]", ylim=(0, 3))
    figure.legend(loc="outside upper center", ncol=2, frameon=False)
    figure.savefig(output / "attention-deletion.pdf")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--real-scans", action="store_true",
                        help="render validation examples for the private presentation")
    args = parser.parse_args()
    if args.real_scans:
        private_output = ROOT / "outputs/presentation"
        private_output.mkdir(parents=True, exist_ok=True)
        images = []
        for database in ("finger_vein_database", "mmcbnu", "fv_usm", "thu"):
            with Image.open(ROOT / "datasets/prepared" / SAMPLE_PATHS[database]) as scan:
                images.append(scan.convert("L"))
        plot_databases(images, private_output)
        return

    output = HERE / "img"
    metrics = read_report(args.report / "metrics.csv")
    plot_databases(illustrative_scans(), output)
    plot_training(metrics, output)
    plot_occlusion(metrics, test_rows(args.report, "occlusion.csv"), output)
    plot_deletion(test_rows(args.report, "explanations.csv"), output)
    plot_val_test_parity(args.report, output)


if __name__ == "__main__":
    main()
