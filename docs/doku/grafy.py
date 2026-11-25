"""Regenerate paper figures from the aggregate report and an artificial image."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE / "obrazky"
MODELS = {
    "convnext_femto": ("ConvNeXt-Femto", "#256b70", "s"),
    "deit_tiny": ("DeiT-Tiny", "#b94a24", "o"),
    "shvit_s1": ("SHViT-S1", "#55458b", "^"),
}
SEEDS = {"42", "67", "69"}


def read_report(path):
    with path.open(encoding="utf-8", newline="") as source:
        return [
            row for row in csv.DictReader(source)
            if row["split"] == "test" and row["database"] == "macro"
            and row["protocol"] == "closed" and row["selector_mode"] == "none"
            and row["input_size"] == "224" and row["embedding_dim"] == "256"
        ]


def seed_values(rows, column):
    by_seed = {row["seed"]: 100 * float(row[column]) for row in rows}
    if len(rows) != len(SEEDS) or set(by_seed) != SEEDS:
        raise ValueError(f"Expected one {column} row for each formal seed")
    return [by_seed[seed] for seed in sorted(SEEDS)]


def prettify(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.24, linewidth=0.6)
    axis.set_axisbelow(True)


def plot_data(metrics):
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.0), sharey=True)
    for axis, (model, (name, color, marker)) in zip(axes, MODELS.items()):
        for initialization, linestyle in (("imagenet", "-"), ("scratch", "--")):
            fractions = (25, 50, 100)
            groups = [
                seed_values(
                    [row for row in metrics if row["model"] == model
                     and row["initialization"] == initialization
                     and float(row["data_fraction"]) == fraction / 100],
                    "rank1",
                ) for fraction in fractions
            ]
            axis.plot(fractions, [mean(group) for group in groups], linestyle,
                      marker=marker, color=color, linewidth=1.6)
            for fraction, values in zip(fractions, groups):
                axis.scatter([fraction - 1.6, fraction, fraction + 1.6],
                             values, s=7, color=color, alpha=0.38, zorder=4)
        prettify(axis)
        axis.set(title=name, xticks=fractions, ylim=(35, 102), xlim=(17, 108))
    axes[0].set_ylabel("Rank‑1 [%]")
    figure.supxlabel("Share of training subjects [%]", y=0.145, fontsize=9)
    figure.legend(
        [Line2D([], [], color=".25"), Line2D([], [], color=".25", linestyle="--")],
        ["ImageNet", "From scratch"], loc="lower center", bbox_to_anchor=(0.5, -0.02),
        ncol=2, frameon=False,
    )
    figure.subplots_adjust(left=0.075, right=0.99, top=0.84, bottom=0.32, wspace=0.19)
    figure.savefig(OUTPUT / "predtrenovanie.pdf")
    plt.close(figure)


def plot_occlusion(rows):
    percentages = (0, 10, 25, 40, 60)
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.15), sharey=True)
    for axis, kind, title in zip(axes, ("block", "scattered"), ("Single block", "Five scattered rectangles")):
        for model, (name, color, marker) in MODELS.items():
            means = [0.0] + [
                mean(seed_values(
                    [row for row in rows if row["model"] == model and row["initialization"] == "imagenet"
                     and row["type"] == kind and int(row["percent"]) == percent
                     and float(row["data_fraction"]) == 1.0], "rank1_delta_vs_clean"
                )) for percent in percentages[1:]
            ]
            axis.plot(percentages, means, marker=marker, color=color, label=name, linewidth=1.6)
        prettify(axis)
        axis.set(title=title, xticks=percentages, ylim=(-100, 4), xlim=(-2, 62))
    axes[0].set_ylabel("Rank-1 change [pp]")
    figure.supxlabel("Occluded probe content [%]", y=0.14, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False)
    figure.subplots_adjust(left=0.088, right=0.985, top=0.84, bottom=0.31, wspace=0.18)
    figure.savefig(OUTPUT / "okluzia.pdf")
    plt.close(figure)


def synthetic_sample():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    width, height = 320, 128
    y, x = np.mgrid[:height, :width]
    center = 65 + 4 * np.sin(x / 62)
    body = np.exp(-(((y - center) / (39 - 6 * x / width)) ** 4 + ((x - 151) / 156) ** 8))
    veins = Image.new("L", (width, height))
    draw = ImageDraw.Draw(veins)
    for points, thickness in [
        ([(10, 67), (49, 58), (88, 68), (124, 60), (163, 66), (213, 55), (245, 59), (277, 52), (307, 56)], 4),
        ([(48, 58), (73, 44), (108, 36), (137, 40), (162, 33)], 2),
        ([(88, 68), (115, 83), (151, 85), (176, 94), (213, 89), (238, 78), (273, 75)], 3),
        ([(163, 66), (184, 50), (221, 39), (259, 42), (293, 38)], 2),
        ([(213, 55), (230, 68), (249, 71), (276, 85), (300, 79)], 2),
    ]:
        draw.line(points, fill=150, width=thickness, joint="curve")
    dark = np.asarray(veins.filter(ImageFilter.GaussianBlur(1.15)), dtype=float)
    rng = np.random.default_rng(42)
    pixels = 40 + (149 + 16 * np.cos(x / 53) - dark) * body + rng.normal(0, 2.3, (height, width))
    return Image.fromarray(np.clip(pixels, 0, 255).astype("uint8"))


def plot_maps():
    import os
    from tempfile import TemporaryDirectory

    import numpy as np
    import torch

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(ROOT))
    from src.config import load_config
    from src.explain import attention_maps, save_overlay
    from src.models import build_model
    from src.preprocessing import prepare_image
    from PIL import Image

    torch.manual_seed(42)
    torch.set_num_threads(2)
    image = synthetic_sample()
    figure, axes = plt.subplots(3, 1, figsize=(3.48, 3.0))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Synthetic image", loc="left", fontsize=8.5)
    with TemporaryDirectory() as temporary:
        sample = Path(temporary) / "synthetic.png"
        image.save(sample)
        for axis, name, title in zip(axes[1:], ("deit_tiny", "shvit_s1"), ("DeiT: CLS rollout", "SHViT: incoming attention")):
            config = load_config(ROOT / "configs/experiments" / f"{name}.yaml")
            model = build_model(config["model"], preprocessing=config["preprocessing"]).eval()
            tensor, mask, geometry = prepare_image(image, model.preprocessing)
            _, maps, _ = attention_maps(model, tensor[None], content_masks=mask[None])
            if not torch.isfinite(maps).all() or maps.amax() <= maps.amin():
                raise ValueError(f"Invalid attention map for {name}")
            output = Path(temporary) / f"{name}.png"
            save_overlay(sample, maps[0], mask, geometry, output)
            with Image.open(output) as overlay:
                axis.imshow(np.asarray(overlay))
            axis.set_title(title, loc="left", fontsize=8.5)
    for axis in axes:
        axis.set_axis_off()
    figure.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, hspace=0.44)
    figure.savefig(OUTPUT / "mapy-pozornosti.pdf", dpi=240)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "runs/final-2026-11-25/report")
    parser.add_argument("--maps", action="store_true", help="also run the two pinned ImageNet models from the local HF cache")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    plot_data(read_report(args.report / "metrics.csv"))
    plot_occlusion(read_report(args.report / "occlusion.csv"))
    if args.maps:
        plot_maps()


if __name__ == "__main__":
    main()
