"""Generate high-resolution, poster-styled charts for the A1 project poster.

Reads the final-test CSVs from runs/finalne-vysledky/report/ and crops the
synthetic attention map visualization from docs/doku/obrazky/mapy-pozornosti.pdf
so every figure matches the poster color palette and typography.
"""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

POSTER_DIR = Path(__file__).resolve().parent
ROOT = POSTER_DIR.parent
REPORT_DIR = ROOT / "runs/finalne-vysledky/report"
FIG_DIR = POSTER_DIR / "figures"

# Cohesive poster palette matching letacek.tex
NAVY = "#0F2942"
TEAL = "#1F6F78"
TERRA = "#C44D29"
INDIGO = "#5B4B9A"
SLATE = "#4A5A6A"
LIGHT_GRID = "#D8E0EA"

MODELS = [
    ("convnext_femto", "ConvNeXt-Femto", TEAL, "s"),
    ("deit_tiny", "DeiT-Tiny", TERRA, "o"),
    ("shvit_s1", "SHViT-S1", INDIGO, "^"),
]
SEEDS = ("42", "67", "69")


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
        "font.size": 12.5,
        "axes.titlesize": 13.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 12.5,
        "axes.labelcolor": NAVY,
        "axes.edgecolor": "#B8C4D0",
        "axes.linewidth": 1.0,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 11.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def read_filtered(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return [
            r for r in csv.DictReader(f)
            if r["split"] == "test"
            and r["database"] == "macro"
            and r["protocol"] == "closed"
            and r["selector_mode"] == "none"
            and r["input_size"] == "224"
            and r["embedding_dim"] == "256"
        ]


def seed_vals(rows: list[dict[str, str]], col: str) -> list[float]:
    by_seed = {r["seed"]: 100.0 * float(r[col]) for r in rows}
    if set(by_seed) != set(SEEDS):
        raise ValueError(f"Expected seeds {SEEDS}, got {set(by_seed)}")
    return [by_seed[s] for s in SEEDS]


def clean_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.9, linestyle="-", alpha=0.85)
    ax.set_axisbelow(True)


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def plot_pretraining_datasize(metrics: list[dict[str, str]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.55), sharey=True)
    fractions = (25, 50, 100)

    for ax, (model_key, label, color, marker) in zip(axes, MODELS):
        for init, ls, lw, ms in (("imagenet", "-", 2.6, 7.5), ("scratch", "--", 2.2, 6.5)):
            groups = [
                seed_vals(
                    [r for r in metrics
                     if r["model"] == model_key
                     and r["initialization"] == init
                     and float(r["data_fraction"]) == frac / 100.0],
                    "rank1",
                )
                for frac in fractions
            ]
            means = [mean(g) for g in groups]
            ax.plot(fractions, means, linestyle=ls, marker=marker, color=color,
                    linewidth=lw, markersize=ms, zorder=3)
            for frac, vals in zip(fractions, groups):
                ax.scatter([frac - 2.2, frac, frac + 2.2], vals,
                           s=22, color=color, alpha=0.32, edgecolors="none", zorder=2)

            # Direct endpoint labels at 100%
            end_val = means[-1]
            y_off = 3.2 if (model_key != "shvit_s1" and init == "imagenet") or (model_key == "shvit_s1" and init == "scratch") else -6.8
            if model_key == "deit_tiny" and init == "scratch":
                y_off = 4.2
            ax.annotate(
                f"{end_val:.1f}%",
                xy=(100, end_val),
                xytext=(0, y_off),
                textcoords="offset points",
                ha="center",
                va="bottom" if y_off > 0 else "top",
                fontsize=10.5,
                fontweight="bold",
                color=color,
            )

        clean_axis(ax)
        ax.set_title(label, color=color, pad=10)
        ax.set_xticks(fractions)
        ax.set_xticklabels(["25%", "50%", "100%"])
        ax.set_xlim(14, 112)
        ax.set_ylim(34, 106)
        ax.set_yticks([40, 60, 80, 100])

    axes[0].set_ylabel("Final-Test Rank-1 [%]", fontweight="bold")
    fig.supxlabel("Share of Training Subjects", y=0.05, fontsize=12.5, fontweight="bold", color=NAVY)
    fig.legend(
        [
            Line2D([], [], color=NAVY, lw=2.8, ls="-"),
            Line2D([], [], color=NAVY, lw=2.5, ls="--"),
        ],
        ["ImageNet Pretrained", "Trained From Scratch (dots = 3 seeds)"],
        loc="upper center",
        bbox_to_anchor=(0.52, 1.07),
        ncol=2,
        handlelength=3.0,
        frameon=False,
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.20, wspace=0.14)
    save_both(fig, "pretraining_datasize")


def plot_occlusion(occ: list[dict[str, str]], metrics: list[dict[str, str]]) -> None:
    percentages = (0, 10, 25, 40, 60)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.95), sharey=True)

    clean_r1 = {}
    for model_key, *_ in MODELS:
        clean_r1[model_key] = mean(seed_vals(
            [r for r in metrics
             if r["model"] == model_key
             and r["initialization"] == "imagenet"
             and float(r["data_fraction"]) == 1.0],
            "rank1",
        ))

    for ax, kind, title in zip(axes, ("block", "scattered"), ("Single Contiguous Block", "Five Scattered Rectangles")):
        # Subtle highlight band around 25% occlusion
        ax.axvspan(21.5, 28.5, color="#FDF3EE", alpha=0.9, zorder=0)
        ax.axvline(25, color=TERRA, linestyle=":", linewidth=1.2, alpha=0.6, zorder=1)

        for model_key, label, color, marker in MODELS:
            vals = [clean_r1[model_key]] + [
                mean(seed_vals(
                    [r for r in occ
                     if r["model"] == model_key
                     and r["initialization"] == "imagenet"
                     and r["type"] == kind
                     and int(r["percent"]) == p
                     and float(r["data_fraction"]) == 1.0],
                    "rank1_mean",
                ))
                for p in percentages[1:]
            ]
            ax.plot(percentages, vals, marker=marker, color=color, label=label,
                    linewidth=2.6, markersize=7.5, zorder=3)

            # Callout at 25% for DeiT and ConvNeXt (clean open-space placement)
            pill = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.88)
            if model_key == "deit_tiny":
                ax.annotate(
                    f"DeiT {vals[2]:.1f}%",
                    xy=(25, vals[2]),
                    xytext=(32.5, vals[2] + 15.0),
                    fontsize=10.8, fontweight="bold", color=TERRA, bbox=pill,
                    arrowprops=dict(arrowstyle="->", color=TERRA, lw=1.4),
                    zorder=5,
                )
            elif model_key == "convnext_femto":
                xy_txt = (2.0, 22.0) if kind == "block" else (2.5, 14.0)
                ax.annotate(
                    f"CNN {vals[2]:.1f}%",
                    xy=(25, vals[2]),
                    xytext=xy_txt,
                    fontsize=10.8, fontweight="bold", color=TEAL, bbox=pill,
                    arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4),
                    zorder=5,
                )

        clean_axis(ax)
        ax.set_title(title, color=NAVY, pad=10)
        ax.set_xticks(percentages)
        ax.set_xticklabels([f"{p}%" for p in percentages])
        ax.set_xlim(-3, 64)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 20, 40, 60, 80, 100])

    axes[0].set_ylabel("Absolute Rank-1 [%]", fontweight="bold")
    fig.supxlabel("Occluded Probe Content (Zero-Filled After Normalization)",
                  y=0.03, fontsize=12.2, fontweight="bold", color=NAVY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.06),
               ncol=3, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.85, bottom=0.18, wspace=0.12)
    save_both(fig, "occlusion_robustness")


def plot_deletion_test() -> None:
    """Plot final-test 20% zero-fill deletion verification (Table 4 of paper)."""
    models = ["DeiT-Tiny\n(CLS Rollout)", "ConvNeXt-Femto\n(Grad × Input)", "SHViT-S1\n(Incoming Attn)"]
    high = [29.75, 45.05, 52.91]
    rand = [4.89, 35.99, 61.15]
    low = [2.03, 8.20, 17.59]

    x = np.arange(len(models))
    w = 0.25

    fig, ax = plt.subplots(figsize=(6.0, 3.65))
    b1 = ax.bar(x - w, high, w, label="Top 20% (Most Important)", color=TERRA, edgecolor="none", zorder=3)
    b2 = ax.bar(x, rand, w, label="Random 20% (5-Run Mean)", color="#8C9BAB", edgecolor="none", zorder=3)
    b3 = ax.bar(x + w, low, w, label="Bottom 20% (Least Important)", color=TEAL, edgecolor="none", zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h + 1e-9:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=NAVY,
            )

    clean_axis(ax)
    ax.set_ylabel("Rank-1 Drop [pp]", fontweight="bold")
    ax.set_title("20% Region Deletion Test (Zero Fill)", color=NAVY, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11.0, fontweight="bold", color=NAVY)
    ax.set_ylim(0, 74)
    ax.set_yticks([0, 20, 40, 60])
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRID, fontsize=10.0)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.18)
    save_both(fig, "deletion_test")


def prepare_attention_figure() -> None:
    """Render docs/doku/obrazky/mapy-pozornosti.pdf at crisp 300 DPI and trim whitespace."""
    src_pdf = ROOT / "docs/doku/obrazky/mapy-pozornosti.pdf"
    raw_stem = FIG_DIR / "attention_maps_300"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(src_pdf), str(raw_stem)],
        check=True,
    )
    img = Image.open(raw_stem.with_suffix(".png")).convert("RGB")
    arr = np.asarray(img)
    mask = (arr < 250).any(axis=2)
    ys, xs = np.where(mask)
    pad = 12
    cropped = img.crop((
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(img.width, int(xs.max()) + pad),
        min(img.height, int(ys.max()) + pad),
    ))
    out_path = FIG_DIR / "attention_maps.png"
    cropped.save(out_path, dpi=(300, 300))
    # Clean temporary files
    for tmp in (raw_stem.with_suffix(".png"), FIG_DIR / "attention_maps_raw.png"):
        if tmp.exists():
            tmp.unlink()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    metrics = read_filtered(REPORT_DIR / "metrics.csv")
    occ = read_filtered(REPORT_DIR / "occlusion.csv")
    plot_pretraining_datasize(metrics)
    plot_occlusion(occ, metrics)
    plot_deletion_test()
    prepare_attention_figure()
    print("Generated poster figures in", FIG_DIR)


if __name__ == "__main__":
    main()
