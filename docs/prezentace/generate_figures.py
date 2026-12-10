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
from generate_doc_figures import (
    MODELS,
    SAMPLE_PATHS,
    _tensor_to_display,
    plt,
    prettify,
    read_report,
    seed_values,
    synthetic_sample,
)
from matplotlib.patches import Rectangle
import numpy as np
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


def plot_occlusion_slide(metrics, rows, output):
    """Combined 2x2 occlusion figure: mask examples aligned directly above the matching curves."""
    sys.path.insert(0, str(ROOT))
    from src.config import load_config
    from src.occlusion import RectangleOcclusion
    from src.preprocessing import prepare_image, resolve_preprocessing

    cfg = load_config(ROOT / "configs/experiments/deit_tiny.yaml")
    prep = resolve_preprocessing(cfg["model"], cfg["preprocessing"])
    clean_tensor, mask, geom = prepare_image(synthetic_sample(), prep, view="ROIs")
    left, top, _, _ = geom["padding_ltrb"]
    rw, rh = geom["resized_size"]
    y0 = max(0, top - 12)
    y1 = min(mask.shape[1], top + rh + 12)

    coverage = (10, 25, 40, 60)
    figure, axes = plt.subplots(
        2, 2, figsize=(9.2, 4.45),
        gridspec_kw={"height_ratios": [0.95, 2.15]},
        layout="constrained",
    )

    specs = (
        ("block", "One block (40% example)", RectangleOcclusion(40.0, 1, seed=42)),
        ("scattered", "Five scattered rectangles (40% example)", RectangleOcclusion(40.0, 5, seed=42)),
    )
    for col, (kind, title, occ) in enumerate(specs):
        ax_img = axes[0, col]
        t = clean_tensor.clone()
        occ.apply(t, mask, geom, "paper-occlusion-demo", placement=0)
        occluded = ((t.abs().sum(dim=0) == 0) & mask[0]).numpy()
        disp = _tensor_to_display(t, prep)
        rgb = np.stack([disp, disp, disp], axis=-1)
        rgb[~mask[0].numpy()] = np.array([0.13, 0.16, 0.20])
        rgb[occluded] = np.array([0.82, 0.36, 0.20])
        ax_img.imshow(rgb[y0:y1, :])
        ax_img.add_patch(
            Rectangle((left, top - y0), rw, rh, fill=False,
                      edgecolor="#4ba3a8", linestyle="--", linewidth=1.1)
        )
        ax_img.set_title(title, fontsize=10, pad=5)
        ax_img.set_xticks([])
        ax_img.set_yticks([])

        ax_plot = axes[1, col]
        for model, (name, color, marker) in MODELS.items():
            clean = mean(seed_values([r for r in metrics if r["model"] == model
                                      and r["initialization"] == "imagenet"
                                      and float(r["data_fraction"]) == 1], "rank1"))
            occluded_vals = [
                mean(seed_values([r for r in rows if r["model"] == model and r["type"] == kind
                                  and int(r["percent"]) == percent], "rank1_mean"))
                for percent in coverage
            ]
            ax_plot.plot((0, *coverage), (clean, *occluded_vals),
                         color=color, marker=marker, label=name)
        prettify(ax_plot)
        ax_plot.set(xticks=(0, *coverage), ylim=(0, 103))
        if col == 1:
            ax_plot.set_yticklabels([])

    axes[1, 0].set_ylabel("Closed-set Rank-1 [%]")
    figure.supxlabel("Probe content occluded [%]")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=10)
    figure.savefig(output / "occlusion-slide.pdf", dpi=220)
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


def load_macro_summary(report, name, protocol, target_fmr=None):
    rows = {}
    with (report / name).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if (row["split"] != "test" or row["database"] != "macro"
                    or row["protocol"] != protocol or row["selector_mode"] != "none"):
                continue
            if target_fmr is not None and abs(float(row["target_fmr"]) - target_fmr) > 1e-9:
                continue
            key = (row["model"], row["initialization"], float(row["data_fraction"]),
                   row["input_size"], row["embedding_dim"])
            rows[key] = row
    return rows


def plot_tokenization_width(report, output):
    closed = load_macro_summary(report, "summary.csv", "closed")
    strict = load_macro_summary(report, "operating-points-summary.csv", "closed", target_fmr=0.001)

    figure, (ax_tok, ax_dim) = plt.subplots(
        1, 2, figsize=(9.4, 3.45), gridspec_kw={"width_ratios": [1.35, 1.0]}, layout="constrained"
    )

    # Left panel: Resolution (224 vs 288 px) and patch size (16x16 vs 8x8)
    tok_items = [
        ("convnext_femto", "224", "ConvNeXt · 224 px", "#256b70", 0.92, None),
        ("convnext_femto", "288", "ConvNeXt · 288 px", "#256b70", 0.55, None),
        ("shvit_s1", "224", "SHViT-S1 · 224 px", "#55458b", 0.92, None),
        ("shvit_s1", "288", "SHViT-S1 · 288 px", "#55458b", 0.55, "+1.4 pp"),
        ("deit_tiny", "224", "DeiT · 224 px (16×16)", "#b94a24", 0.92, None),
        ("deit_tiny", "288", "DeiT · 288 px (16×16)", "#b94a24", 0.55, None),
        ("deit_patch8", "224", "DeiT · 224 px (8×8)", "#b94a24", 0.32, "−11.4 pp"),
    ]
    y_pos = list(range(len(tok_items)))[::-1]
    vals = [100 * float(closed[(m, "imagenet", 1.0, px, "256")]["rank1_mean"]) for m, px, *_ in tok_items]
    for y, (m, px, label, color, alpha, note), val in zip(y_pos, tok_items, vals):
        hatch = "///" if m == "deit_patch8" else None
        ax_tok.barh(y, val, height=0.62, color=color, alpha=alpha,
                    edgecolor=color if hatch else "none", hatch=hatch)
        text = f"{val:.1f}%" + (f" ({note})" if note else "")
        weight = "bold" if note else "normal"
        ax_tok.text(val + 0.4, y, text, va="center", ha="left", fontsize=8.5, fontweight=weight)

    ax_tok.spines[["top", "right"]].set_visible(False)
    ax_tok.grid(axis="x", alpha=0.24, linewidth=0.6)
    ax_tok.set_axisbelow(True)
    ax_tok.set(
        title="Input tokenization (d = 256)",
        yticks=y_pos,
        yticklabels=[item[2] for item in tok_items],
        xlabel="Closed-set Rank-1 [%]",
        xlim=(78, 106.0),
    )

    # Right panel: Embedding width on DeiT-Tiny (224 px)
    dims = ("128", "256", "512")
    rank1s = [100 * float(closed[("deit_tiny", "imagenet", 1.0, "224", d)]["rank1_mean"]) for d in dims]
    fnmrs = [100 * float(strict[("deit_tiny", "imagenet", 1.0, "224", d)]["fnmr_mean"]) for d in dims]
    alphas = (0.48, 0.72, 0.96)
    bars = ax_dim.bar(range(len(dims)), rank1s, width=0.56, color="#b94a24")
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)
    for idx, r1 in enumerate(rank1s):
        ax_dim.text(idx, r1 + 0.16, f"{r1:.2f}%", ha="center", va="bottom",
                    fontsize=9, fontweight="bold" if idx == 2 else "normal")

    prettify(ax_dim)
    ax_dim.set(
        title="Embedding width (DeiT, 224 px)",
        xticks=range(len(dims)),
        xticklabels=[f"d = {d}\nFNMR {fnmr:.1f}%" for d, fnmr in zip(dims, fnmrs)],
        ylabel="Closed-set Rank-1 [%]",
        ylim=(92, 99.0),
    )
    ax_dim.set_xlabel("Width & strict FNMR (@ 0.1% FMR)", fontsize=8.5)

    figure.savefig(output / "tokenization-width.pdf")
    plt.close(figure)


def plot_open_set_operating(report, output):
    """100%-stacked horizontal bars comparing ConvNeXt and DeiT (d=512) at 1% vs 0.1% val FMR."""
    primary = load_macro_summary(report, "summary.csv", "open")
    strict = load_macro_summary(report, "operating-points-summary.csv", "open", target_fmr=0.001)
    k_cnx = ("convnext_femto", "imagenet", 1.0, "224", "256")
    k_deit = ("deit_tiny", "imagenet", 1.0, "224", "512")

    figure, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(9.4, 3.65), sharex=True, layout="constrained")

    def draw_panel(ax, title, table, highlight_danger=False):
        cnx_dir = 100 * float(table[k_cnx]["dir_mean"])
        deit_dir = 100 * float(table[k_deit]["dir_mean"])
        cnx_fpir = 100 * float(table[k_cnx]["fpir_mean"])
        deit_fpir = 100 * float(table[k_deit]["fpir_mean"])

        # Grouped y positions: top pair = Registered users, bottom pair = Strangers
        ys = [2.75, 2.05, 0.95, 0.25]
        h = 0.52

        # Registered users (DIR) — teal for ConvNeXt, orange for DeiT
        for y, val, color, name in (
            (ys[0], cnx_dir, "#256b70", "ConvNeXt"),
            (ys[1], deit_dir, "#b94a24", "DeiT (d=512)"),
        ):
            ax.barh(y, val, height=h, color=color)
            ax.barh(y, 100 - val, left=val, height=h, color="#e6ebf0")
            ax.text(val / 2, y, f"{val:.1f}% identified",
                    ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")

        # Strangers (FPIR) — blocked grey + accepted red
        danger_cnx = "#b83227" if highlight_danger else "#d46a4c"
        danger_deit = "#c93b2b" if highlight_danger else "#d46a4c"
        for y, val, dcolor in ((ys[2], cnx_fpir, danger_cnx), (ys[3], deit_fpir, danger_deit)):
            rej = 100 - val
            ax.barh(y, rej, height=h, color="#cfd8e3")
            ax.barh(y, val, left=rej, height=h, color=dcolor)
            ax.text(rej / 2, y, f"{rej:.1f}% blocked",
                    ha="center", va="center", color=".2", fontsize=8.5, fontweight="bold")
            if val >= 15:
                ax.text(rej + val / 2, y, f"{val:.1f}% in",
                        ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
            else:
                ax.text(101.2, y, f"{val:.1f}% accepted",
                        ha="left", va="center", color="#b94a24", fontsize=8.5, fontweight="bold")

        # Group labels on the far left
        ax.text(-19.5, 2.40, "Registered\nusers (DIR)", ha="right", va="center",
                fontsize=8.6, fontweight="bold", color=".2")
        ax.text(-19.5, 0.60, "Strangers\n(FPIR)", ha="right", va="center",
                fontsize=8.6, fontweight="bold", color="#a62c22" if highlight_danger else ".2")
        ax.axhline(1.50, color=".88", lw=0.7, xmin=0.0, xmax=0.82)

        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.set_yticks(ys, ["ConvNeXt", "DeiT (d=512)", "ConvNeXt", "DeiT (d=512)"])
        ax.tick_params(axis="y", length=0, labelsize=8.4)
        ax.set_xlim(0, 122)
        ax.set_ylim(-0.25, 3.25)
        ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", pad=4,
                     color="#b83227" if highlight_danger else "#1f6f8b")

    draw_panel(ax_top, "Loose threshold (1% val FMR) — ~1 in 3 strangers wrongly accepted",
               primary, highlight_danger=True)
    draw_panel(ax_bot, "Strict threshold (0.1% val FMR) — ~10× safer, DeiT leads on users",
               strict, highlight_danger=False)

    ax_top.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_bot.spines["bottom"].set_visible(True)
    ax_bot.set_xticks([0, 25, 50, 75, 100])
    ax_bot.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_bot.set_xlabel("Share of open-set test probes (~60 enrolled fingers, threshold frozen from validation)",
                      fontsize=8.5)

    figure.savefig(output / "open-set-operating.pdf")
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
    plot_tokenization_width(args.report, output)
    plot_open_set_operating(args.report, output)
    plot_occlusion(metrics, test_rows(args.report, "occlusion.csv"), output)
    plot_occlusion_slide(metrics, test_rows(args.report, "occlusion.csv"), output)
    plot_deletion(test_rows(args.report, "explanations.csv"), output)
    plot_val_test_parity(args.report, output)


if __name__ == "__main__":
    main()
