"""Regenerate paper figures from the aggregate report and validation samples."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "docs" else HERE.parents[1]
OUTPUT = HERE / "obrazky"
MODELS = {
    "convnext_femto": ("ConvNeXt-Femto", "#256b70", "s"),
    "deit_tiny": ("DeiT-Tiny", "#b94a24", "o"),
    "shvit_s1": ("SHViT-S1", "#55458b", "^"),
}
SEEDS = {"42", "67", "69"}

SAMPLE_PATHS = {
    "finger_vein_database": "val/finger_vein_database__4__left_index/raw__unspecified__dbe4199ad7e3b92bcf33.bmp",
    "mmcbnu": "val/mmcbnu__4__L_Middle/ROIs__unspecified__cf99897b1a9697a6e3f5.bmp",
    "fv_usm": "val/fv_usm__23__1/extractedvein__1st_session__93cb8db22418c7f3baa0.jpg",
    "thu": "val/thu__178__unspecified/FV2__Test__f266368f2b19fe8a7377.bmp",
}

BASELINE_STUDY_CKPTS = (
    ROOT / "runs/metacentrum-2026-11-24/attention-is-all-you-face-study.SJzjaE/runs/studies/finger-vein/runs"
)
BASELINE_MAP_CKPTS = {
    "deit_tiny": BASELINE_STUDY_CKPTS / "deit_tiny-d7c6e6a08c811cd8/best.pt",
    "shvit_s1": BASELINE_STUDY_CKPTS / "shvit_s1-d5739b25323b4bdc/best.pt",
    "convnext_femto": BASELINE_STUDY_CKPTS / "convnext_femto-1b641f8c2a657ae1/best.pt",
}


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
    fractions = (25, 50, 100)
    lower_limit = min(55, min(100 * float(row["rank1"]) for row in metrics) - 3)
    for axis, (model, (name, color, marker)) in zip(axes, MODELS.items()):
        series = [(model, "imagenet", "-", color, marker),
                  (model, "scratch", "--", color, marker)]
        if model == "convnext_femto":
            series.append(("convnext_matched", "scratch", ":", ".35", "D"))
        for model_key, initialization, linestyle, curve_color, curve_marker in series:
            groups = [
                seed_values(
                    [row for row in metrics if row["model"] == model_key
                     and row["initialization"] == initialization
                     and float(row["data_fraction"]) == fraction / 100],
                    "rank1",
                ) for fraction in fractions
            ]
            axis.plot(fractions, [mean(group) for group in groups], linestyle,
                      marker=curve_marker, color=curve_color, linewidth=1.6)
            for fraction, values in zip(fractions, groups):
                axis.scatter([fraction - 1.6, fraction, fraction + 1.6],
                             values, s=7, color=curve_color, alpha=0.38, zorder=4)
        prettify(axis)
        axis.set(title=name, xticks=fractions, ylim=(lower_limit, 102), xlim=(17, 108))
    axes[0].set_ylabel("Rank-1 [%]")
    figure.supxlabel("Share of training subjects [%]", y=0.145, fontsize=9)
    figure.legend(
        [Line2D([], [], color=".25", linestyle=style) for style in ("-", "--", ":")],
        ["Fine-tuned (FT)", "From scratch", "ConvNeXt-Matched (scratch)"],
        loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False,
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


def _tensor_to_display(tensor, preprocessing):
    mean_v = np.asarray(preprocessing["mean"], dtype=np.float32)[:, None, None]
    std_v = np.asarray(preprocessing["std"], dtype=np.float32)[:, None, None]
    img = tensor.detach().cpu().numpy() * std_v + mean_v
    return np.clip(img.mean(axis=0), 0.0, 1.0)


def plot_dataset_roi(data_root: Path):
    """Illustrate all four raw datasets, ROI extraction (Fix 1 vs Fix 2), and horizontal letterboxing."""
    from PIL import Image

    sys.path.insert(0, str(ROOT))
    from src.config import load_config
    from src.lee_mask import lee_deskewed_roi
    from src.preprocessing import prepare_image, resolve_preprocessing
    from src.roi_table import image_roi_key

    figure, axes = plt.subplots(2, 4, figsize=(7.2, 3.1))

    # Row 1: Original samples across all 4 databases
    row1_specs = [
        ("finger_vein_database", "SDUMLA-HMT\n(raw, 320x240)"),
        ("mmcbnu", "MMCBNU-6000\n(ROIs, 128x60)"),
        ("fv_usm", "FV-USM\n(extractedvein, 100x300)"),
        ("thu", "THU-FVFDT\n(FV2, 100x200)"),
    ]
    for axis, (db, title) in zip(axes[0], row1_specs):
        with Image.open(data_root / SAMPLE_PATHS[db]) as img:
            gray = img.convert("L")
            axis.imshow(np.asarray(gray), cmap="gray", vmin=0, vmax=255)
        axis.set_title(title, fontsize=7.6, pad=3)
        axis.set_xticks([])
        axis.set_yticks([])

    # Row 2: Standardization steps on SDUMLA-HMT raw + final letterboxed input
    raw_path = data_root / SAMPLE_PATHS["finger_vein_database"]
    with Image.open(raw_path) as img:
        raw_gray = img.convert("L")

    # Panel (1, 0): Raw SDUMLA-HMT with Fix 1 deskewed LeeMask crop outline
    crop_f1, angle_f1, _ = lee_deskewed_roi(np.asarray(raw_gray))
    deskewed_f1 = raw_gray.rotate(angle_f1, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=0)
    axes[1, 0].imshow(np.asarray(deskewed_f1), cmap="gray", vmin=0, vmax=255)
    x0, y0, x1, y1 = crop_f1
    axes[1, 0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#e05a2b", linewidth=1.3))
    axes[1, 0].set_title(f"SDUMLA-HMT deskewed\n({angle_f1:+.1f} deg) + ROI box", fontsize=7.5, pad=3)

    # Panel (1, 1): Fix 1 Deskewed LeeMask crop
    roi_f1 = deskewed_f1.crop(crop_f1)
    axes[1, 1].imshow(np.asarray(roi_f1), cmap="gray", vmin=0, vmax=255)
    axes[1, 1].set_title(f"Fix 1: Deskewed LeeMask\n({roi_f1.width}x{roi_f1.height} px)", fontsize=7.5, pad=3)

    # Panel (1, 2): Fix 2 SlimSAM crop (fallback to repo ROI table if needed)
    sam_table_path = ROOT / "runs/rtx6000-scratch-roi/finger_vein_roi_table.json"
    if not sam_table_path.is_file():
        sam_table_path = ROOT / "configs/preprocessing/finger_vein_roi_table.json"
    sam_entries = json.loads(sam_table_path.read_text(encoding="utf-8"))["entries"]
    ent = sam_entries[image_roi_key(raw_gray)]
    deskewed_f2 = raw_gray.rotate(float(ent["angle_degrees"]), resample=Image.Resampling.BICUBIC, expand=False, fillcolor=0)
    roi_f2 = deskewed_f2.crop(ent["crop_ltrb"])
    axes[1, 2].imshow(np.asarray(roi_f2), cmap="gray", vmin=0, vmax=255)
    axes[1, 2].set_title(f"Fix 2: SlimSAM ROI\n({roi_f2.width}x{roi_f2.height} px)", fontsize=7.5, pad=3)

    # Panel (1, 3): Final 224x224 horizontal letterboxed tensor (FV-USM rotated 90 deg CCW)
    cfg = load_config(ROOT / "configs/experiments/deit_tiny.yaml")
    prep = resolve_preprocessing(cfg["model"], cfg["preprocessing"])
    with Image.open(data_root / SAMPLE_PATHS["fv_usm"]) as fv_img:
        tensor, mask, geom = prepare_image(fv_img, prep, view="extractedvein")
    disp = _tensor_to_display(tensor, prep)
    # Show letterbox padding distinctly as dark slate vs content
    canvas = np.where(mask[0].numpy(), disp, 0.14)
    axes[1, 3].imshow(canvas, cmap="gray", vmin=0, vmax=1)
    left, top, _, _ = geom["padding_ltrb"]
    rw, rh = geom["resized_size"]
    axes[1, 3].add_patch(Rectangle((left, top), rw, rh, fill=False, edgecolor="#256b70", linestyle="--", linewidth=1.1))
    axes[1, 3].set_title("FV-USM horizontal\n224x224 letterbox + mask", fontsize=7.5, pad=3)

    for axis in axes[1]:
        axis.set_xticks([])
        axis.set_yticks([])

    figure.subplots_adjust(left=0.015, right=0.985, top=0.88, bottom=0.02, wspace=0.14, hspace=0.38)
    figure.savefig(OUTPUT / "dataset-roi.pdf", dpi=240)
    plt.close(figure)


def synthetic_sample():
    """Draw the synthetic probe used in the occlusion illustration."""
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


def plot_validation_attention(probe_path: Path, checkpoints: list[Path], output: Path):
    """Render attention from the final models on one held-out validation ROI."""
    from PIL import Image
    import torch

    sys.path.insert(0, str(ROOT))
    from src.checkpoints import load_model
    from src.explain import attention_maps, save_overlay
    from src.preprocessing import prepare_image

    with Image.open(probe_path) as image:
        probe = image.convert("L")
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 1.25))
    axes[0].imshow(np.asarray(probe), cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("MMCBNU validation probe", loc="left", fontsize=8.5, pad=4)

    models = [
        ("deit_tiny", "DeiT-Tiny · CLS rollout"),
        ("shvit_s1", "SHViT-S1 · incoming attention"),
    ]
    with TemporaryDirectory() as temporary:
        for axis, (name, title), checkpoint in zip(axes[1:], models, checkpoints, strict=True):
            model, _ = load_model(checkpoint, device="cpu")
            if model.model_name != name:
                raise ValueError(f"Expected a {name} checkpoint, got {model.model_name}: {checkpoint}")
            tensor, mask, geometry = prepare_image(probe, model.preprocessing, view="ROIs")
            _, maps, _ = attention_maps(model, tensor[None], content_masks=mask[None])
            if not torch.isfinite(maps).all() or maps.amax() <= maps.amin():
                raise ValueError(f"Invalid attention map for {name}")
            overlay_path = Path(temporary) / f"{name}.png"
            save_overlay(probe_path, maps[0], mask, geometry, overlay_path)
            with Image.open(overlay_path) as overlay:
                axis.imshow(np.asarray(overlay))
            axis.set_title(title, loc="left", fontsize=8.5, pad=4)

    for axis in axes:
        axis.set_axis_off()
    figure.subplots_adjust(left=0.008, right=0.992, bottom=0.05, top=0.80, wspace=0.075)
    figure.savefig(output, dpi=188)
    plt.close(figure)


def plot_occlusion_examples(image, output: Path):
    """Show clean vs block and scattered occlusion applied strictly inside the content mask."""
    sys.path.insert(0, str(ROOT))
    from src.config import load_config
    from src.occlusion import RectangleOcclusion
    from src.preprocessing import prepare_image, resolve_preprocessing

    cfg = load_config(ROOT / "configs/experiments/deit_tiny.yaml")
    prep = resolve_preprocessing(cfg["model"], cfg["preprocessing"])
    clean_tensor, mask, geom = prepare_image(image, prep, view="ROIs")

    left, top, _, _ = geom["padding_ltrb"]
    rw, rh = geom["resized_size"]

    specs = [
        ("Clean probe\n(0% occluded)", None),
        ("Single block\n(25% of content)", RectangleOcclusion(25.0, 1, seed=42)),
        ("Five scattered\n(25% of content)", RectangleOcclusion(25.0, 5, seed=42)),
        ("Single block\n(40% of content)", RectangleOcclusion(40.0, 1, seed=42)),
    ]

    figure, axes = plt.subplots(1, 4, figsize=(7.2, 1.95))
    for axis, (title, occ) in zip(axes, specs):
        t = clean_tensor.clone()
        if occ is not None:
            occ.apply(t, mask, geom, "paper-occlusion-demo", placement=0)
            occluded = (t.abs().sum(dim=0) == 0) & mask[0]
        else:
            occluded = np.zeros(mask[0].shape, dtype=bool)
        disp = _tensor_to_display(t, prep)
        rgb = np.stack([disp, disp, disp], axis=-1)
        # Distinguish letterbox padding (dark slate) from zeroed occlusion (warm muted tint)
        pad = ~mask[0].numpy()
        rgb[pad] = np.array([0.13, 0.16, 0.20])
        occ_np = occluded.numpy() if hasattr(occluded, "numpy") else occluded
        rgb[occ_np] = np.array([0.82, 0.36, 0.20])
        axis.imshow(rgb)
        axis.add_patch(Rectangle((left, top), rw, rh, fill=False, edgecolor="#4ba3a8", linestyle="--", linewidth=0.9))
        axis.set_title(title, fontsize=7.8, pad=3)
        axis.set_xticks([])
        axis.set_yticks([])

    figure.subplots_adjust(left=0.015, right=0.985, top=0.81, bottom=0.03, wspace=0.10)
    figure.savefig(output, dpi=240)
    plt.close(figure)


def plot_maps(data_root: Path):
    """Reproduce the illustrative overlays from the original 78-run study."""
    missing = [name for name, checkpoint in BASELINE_MAP_CKPTS.items() if not checkpoint.is_file()]
    if missing:
        raise FileNotFoundError(f"Restore the original map checkpoints for {', '.join(missing)} under {BASELINE_STUDY_CKPTS}")

    from PIL import Image
    import torch

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(ROOT))
    from src.checkpoints import load_model
    from src.explain import attention_maps, save_overlay, score_maps
    from src.preprocessing import prepare_image

    torch.manual_seed(42)
    torch.set_num_threads(2)

    # Use a crisp MMCBNU validation finger + a second acquisition of the same finger as gallery target
    probe_path = data_root / SAMPLE_PATHS["mmcbnu"]
    same_finger_dir = probe_path.parent
    gallery_candidates = sorted(p for p in same_finger_dir.glob("*.bmp") if p.name != probe_path.name)
    gallery_path = gallery_candidates[0] if gallery_candidates else probe_path

    with Image.open(probe_path) as probe_img:
        probe_gray = probe_img.convert("L")
    with Image.open(gallery_path) as gal_img:
        gal_gray = gal_img.convert("L")

    figure, axes = plt.subplots(2, 2, figsize=(3.48, 2.25))
    axes[0, 0].imshow(np.asarray(probe_gray), cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("MMCBNU validation probe", loc="left", fontsize=7.8, pad=2.5)

    panel_specs = [
        (axes[0, 1], "deit_tiny", "DeiT-Tiny: CLS rollout", "attention"),
        (axes[1, 0], "shvit_s1", "SHViT-S1: incoming attn.", "attention"),
        (axes[1, 1], "convnext_femto", "ConvNeXt: Grad x Input", "score"),
    ]

    with TemporaryDirectory() as temporary:
        for axis, name, title, mode in panel_specs:
            model, _ = load_model(BASELINE_MAP_CKPTS[name], device="cpu")
            tensor, mask, geom = prepare_image(probe_gray, model.preprocessing, view="ROIs")
            if mode == "attention":
                _, maps, _ = attention_maps(model, tensor[None], content_masks=mask[None])
            else:
                gal_tensor, _, _ = prepare_image(gal_gray, model.preprocessing, view="ROIs")
                with torch.inference_mode():
                    target = model.encode(gal_tensor[None])
                maps = score_maps(model, tensor[None], target, content_masks=mask[None])
                # Gently clip extreme single-pixel gradient spikes at p98 for print readability.
                p98 = torch.quantile(maps.flatten(), 0.98).clamp_min(1e-8)
                maps = maps.clamp(max=p98)
            if not torch.isfinite(maps).all() or maps.amax() <= maps.amin():
                raise ValueError(f"Invalid explanation map for {name}")
            out_png = Path(temporary) / f"{name}.png"
            save_overlay(probe_path, maps[0], mask, geom, out_png)
            with Image.open(out_png) as overlay:
                axis.imshow(np.asarray(overlay))
            axis.set_title(title, loc="left", fontsize=7.8, pad=2.5)

    for axis in axes.ravel():
        axis.set_axis_off()
    figure.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.01, wspace=0.06, hspace=0.28)
    figure.savefig(OUTPUT / "mapy-pozornosti.pdf", dpi=240)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "runs/final-roi-study-2026-11-27/report")
    parser.add_argument("--pretraining-only", action="store_true", help="regenerate only the training-set-size figure")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/prepared")
    parser.add_argument("--maps", action="store_true", help="regenerate the legacy validation-sample overlays")
    parser.add_argument("--examples", action="store_true", help="regenerate dataset/ROI and occlusion example figures")
    parser.add_argument("--synthetic-occlusion", action="store_true", help="render the synthetic occlusion example only")
    parser.add_argument("--attention-checkpoints", nargs=2, type=Path, metavar=("DEIT", "SHVIT"),
                        help="render Figure 4 from the two final best.pt checkpoints and an MMCBNU validation probe")
    parser.add_argument("--all", action="store_true", help="regenerate all figures")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    if args.synthetic_occlusion:
        plot_occlusion_examples(synthetic_sample(), OUTPUT / "occlusion-synthetic.pdf")
        return
    if args.attention_checkpoints:
        plot_validation_attention(args.data_root / SAMPLE_PATHS["mmcbnu"], args.attention_checkpoints,
                                  OUTPUT / "attention-validation.pdf")
        if not args.all:
            return
    plot_data(read_report(args.report / "metrics.csv"))
    if args.pretraining_only:
        return
    plot_occlusion(read_report(args.report / "occlusion.csv"))
    if args.examples or args.all:
        from PIL import Image

        plot_dataset_roi(args.data_root)
        with Image.open(args.data_root / SAMPLE_PATHS["mmcbnu"]) as image:
            plot_occlusion_examples(image, OUTPUT / "okluzia-ukazka.pdf")
    if args.maps or args.all:
        plot_maps(args.data_root)


if __name__ == "__main__":
    main()
