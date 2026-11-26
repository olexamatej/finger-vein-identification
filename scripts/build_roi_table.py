#!/usr/bin/env python3
"""Offline finger segmentation and deskewed inscribed ROI table builder (Fix 2).

Supports two zero-leakage segmentation backends:
  - sam:   Zero-shot Segment Anything (HuggingFace SamModel / Sam2Model) prompted with
           three fixed image-relative points (center foreground + top/bottom background).
  - morph: Zero-dependency adaptive Otsu/quantile foreground segmentation + morphological
           cleanup + centerline deskewing (fast CPU fallback).

Outputs a deterministic JSON lookup table keyed by grayscale pixel SHA-256 so training,
validation, testing, inference, and explainability run 100% offline with zero SAM runtime cost.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lee_mask import lee_deskewed_roi, mask_to_deskewed_roi  # noqa: E402
from src.roi_table import image_roi_key  # noqa: E402


def _otsu_threshold(values: np.ndarray) -> float:
    hist, bin_edges = np.histogram(values, bins=256, range=(0.0, 255.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 127.5
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    sum_total = float((hist * centers).sum())
    sum_bg = np.cumsum(hist * centers)
    valid = (weight_bg > 0) & (weight_fg > 0)
    if not valid.any():
        return float(np.median(values))
    mean_bg = sum_bg[valid] / weight_bg[valid]
    mean_fg = (sum_total - sum_bg[valid]) / weight_fg[valid]
    between = weight_bg[valid] * weight_fg[valid] * (mean_bg - mean_fg) ** 2
    idx = int(np.argmax(between))
    return float(centers[valid][idx])


def segment_morph(gray_image: Image.Image, *, horizontal_trim: float = 0.08) -> np.ndarray:
    """Fast zero-dependency finger foreground segmentation using smoothed Otsu + morphology."""
    pixels = np.asarray(gray_image, dtype=np.float32)
    h, w = pixels.shape
    smoothed = gaussian_filter(pixels, sigma=(2.0, 4.0))
    x_margin = max(0, int(round(w * horizontal_trim)))
    interior = smoothed[:, x_margin:w - x_margin] if w - 2 * x_margin >= 8 else smoothed
    # Compare center band against top/bottom border bands so bright camera rails do not pull Otsu up.
    border_h = max(4, h // 10)
    bg_band = np.concatenate([interior[:border_h, :].ravel(), interior[-border_h:, :].ravel()])
    fg_band = interior[h // 3:max(h // 3 + 1, 2 * h // 3), :].ravel()
    otsu = _otsu_threshold(interior.ravel())
    bg_hi = float(np.percentile(bg_band, 85))
    fg_lo = float(np.percentile(fg_band, 20))
    # Anchor threshold between background and finger interior while respecting Otsu.
    if fg_lo > bg_hi:
        thresh = 0.5 * otsu + 0.25 * (bg_hi + fg_lo)
    else:
        thresh = otsu
    mask = smoothed > thresh
    mask = binary_opening(mask, structure=np.ones((5, 9), dtype=bool))
    mask = binary_closing(mask, structure=np.ones((7, 13), dtype=bool))
    return mask


class SamSegmenter:
    """Zero-shot HuggingFace SAM / SAM2 segmenter with fixed 3-point geometric prompting."""

    def __init__(self, model_name: str, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.is_sam2 = "sam2" in model_name.lower() or "sam2" in type(self.model).__name__.lower()

    def segment(self, gray_image: Image.Image) -> np.ndarray:
        rgb = gray_image.convert("RGB")
        gray = np.asarray(gray_image, dtype=np.float32)
        h, w = gray.shape
        # Estimate vertical finger band via smoothed column intensity so off-center fingers stay prompted inside.
        smooth = gaussian_filter(gray, sigma=(6.0, 12.0))
        xs = [int(w * 0.28), int(w * 0.50), int(w * 0.72)]
        fg_pts = []
        bg_pts = []
        for x in xs:
            col = smooth[:, x]
            # Restrict foreground peak search to middle 70% of height to avoid holder reflections at frame borders.
            lo, hi = int(h * 0.15), int(h * 0.85)
            y_fg = lo + int(np.argmax(col[lo:hi]))
            fg_pts.append([x, y_fg])
            # Place negative points at the darkest row above and below the finger peak.
            if y_fg > 8:
                bg_pts.append([x, int(np.argmin(col[:y_fg]))])
            if y_fg < h - 8:
                bg_pts.append([x, y_fg + int(np.argmin(col[y_fg:]))])
        points = [fg_pts + bg_pts]
        labels = [[1] * len(fg_pts) + [0] * len(bg_pts)]
        inputs = self.processor(
            images=rgb, input_points=[points], input_labels=[labels], return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        masks = self.processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs.get("reshaped_input_sizes").cpu() if "reshaped_input_sizes" in inputs else None,
        )[0]
        scores = outputs.iou_scores.detach().cpu().reshape(-1).tolist()
        candidates = masks[0]
        # Prefer the highest-IoU candidate that stays bright (finger interior) without grabbing black chamber background.
        best_mask = None
        best_score = -1e9
        for idx in range(len(candidates)):
            cand = candidates[idx].numpy() > 0
            area = float(cand.mean())
            if not (0.18 <= area <= 0.65):
                continue
            dark_leak = float((gray[cand] < 25.0).mean()) if cand.any() else 1.0
            score = (scores[idx] if idx < len(scores) else 0.0) - 2.0 * dark_leak
            if score > best_score:
                best_score = score
                best_mask = cand
        if best_mask is not None:
            return best_mask
        best_idx = int(np.argmax(scores)) if scores else 0
        return (candidates[best_idx].numpy() > 0)


def build_table(
    manifest_path: Path,
    data_root: Path,
    output_path: Path,
    *,
    backend: str = "morph",
    sam_model: str = "Zigeng/SlimSAM-uniform-50",
    device: str | None = None,
    only_views: tuple[str, ...] = ("raw",),
    databases: tuple[str, ...] | None = None,
    horizontal_trim: float = 0.08,
    edge_percentile: float = 70.0,
    vertical_inset: float = 0.02,
    max_deskew_degrees: float = 25.0,
    target_aspect: float | None = None,
    limit: int | None = None,
) -> dict:
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    selected = []
    for row in rows:
        if only_views and row.get("view") not in only_views:
            continue
        if databases and row.get("database") not in databases:
            continue
        selected.append(row)
    if limit is not None:
        selected = selected[:limit]

    segmenter = SamSegmenter(sam_model, device=device) if backend == "sam" else None
    entries: dict[str, dict] = {}
    fallback_count = 0
    started = time.perf_counter()

    for idx, row in enumerate(selected, start=1):
        img_path = data_root / row["path"]
        with Image.open(img_path) as im:
            gray = ImageOps.exif_transpose(im).convert("L")
        key = image_roi_key(gray)
        if key in entries:
            continue
        mask = segmenter.segment(gray) if segmenter is not None else segment_morph(gray, horizontal_trim=horizontal_trim)
        record = mask_to_deskewed_roi(
            mask,
            horizontal_trim=horizontal_trim,
            edge_percentile=edge_percentile,
            vertical_inset=vertical_inset,
            max_deskew_degrees=max_deskew_degrees,
            target_aspect=target_aspect,
        )
        # Reject degenerate masks (too tiny, covering chamber background, or leaking dark border pixels)
        # and fall back cleanly to deskewed LeeMask.
        valid_crop = False
        if record is not None and 0.20 <= record["foreground_fraction"] <= 0.62:
            rot_check = (
                gray.rotate(record["angle_degrees"], resample=Image.Resampling.BICUBIC, expand=False, fillcolor=0)
                if record["angle_degrees"] else gray
            )
            cropped_arr = np.asarray(rot_check.crop(record["crop_ltrb"]), dtype=np.float32)
            valid_crop = float((cropped_arr < 18.0).mean()) <= 0.03
        if not valid_crop:
            crop, angle, frac = lee_deskewed_roi(
                np.asarray(gray),
                horizontal_trim=horizontal_trim,
                edge_percentile=edge_percentile,
                vertical_inset=vertical_inset,
                max_deskew_degrees=max_deskew_degrees,
                target_aspect=target_aspect,
            )
            if crop is not None:
                fallback_count += 1
                record = {
                    "angle_degrees": float(angle),
                    "crop_ltrb": [int(v) for v in crop],
                    "foreground_fraction": round(float(frac), 6),
                    "fallback": "lee_deskewed",
                }
        if record is not None:
            entries[key] = record
        if idx % 250 == 0 or idx == len(selected):
            elapsed = time.perf_counter() - started
            print(f"[{idx}/{len(selected)}] processed ({len(entries)} unique, {fallback_count} fallbacks, {elapsed:.1f}s)",
                  flush=True)

    payload = {
        "version": 1,
        "backend": backend,
        "sam_model": sam_model if backend == "sam" else None,
        "only_views": list(only_views),
        "parameters": {
            "horizontal_trim": horizontal_trim,
            "edge_percentile": edge_percentile,
            "vertical_inset": vertical_inset,
            "max_deskew_degrees": max_deskew_degrees,
            "target_aspect": target_aspect,
        },
        "total_rows": len(selected),
        "unique_entries": len(entries),
        "fallbacks": fallback_count,
        "entries": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build offline deskewed finger ROI lookup table.")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "datasets/prepared/manifest.csv")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "datasets/prepared")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("sam", "morph"), default="sam")
    parser.add_argument("--sam-model", default="Zigeng/SlimSAM-uniform-50")
    parser.add_argument("--device", default=None)
    parser.add_argument("--only-views", nargs="+", default=["raw"])
    parser.add_argument("--databases", nargs="*", default=None)
    parser.add_argument("--horizontal-trim", type=float, default=0.08)
    parser.add_argument("--edge-percentile", type=float, default=70.0)
    parser.add_argument("--vertical-inset", type=float, default=0.02)
    parser.add_argument("--max-deskew-degrees", type=float, default=25.0)
    parser.add_argument("--target-aspect", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    summary = build_table(
        args.manifest,
        args.data_root,
        args.output,
        backend=args.backend,
        sam_model=args.sam_model,
        device=args.device,
        only_views=tuple(args.only_views),
        databases=tuple(args.databases) if args.databases else None,
        horizontal_trim=args.horizontal_trim,
        edge_percentile=args.edge_percentile,
        vertical_inset=args.vertical_inset,
        max_deskew_degrees=args.max_deskew_degrees,
        target_aspect=args.target_aspect,
        limit=args.limit,
    )
    print(f"Saved {summary['unique_entries']} ROI entries to {args.output} (fallbacks={summary['fallbacks']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
