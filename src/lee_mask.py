"""Column-wise finger edge localization, deskewing, and inscribed ROI cropping based on Lee et al. (2009)."""
import math

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, correlate1d, label, uniform_filter1d


def _robust_centerline_angle(xs, ys, max_degrees):
    """Estimate finger tilt angle in degrees via trimmed linear regression."""
    if len(xs) < 4:
        return 0.0
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    slope, intercept = np.polyfit(xs, ys, 1)
    residuals = np.abs(ys - (slope * xs + intercept))
    mad = float(np.median(residuals))
    threshold = max(2.5 * 1.4826 * mad, 2.0)
    inliers = residuals <= threshold
    if int(inliers.sum()) >= 4:
        slope, _ = np.polyfit(xs[inliers], ys[inliers], 1)
    angle = math.degrees(math.atan(float(slope)))
    return float(np.clip(angle, -max_degrees, max_degrees))


def _clamp_aspect(x0, y0, x1, y1, target_aspect):
    """Optionally trim width around center to cap aspect ratio without expanding into background."""
    if target_aspect is None:
        return x0, y0, x1, y1
    width, height = x1 - x0, y1 - y0
    if height <= 0 or width / height <= target_aspect:
        return x0, y0, x1, y1
    desired = max(4, int(round(height * target_aspect)))
    center = 0.5 * (x0 + x1)
    new_x0 = max(x0, int(round(center - desired / 2.0)))
    new_x1 = min(x1, new_x0 + desired)
    new_x0 = max(x0, new_x1 - desired)
    return new_x0, y0, new_x1, y1


def _locate_edges(pixels, *, filter_height, filter_width, min_edge_strength, min_valid_fraction,
                  polarity="both", horizontal_trim=0.0):
    """Locate upper/lower finger edges along the long axis.

    Returns (aligned_shape, portrait, upper, lower, reliable, x_margin) or None.
    """
    if polarity not in ("both", "bright_foreground"):
        raise ValueError(f"Unsupported LeeMask polarity: {polarity!r}")
    portrait = pixels.shape[0] > pixels.shape[1]
    aligned = np.rot90(pixels) if portrait else pixels
    height, width = aligned.shape
    if height < filter_height + 2 or width < 2:
        return None

    # Separable equivalent of the signed rectangular edge filter. Express
    # responses as differences between local means on the 0–1 intensity scale.
    gray = aligned.astype(np.float32) / 255
    smoothed = uniform_filter1d(gray, size=min(filter_width, width), axis=1, mode="nearest")
    half = filter_height // 2
    kernel = np.repeat([-1.0 / half, 1.0 / half], half)
    edges = correlate1d(smoothed, kernel, axis=0, mode="nearest")
    middle = height // 2
    columns = np.arange(width)
    x_margin = max(0, int(round(width * horizontal_trim))) if horizontal_trim else 0
    inner = slice(x_margin, width - x_margin) if width - 2 * x_margin >= 4 else slice(0, width)
    inner_width = len(columns[inner])
    minimum_columns = math.ceil(min_valid_fraction * inner_width)
    directions = (1,) if polarity == "bright_foreground" else (1, -1)
    best = None
    for direction in directions:
        response = edges * direction
        top = response[:middle].argmax(axis=0)
        bottom = middle + response[middle:].argmin(axis=0)
        strength = np.minimum(response[top, columns], -response[bottom, columns])
        reliable = (strength >= min_edge_strength) & (bottom - top >= half)
        inner_reliable = reliable[inner]
        if inner_reliable.sum() < minimum_columns:
            continue
        score = float(np.where(inner_reliable, strength[inner], 0).mean())
        if best is None or score > best[0]:
            best = score, top, bottom, reliable
    if best is None:
        return None

    _, top, bottom, reliable = best
    inner_cols = columns[inner]
    inner_reliable = reliable[inner]
    # Interpolate weak columns from nearby pairs of reliable interior edges.
    upper = np.interp(columns, inner_cols[inner_reliable], top[inner][inner_reliable])
    lower = np.interp(columns, inner_cols[inner_reliable], bottom[inner][inner_reliable])
    return (height, width), portrait, upper, lower, reliable, x_margin


def lee_mask(pixels, *, filter_height, filter_width, min_edge_strength, min_valid_fraction,
             polarity="both", horizontal_trim=0.0):
    """Return a boolean finger mask in the original frame, or None on weak edges.

    The search assumes that the finger crosses the middle line along the long
    image axis.
    """
    located = _locate_edges(
        pixels, filter_height=filter_height, filter_width=filter_width,
        min_edge_strength=min_edge_strength, min_valid_fraction=min_valid_fraction,
        polarity=polarity, horizontal_trim=horizontal_trim,
    )
    if located is None:
        return None
    (height, _), portrait, upper, lower, _, _ = located
    rows = np.arange(height)[:, None]
    mask = (rows >= upper.round()) & (rows < lower.round())
    return np.rot90(mask, -1) if portrait else mask


def _inscribed_box_from_edges(height, width, portrait, upper, lower, x_margin, *,
                              edge_percentile, vertical_inset, min_box_fraction,
                              target_aspect=None):
    x0, x1 = x_margin, width - x_margin
    if x1 - x0 < 4:
        return None, None
    u_inner = upper[x0:x1]
    l_inner = lower[x0:x1]
    y0_raw = float(np.percentile(u_inner, edge_percentile))
    y1_raw = float(np.percentile(l_inner, 100.0 - edge_percentile))
    span = y1_raw - y0_raw
    if span <= 0:
        return None, None
    pad_y = span * vertical_inset
    y0 = max(0, int(math.ceil(y0_raw + pad_y)))
    y1 = min(height, int(math.floor(y1_raw - pad_y)))
    min_height = max(4, int(math.ceil(height * min_box_fraction)))
    if y1 - y0 < min_height:
        return None, None
    x0, y0, x1, y1 = _clamp_aspect(x0, y0, x1, y1, target_aspect)
    if portrait:
        orig_height, orig_width = width, height
        # Inverse of np.rot90(pixels, k=1): aligned[r, c] = pixels[c, orig_width - 1 - r].
        crop = [orig_width - y1, x0, orig_width - y0, x1]
        area_fraction = ((crop[2] - crop[0]) * (crop[3] - crop[1])) / (orig_width * orig_height)
    else:
        crop = [x0, y0, x1, y1]
        area_fraction = ((x1 - x0) * (y1 - y0)) / (width * height)
    return crop, float(area_fraction)


def lee_inscribed_roi(pixels, *, filter_height=4, filter_width=40, min_edge_strength=0.015,
                      min_valid_fraction=0.75, polarity="bright_foreground",
                      horizontal_trim=0.08, edge_percentile=85.0, vertical_inset=0.04,
                      min_box_fraction=0.15, target_aspect=None):
    """Return an inscribed interior finger crop [left, top, right, bottom] and foreground fraction.

    Trims horizontal margins (camera holder rails) and insets strictly inside
    the upper/lower finger edges so background and outer finger silhouettes are excluded.
    Returns (None, None) when edges are too weak or the resulting box is degenerate.
    """
    located = _locate_edges(
        pixels, filter_height=filter_height, filter_width=filter_width,
        min_edge_strength=min_edge_strength, min_valid_fraction=min_valid_fraction,
        polarity=polarity, horizontal_trim=horizontal_trim,
    )
    if located is None:
        return None, None
    (height, width), portrait, upper, lower, _, x_margin = located
    return _inscribed_box_from_edges(
        height, width, portrait, upper, lower, x_margin,
        edge_percentile=edge_percentile, vertical_inset=vertical_inset,
        min_box_fraction=min_box_fraction, target_aspect=target_aspect,
    )


def lee_deskewed_roi(pixels, *, filter_height=4, filter_width=40, min_edge_strength=0.015,
                     min_valid_fraction=0.75, polarity="bright_foreground",
                     horizontal_trim=0.08, edge_percentile=70.0, vertical_inset=0.01,
                     max_deskew_degrees=25.0, min_box_fraction=0.15, target_aspect=None):
    """Deskew tilted finger along its centerline, then extract an inscribed interior ROI.

    Returns (crop_ltrb, angle_degrees, area_fraction) in the rotated image frame, or (None, 0.0, None).
    """
    located = _locate_edges(
        pixels, filter_height=filter_height, filter_width=filter_width,
        min_edge_strength=min_edge_strength, min_valid_fraction=min_valid_fraction,
        polarity=polarity, horizontal_trim=horizontal_trim,
    )
    if located is None:
        return None, 0.0, None
    (height, width), portrait, upper, lower, reliable, x_margin = located
    x0, x1 = x_margin, width - x_margin
    if x1 - x0 < 4:
        return None, 0.0, None
    cols = np.arange(x0, x1)
    inner_rel = reliable[x0:x1]
    if int(inner_rel.sum()) >= 4:
        xs = cols[inner_rel]
        ys = 0.5 * (upper[x0:x1][inner_rel] + lower[x0:x1][inner_rel])
    else:
        xs = cols
        ys = 0.5 * (upper[x0:x1] + lower[x0:x1])
    angle = _robust_centerline_angle(xs, ys, max_deskew_degrees)
    if abs(angle) < 0.15:
        angle = 0.0
        crop, frac = _inscribed_box_from_edges(
            height, width, portrait, upper, lower, x_margin,
            edge_percentile=edge_percentile, vertical_inset=vertical_inset,
            min_box_fraction=min_box_fraction, target_aspect=target_aspect,
        )
        return crop, 0.0, frac

    rotated_pil = Image.fromarray(np.asarray(pixels, dtype=np.uint8), mode="L").rotate(
        angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=0,
    )
    rot_located = _locate_edges(
        np.asarray(rotated_pil), filter_height=filter_height, filter_width=filter_width,
        min_edge_strength=min_edge_strength, min_valid_fraction=min_valid_fraction,
        polarity=polarity, horizontal_trim=horizontal_trim,
    )
    if rot_located is None:
        crop, frac = _inscribed_box_from_edges(
            height, width, portrait, upper, lower, x_margin,
            edge_percentile=edge_percentile, vertical_inset=vertical_inset,
            min_box_fraction=min_box_fraction, target_aspect=target_aspect,
        )
        return crop, 0.0, frac
    (r_h, r_w), r_portrait, r_upper, r_lower, _, r_x_margin = rot_located
    crop, frac = _inscribed_box_from_edges(
        r_h, r_w, r_portrait, r_upper, r_lower, r_x_margin,
        edge_percentile=edge_percentile, vertical_inset=vertical_inset,
        min_box_fraction=min_box_fraction, target_aspect=target_aspect,
    )
    if crop is None:
        return None, 0.0, None
    return crop, round(angle, 3), frac


def _clean_finger_mask(mask):
    """Keep the primary finger connected component touching the center and fill holes."""
    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return None
    labeled, count = label(binary)
    if count == 0:
        return None
    h, w = binary.shape
    center_label = int(labeled[h // 2, w // 2])
    if center_label > 0:
        selected = labeled == center_label
    else:
        mid = labeled[h // 3:max(h // 3 + 1, 2 * h // 3), w // 3:max(w // 3 + 1, 2 * w // 3)]
        candidates = [int(v) for v in np.unique(mid) if v > 0]
        if not candidates:
            candidates = list(range(1, count + 1))
        best_label = max(candidates, key=lambda idx: int((labeled == idx).sum()))
        selected = labeled == best_label
    return binary_fill_holes(selected)


def _mask_column_bounds(aligned_mask, x0, x1, min_col_height):
    cols, uppers, lowers = [], [], []
    for col in range(x0, x1):
        rows = np.flatnonzero(aligned_mask[:, col])
        if len(rows) >= min_col_height:
            cols.append(col)
            uppers.append(int(rows[0]))
            lowers.append(int(rows[-1]) + 1)
    return np.asarray(cols), np.asarray(uppers, dtype=np.float64), np.asarray(lowers, dtype=np.float64)


def mask_to_deskewed_roi(mask, *, horizontal_trim=0.08, edge_percentile=70.0,
                         vertical_inset=0.02, max_deskew_degrees=25.0,
                         min_box_fraction=0.15, target_aspect=None):
    """Convert any binary finger mask into a deskewed inscribed ROI record.

    Returns dict with angle_degrees, crop_ltrb, foreground_fraction, mask_purity, or None.
    """
    cleaned = _clean_finger_mask(mask)
    if cleaned is None:
        return None
    portrait = cleaned.shape[0] > cleaned.shape[1]
    aligned = np.rot90(cleaned) if portrait else cleaned
    height, width = aligned.shape
    x_margin = max(0, int(round(width * horizontal_trim))) if horizontal_trim else 0
    x0, x1 = x_margin, width - x_margin
    if x1 - x0 < 4:
        return None
    min_col_height = max(4, int(math.ceil(height * min_box_fraction * 0.5)))
    cols, uppers, lowers = _mask_column_bounds(aligned, x0, x1, min_col_height)
    if len(cols) < 4:
        return None
    angle = _robust_centerline_angle(cols, 0.5 * (uppers + lowers), max_deskew_degrees)
    if abs(angle) < 0.15:
        angle = 0.0

    if angle != 0.0:
        rot_mask = np.asarray(
            Image.fromarray((cleaned.astype(np.uint8) * 255), mode="L").rotate(
                angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0,
            )
        ) >= 128
        rot_mask = _clean_finger_mask(rot_mask)
        if rot_mask is None:
            rot_mask = cleaned
            angle = 0.0
    else:
        rot_mask = cleaned

    rot_aligned = np.rot90(rot_mask) if portrait else rot_mask
    r_cols, r_uppers, r_lowers = _mask_column_bounds(rot_aligned, x0, x1, min_col_height)
    if len(r_cols) < 4:
        return None
    y0_raw = float(np.percentile(r_uppers, edge_percentile))
    y1_raw = float(np.percentile(r_lowers, 100.0 - edge_percentile))
    span = y1_raw - y0_raw
    if span <= 0:
        return None
    pad_y = span * vertical_inset
    y0 = max(0, int(math.ceil(y0_raw + pad_y)))
    y1 = min(height, int(math.floor(y1_raw - pad_y)))
    min_height = max(4, int(math.ceil(height * min_box_fraction)))
    if y1 - y0 < min_height:
        return None
    cx0, cy0, cx1, cy1 = _clamp_aspect(x0, y0, x1, y1, target_aspect)
    purity = float(rot_aligned[cy0:cy1, cx0:cx1].mean())
    if portrait:
        orig_height, orig_width = cleaned.shape
        crop = [orig_width - cy1, cx0, orig_width - cy0, cx1]
        area_fraction = ((crop[2] - crop[0]) * (crop[3] - crop[1])) / (orig_width * orig_height)
    else:
        crop = [cx0, cy0, cx1, cy1]
        area_fraction = ((cx1 - cx0) * (cy1 - cy0)) / (width * height)
    return {
        "angle_degrees": round(angle, 3),
        "crop_ltrb": [int(v) for v in crop],
        "foreground_fraction": round(float(area_fraction), 6),
        "mask_purity": round(purity, 6),
    }
