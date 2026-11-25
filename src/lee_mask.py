"""Column-wise finger edge localization and inscribed ROI cropping based on Lee et al. (2009)."""
import math

import numpy as np
from scipy.ndimage import correlate1d, uniform_filter1d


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


def lee_inscribed_roi(pixels, *, filter_height=4, filter_width=40, min_edge_strength=0.015,
                      min_valid_fraction=0.75, polarity="bright_foreground",
                      horizontal_trim=0.08, edge_percentile=85.0, vertical_inset=0.04,
                      min_box_fraction=0.15):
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
    if portrait:
        orig_height, orig_width = pixels.shape
        # Inverse of np.rot90(pixels, k=1): aligned[r, c] = pixels[c, orig_width - 1 - r].
        crop = [orig_width - y1, x0, orig_width - y0, x1]
        area_fraction = ((crop[2] - crop[0]) * (crop[3] - crop[1])) / (orig_width * orig_height)
    else:
        crop = [x0, y0, x1, y1]
        area_fraction = ((x1 - x0) * (y1 - y0)) / (width * height)
    return crop, float(area_fraction)
