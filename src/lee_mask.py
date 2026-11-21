"""Column-wise finger edge localization based on Lee et al. (2009)."""
import math

import numpy as np
from scipy.ndimage import correlate1d, uniform_filter1d


def lee_mask(pixels, *, filter_height, filter_width, min_edge_strength, min_valid_fraction):
    """Return a boolean finger mask in the original frame, or None on weak edges.

    The search assumes that the finger crosses the middle line along the long
    image axis. Both intensity polarities are considered.
    """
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
    minimum_columns = math.ceil(min_valid_fraction * width)
    best = None
    for direction in (1, -1):
        response = edges * direction
        top = response[:middle].argmax(axis=0)
        bottom = middle + response[middle:].argmin(axis=0)
        strength = np.minimum(response[top, columns], -response[bottom, columns])
        reliable = (strength >= min_edge_strength) & (bottom - top >= half)
        if reliable.sum() < minimum_columns:
            continue
        score = float(np.where(reliable, strength, 0).mean())
        if best is None or score > best[0]:
            best = score, top, bottom, reliable
    if best is None:
        return None

    _, top, bottom, reliable = best
    # Interpolate weak columns from nearby pairs of reliable edges.
    upper = np.interp(columns, columns[reliable], top[reliable]).round()
    lower = np.interp(columns, columns[reliable], bottom[reliable]).round()
    rows = np.arange(height)[:, None]
    mask = (rows >= upper) & (rows < lower)
    return np.rot90(mask, -1) if portrait else mask
