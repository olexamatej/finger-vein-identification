"""Reproducible rectangular occlusion of prepared evaluation images."""
from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class RectangleOcclusion:
    percent: float
    rectangles: int
    seed: int = 42

    def __post_init__(self):
        if not math.isfinite(self.percent) or not 0 < self.percent <= 100:
            raise ValueError("Occlusion percent must be in (0, 100]")
        if type(self.rectangles) is not int or self.rectangles < 1:
            raise ValueError("Occlusion rectangle count must be a positive integer")

    def apply(self, image, content_mask, geometry, sample_key, placement):
        left, top, _, _ = geometry["padding_ltrb"]
        width, height = geometry["resized_size"]
        pixels = width * height
        if self.rectangles > pixels:
            raise ValueError("Occlusion needs at least one content pixel per rectangle")
        if self.rectangles > round(pixels * self.percent / 100):
            raise ValueError("Requested occlusion area is too small for the rectangle count")

        rng = random.Random(f"rectangle-occlusion-v1:{self.seed}:{placement}:{sample_key}")
        scale = math.sqrt(self.percent / 100)
        masked_pixels = 0
        for x, y, w, h in _tiles(left, top, width, height, self.rectangles):
            target = w * h * self.percent / 100
            # Keep the tile's aspect ratio where possible, including thin images.
            rect_w = min(max(1, round(target)), max(1, math.ceil(target / h), round(w * scale)))
            rect_h = max(1, round(target / rect_w))
            x += int((w - rect_w + 1) * rng.random())
            y += int((h - rect_h + 1) * rng.random())
            region = (..., slice(y, y + rect_h), slice(x, x + rect_w))
            mask = content_mask[region]
            image[region].masked_fill_(mask, 0)
            masked_pixels += int(mask.sum())
        return 100 * masked_pixels / pixels


def _tiles(x, y, width, height, count, horizontal=False):
    """Give each rectangle a disjoint area of roughly equal size."""
    if count == 1:
        yield x, y, width, height
        return
    split_y = width == 1 or (horizontal and height > 1)
    extent, span = (height, width) if split_y else (width, height)
    cut = max(1, round(extent * (count // 2) / count))
    first = min(cut * span, max(1, count - (extent - cut) * span, round(count * cut / extent)))
    second = count - first
    if split_y:
        yield from _tiles(x, y, width, cut, first, False)
        yield from _tiles(x, y + cut, width, height - cut, second, False)
    else:
        yield from _tiles(x, y, cut, height, first, True)
        yield from _tiles(x + cut, y, width - cut, height, second, True)


def ranked_region_masks(ranking, content, *, percent, seed, sample_key, repeats):
    """Rank common grid cells, then take exactly the same valid area for each mask."""
    import torch
    from torch.nn import functional as F

    valid = content.squeeze(0).flatten().nonzero().flatten()
    count = max(1, round(len(valid) * percent / 100))
    surface = F.interpolate(ranking[None, None].float(), size=content.shape[-2:],
                            mode="bilinear", align_corners=False).flatten()
    cells = torch.arange(196).float().reshape(1, 1, 14, 14)
    indices = F.interpolate(cells, size=content.shape[-2:], mode="nearest").flatten()[valid].long()
    totals = torch.bincount(indices, weights=surface[valid], minlength=196)
    areas = torch.bincount(indices, minlength=196)
    averages = totals / areas.clamp_min(1)
    orders = {"top": averages, "bottom": -averages}
    for repeat in range(repeats):
        cells = list(range(196))
        random.Random(f"ranked-occlusion-v1:{seed}:{sample_key}:{repeat}").shuffle(cells)
        orders[f"random_{repeat}"] = torch.tensor(cells)
    for key, scores in orders.items():
        chosen = valid[torch.argsort(scores[indices], descending=True, stable=True)[:count]]
        mask = torch.zeros_like(content)
        mask.flatten()[chosen] = True
        yield key, mask


def replace_regions(images, masks, content, fill):
    """Fill with normalized zero, or a box blur that excludes letterbox pixels."""
    from torch.nn import functional as F

    if fill == "zero":
        return images.masked_fill(masks, 0)
    if fill == "blur":
        weights = F.avg_pool2d(content.float(), 11, stride=1, padding=5)
        blurred = F.avg_pool2d(images * content, 11, stride=1, padding=5) / weights.clamp_min(1e-6)
        return images.where(~masks, blurred)
    raise ValueError(f"Unknown occlusion fill: {fill}")
