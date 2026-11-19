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
