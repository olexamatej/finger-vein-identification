"""Deterministic single-image input preparation for initial model inspection."""
from PIL import Image, ImageOps
import numpy as np
import torch


def prepare_image(image: Image.Image, preprocessing: dict) -> tuple[torch.Tensor, torch.Tensor, dict]:
    image = ImageOps.exif_transpose(image).convert("L")
    width, height = image.size
    size = preprocessing["input_size"]
    scale = size / max(width, height)
    new_width = max(1, min(size, round(width * scale)))
    new_height = max(1, min(size, round(height * scale)))
    interpolation = {"bicubic": Image.Resampling.BICUBIC, "bilinear": Image.Resampling.BILINEAR,
                     "nearest": Image.Resampling.NEAREST}.get(preprocessing["interpolation"])
    if interpolation is None:
        raise ValueError(f"Unsupported interpolation: {preprocessing['interpolation']}")
    pixels = np.array(image.resize((new_width, new_height), interpolation), dtype=np.float32) / 255.0
    content = torch.from_numpy(pixels).unsqueeze(0).repeat(3, 1, 1)
    mean = torch.tensor(preprocessing["mean"])[:, None, None]
    std = torch.tensor(preprocessing["std"])[:, None, None]
    left, top = (size - new_width) // 2, (size - new_height) // 2
    tensor = torch.zeros(3, size, size)
    mask = torch.zeros(1, size, size, dtype=torch.bool)
    tensor[:, top:top + new_height, left:left + new_width] = (content - mean) / std
    mask[:, top:top + new_height, left:left + new_width] = True
    geometry = {"original_size": [width, height], "resized_size": [new_width, new_height],
                "padding_ltrb": [left, top, size - new_width - left, size - new_height - top],
                "scale_xy": [new_width / width, new_height / height]}
    return tensor, mask, geometry
