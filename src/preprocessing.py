"""Shared image preparation; only training may enable random augmentation."""
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps
import numpy as np
import timm
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


def resolve_preprocessing(model_config: dict, options: dict | None = None) -> dict:
    weights = timm.get_pretrained_cfg(model_config["timm_name"])
    settings = {"version": 1, "mean": list(weights.mean), "std": list(weights.std),
                "interpolation": weights.interpolation, "input_size": model_config["input_size"],
                "grayscale": "repeat_three_channels", "resize": "aspect_ratio_letterbox", "padding_value": 0.0}
    options = options or {}
    unknown = options.keys() - (settings.keys() | {"augmentation"})
    if unknown:
        raise ValueError(f"Unsupported preprocessing options: {sorted(unknown)}")
    for key, expected in settings.items():
        if key in options and options[key] != expected:
            raise ValueError(f"preprocessing.{key} must match the checkpoint/core preprocessing: {expected}")
    augmentation = {"enabled": False, "rotation_degrees": 0.0, "translation_fraction": 0.0,
                    "brightness": 0.0, "contrast": 0.0}
    overrides = options.get("augmentation", {})
    if overrides.keys() - augmentation.keys():
        raise ValueError("Unsupported training augmentation option")
    augmentation.update(overrides)
    if type(augmentation["enabled"]) is not bool:
        raise ValueError("augmentation.enabled must be true or false")
    for key in ("rotation_degrees", "translation_fraction", "brightness", "contrast"):
        value = augmentation[key]
        ceiling = 180 if key == "rotation_degrees" else 1
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= ceiling:
            raise ValueError(f"Invalid augmentation.{key}")
    return {**settings, "augmentation": augmentation}


def preprocessing_id(settings: dict) -> str:
    # Training randomness does not change the deterministic extraction contract.
    deterministic = {key: value for key, value in settings.items() if key != "augmentation"}
    return hashlib.sha256(json.dumps(deterministic, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _uniform(radius):
    return float(torch.empty(1).uniform_(-radius, radius)) if radius else 0.0


def prepare_image(image: Image.Image, preprocessing: dict, *, training=False):
    image = ImageOps.exif_transpose(image).convert("L")
    width, height = image.size
    augmentation = preprocessing.get("augmentation", {})
    active = training and augmentation.get("enabled", False)
    brightness = 1 + _uniform(augmentation["brightness"]) if active else 1.0
    contrast = 1 + _uniform(augmentation["contrast"]) if active else 1.0
    if brightness != 1:
        image = ImageEnhance.Brightness(image).enhance(brightness)
    if contrast != 1:
        image = ImageEnhance.Contrast(image).enhance(contrast)
    size = preprocessing["input_size"]
    scale = size / max(width, height)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    interpolation = {"bicubic": Image.Resampling.BICUBIC, "bilinear": Image.Resampling.BILINEAR,
                     "nearest": Image.Resampling.NEAREST}.get(preprocessing["interpolation"])
    if interpolation is None:
        raise ValueError(f"Unsupported interpolation: {preprocessing['interpolation']}")
    pixels = np.array(image.resize((new_width, new_height), interpolation), dtype=np.float32) / 255.0
    content = torch.from_numpy(pixels).unsqueeze(0).repeat(3, 1, 1)
    mean, std = [torch.tensor(preprocessing[key])[:, None, None] for key in ("mean", "std")]
    left, top = (size - new_width) // 2, (size - new_height) // 2
    tensor = torch.zeros(3, size, size)
    mask = torch.zeros(1, size, size, dtype=torch.bool)
    tensor[:, top:top + new_height, left:left + new_width] = (content - mean) / std
    mask[:, top:top + new_height, left:left + new_width] = True
    angle = _uniform(augmentation["rotation_degrees"]) if active else 0.0
    translate = [round(_uniform(augmentation["translation_fraction"]) * size) for _ in range(2)] if active else [0, 0]
    if angle or any(translate):
        tensor = TF.affine(tensor, angle, translate, 1.0, [0.0, 0.0], interpolation=InterpolationMode.BILINEAR, fill=0)
        mask = TF.affine(mask.float(), angle, translate, 1.0, [0.0, 0.0], interpolation=InterpolationMode.NEAREST, fill=0).bool()
        tensor.masked_fill_(~mask, 0)
    geometry = {"original_size": [width, height], "resized_size": [new_width, new_height],
                "padding_ltrb": [left, top, size - new_width - left, size - new_height - top],
                "scale_xy": [new_width / width, new_height / height],
                "affine": {"angle_degrees": angle, "translation_xy": translate,
                           "center_xy": [size / 2, size / 2]},
                "photometric": {"brightness": brightness, "contrast": contrast}}
    return tensor, mask, geometry


def prepare_images(images, preprocessing):
    """Prepare PIL images or paths deterministically, preserving masks/geometry."""
    if isinstance(images, (str, Path, Image.Image)):
        images = [images]
    prepared = []
    for source in images:
        if isinstance(source, Image.Image):
            prepared.append(prepare_image(source, preprocessing))
        else:
            with Image.open(source) as image:
                prepared.append(prepare_image(image, preprocessing))
    if not prepared:
        raise ValueError("Provide at least one image")
    tensors, masks, geometry = zip(*prepared)
    return torch.stack(tensors), torch.stack(masks), list(geometry)
