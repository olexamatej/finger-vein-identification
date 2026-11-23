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


def _roi_box(value):
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in value)):
        raise ValueError("preprocessing.roi must be null, auto, or [left, top, right, bottom] fractions in [0, 1]")
    left, top, right, bottom = map(float, value)
    if not (left < right and top < bottom):
        raise ValueError("preprocessing.roi must have positive width and height")
    return None if (left, top, right, bottom) == (0, 0, 1, 1) else [left, top, right, bottom]


def _intensity_settings(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("preprocessing.intensity must be a mapping or null")
    mode = value.get("mode", "none")
    if mode == "none" and value.keys() <= {"mode"}:
        return None
    if mode == "autocontrast" and value.keys() <= {"mode", "cutoff"}:
        cutoff = value.get("cutoff", 0)
        if type(cutoff) not in (int, float) or not math.isfinite(cutoff) or not 0 <= cutoff < 50:
            raise ValueError("preprocessing.intensity.cutoff must be in [0, 50)")
        return {"mode": mode, "cutoff": float(cutoff)}
    if mode == "fixed" and value.keys() <= {"mode", "brightness", "contrast"}:
        factors = {key: value.get(key, 1) for key in ("brightness", "contrast")}
        for key, factor in factors.items():
            if type(factor) not in (int, float) or not math.isfinite(factor) or not 0 < factor <= 4:
                raise ValueError(f"preprocessing.intensity.{key} must be in (0, 4]")
        if all(factor == 1 for factor in factors.values()):
            return None
        return {"mode": mode, **{key: float(factor) for key, factor in factors.items()}}
    raise ValueError("Invalid options for preprocessing.intensity; choose none, fixed, or autocontrast")


def _lee_mask_settings(value, *, key_path="preprocessing.lee_mask"):
    if value is None:
        return None
    defaults = {"filter_height": 4, "filter_width": 40, "min_edge_strength": .02,
                "min_valid_fraction": .8, "background_gain": 0.0}
    if not isinstance(value, dict) or value.keys() - defaults.keys():
        raise ValueError(f"{key_path} must contain known LeeMask options")
    settings = {**defaults, **value}
    height, width = settings["filter_height"], settings["filter_width"]
    if type(height) is not int or height < 2 or height % 2:
        raise ValueError(f"{key_path}.filter_height must be a positive even integer")
    if type(width) is not int or width < 1:
        raise ValueError(f"{key_path}.filter_width must be a positive integer")
    for key in ("min_edge_strength", "min_valid_fraction", "background_gain"):
        number = settings[key]
        if (type(number) not in (int, float) or not math.isfinite(number) or not 0 <= number <= 1
                or (key != "background_gain" and number == 0)):
            raise ValueError(f"Invalid {key_path}.{key}; expected a fraction in [0, 1]"
                             + (" above zero" if key != "background_gain" else ""))
        settings[key] = float(number)
    return None if settings["background_gain"] == 1 else settings


def resolve_preprocessing(model_config: dict, options: dict | None = None) -> dict:
    weights = timm.get_pretrained_cfg(model_config["timm_name"])
    settings = {"version": 1, "mean": list(weights.mean), "std": list(weights.std),
                "interpolation": weights.interpolation, "input_size": model_config["input_size"],
                "grayscale": "repeat_three_channels", "resize": "aspect_ratio_letterbox", "padding_value": 0.0}
    options = options or {}
    unknown = options.keys() - (settings.keys() | {"augmentation", "roi", "intensity", "lee_mask"})
    if unknown:
        raise ValueError(f"Unsupported preprocessing options: {sorted(unknown)}")
    for key, expected in settings.items():
        if key in options and options[key] != expected:
            raise ValueError(f"preprocessing.{key} must match the checkpoint/core preprocessing: {expected}")
    roi = options.get("roi")
    masking = _lee_mask_settings(options.get("lee_mask"))
    if roi == "auto":
        masking = _lee_mask_settings({}, key_path="preprocessing.roi")
    elif isinstance(roi, dict):
        if roi.get("mode") != "auto":
            raise ValueError("preprocessing.roi mapping requires mode: auto")
        masking = _lee_mask_settings({key: value for key, value in roi.items() if key != "mode"},
                                     key_path="preprocessing.roi")
    elif "roi" in options and roi is None:
        masking = None
    else:
        fixed = _roi_box(roi)
        if fixed is not None:
            settings["roi"] = fixed
    # Keep the recorded form of the transform and its fingerprint stable.
    if masking is not None:
        settings["lee_mask"] = masking
    intensity = _intensity_settings(options.get("intensity"))
    if intensity is not None:
        settings["intensity"] = intensity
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


def _uniform(radius, generator=None):
    return float(torch.empty(1).uniform_(-radius, radius, generator=generator)) if radius else 0.0


def prepare_image(image: Image.Image, preprocessing: dict, *, training=False, generator=None):
    image = ImageOps.exif_transpose(image).convert("L")
    original_width, original_height = image.size
    roi = preprocessing.get("roi")
    crop = None
    if roi is not None:
        left, top, right, bottom = roi
        crop = [math.floor(left * original_width), math.floor(top * original_height),
                math.ceil(right * original_width), math.ceil(bottom * original_height)]
        image = image.crop(crop)
    masking = preprocessing.get("lee_mask")
    finger = None
    if masking is not None:
        from src.lee_mask import lee_mask

        finger = lee_mask(np.asarray(image), filter_height=masking["filter_height"],
                          filter_width=masking["filter_width"], min_edge_strength=masking["min_edge_strength"],
                          min_valid_fraction=masking["min_valid_fraction"])
    intensity = preprocessing.get("intensity")
    if intensity is not None:
        if intensity["mode"] == "autocontrast":
            image = ImageOps.autocontrast(image, cutoff=intensity["cutoff"])
        else:
            image = ImageEnhance.Brightness(image).enhance(intensity["brightness"])
            image = ImageEnhance.Contrast(image).enhance(intensity["contrast"])
    width, height = image.size
    augmentation = preprocessing.get("augmentation", {})
    active = training and augmentation.get("enabled", False)
    brightness = 1 + _uniform(augmentation["brightness"], generator) if active else 1.0
    contrast = 1 + _uniform(augmentation["contrast"], generator) if active else 1.0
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
    content = (content - mean) / std
    if finger is not None:
        resized = Image.fromarray(finger).resize((new_width, new_height), Image.Resampling.NEAREST)
        background = torch.from_numpy(~np.asarray(resized, dtype=bool))
        content[:, background] *= masking["background_gain"]
    tensor[:, top:top + new_height, left:left + new_width] = content
    mask[:, top:top + new_height, left:left + new_width] = True
    angle = _uniform(augmentation["rotation_degrees"], generator) if active else 0.0
    translate = [round(_uniform(augmentation["translation_fraction"], generator) * size)
                 for _ in range(2)] if active else [0, 0]
    if angle or any(translate):
        tensor = TF.affine(tensor, angle, translate, 1.0, [0.0, 0.0], interpolation=InterpolationMode.BILINEAR, fill=0)
        mask = TF.affine(mask.float(), angle, translate, 1.0, [0.0, 0.0], interpolation=InterpolationMode.NEAREST, fill=0).bool()
        tensor.masked_fill_(~mask, 0)
    geometry = {"original_size": [original_width, original_height], "resized_size": [new_width, new_height],
                "padding_ltrb": [left, top, size - new_width - left, size - new_height - top],
                "scale_xy": [new_width / width, new_height / height],
                "affine": {"angle_degrees": angle, "translation_xy": translate,
                           "center_xy": [size / 2, size / 2]},
                "photometric": {"brightness": brightness, "contrast": contrast}}
    if crop is not None:
        geometry["crop_ltrb"] = crop
    if masking is not None:
        geometry["lee_mask"] = {"applied": finger is not None,
                                "foreground_fraction": float(finger.mean()) if finger is not None else None}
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
