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
    if mode == "local_norm" and value.keys() <= {"mode", "window", "eps", "clip"}:
        window = value.get("window", 21)
        eps = value.get("eps", 0.03)
        clip = value.get("clip", 2.5)
        if type(window) is not int or window < 3 or window % 2 == 0:
            raise ValueError("preprocessing.intensity.window must be an odd integer >= 3")
        if type(eps) not in (int, float) or not math.isfinite(eps) or not 0 < eps <= 1:
            raise ValueError("preprocessing.intensity.eps must be in (0, 1]")
        if type(clip) not in (int, float) or not math.isfinite(clip) or not 0 < clip <= 10:
            raise ValueError("preprocessing.intensity.clip must be in (0, 10]")
        return {"mode": mode, "window": int(window), "eps": float(eps), "clip": float(clip)}
    raise ValueError("Invalid options for preprocessing.intensity; choose none, fixed, autocontrast, or local_norm")


def _lee_mask_settings(value, *, key_path="preprocessing.lee_mask", default_output="crop"):
    if value is None:
        return None
    allowed_keys = {
        "output", "filter_height", "filter_width", "min_edge_strength", "min_valid_fraction",
        "background_gain", "polarity", "horizontal_trim", "edge_percentile", "vertical_inset",
        "only_views", "deskew", "max_deskew_degrees", "target_aspect",
    }
    if not isinstance(value, dict) or value.keys() - allowed_keys:
        raise ValueError(f"{key_path} must contain known LeeMask options")
    output = value.get("output", default_output)
    if output not in ("crop", "mask"):
        raise ValueError(f"{key_path}.output must be 'crop' or 'mask'")
    deskew = value.get("deskew", False)
    if type(deskew) is not bool:
        raise ValueError(f"{key_path}.deskew must be true or false")
    if deskew and output != "crop":
        raise ValueError(f"{key_path}.deskew requires output='crop'")
    if output == "mask":
        defaults = {"filter_height": 4, "filter_width": 40, "min_edge_strength": .02,
                    "min_valid_fraction": .8, "background_gain": 0.0}
        settings = {**defaults, **{k: v for k, v in value.items() if k != "output"}}
        if "output" in value:
            settings["output"] = "mask"
    else:
        defaults = {"output": "crop", "filter_height": 4, "filter_width": 40,
                    "min_edge_strength": .015, "min_valid_fraction": .75,
                    "polarity": "bright_foreground", "horizontal_trim": 0.08,
                    "edge_percentile": 70.0 if deskew else 85.0,
                    "vertical_inset": 0.01 if deskew else 0.04,
                    "only_views": ["raw"]}
        if deskew:
            defaults["deskew"] = True
            defaults["max_deskew_degrees"] = 25.0
        settings = {**defaults, **value}
        if not deskew:
            settings.pop("deskew", None)
    height, width = settings["filter_height"], settings["filter_width"]
    if type(height) is not int or height < 2 or height % 2:
        raise ValueError(f"{key_path}.filter_height must be a positive even integer")
    if type(width) is not int or width < 1:
        raise ValueError(f"{key_path}.filter_width must be a positive integer")
    for key in ("min_edge_strength", "min_valid_fraction"):
        number = settings[key]
        if type(number) not in (int, float) or not math.isfinite(number) or not 0 < number <= 1:
            raise ValueError(f"Invalid {key_path}.{key}; expected a fraction in (0, 1]")
        settings[key] = float(number)
    if "background_gain" in settings:
        gain = settings["background_gain"]
        if type(gain) not in (int, float) or not math.isfinite(gain) or not 0 <= gain <= 1:
            raise ValueError(f"Invalid {key_path}.background_gain; expected a fraction in [0, 1]")
        settings["background_gain"] = float(gain)
        if output == "mask" and settings["background_gain"] == 1:
            return None
    if "polarity" in settings:
        if settings["polarity"] not in ("both", "bright_foreground"):
            raise ValueError(f"{key_path}.polarity must be 'both' or 'bright_foreground'")
    for key in ("horizontal_trim", "vertical_inset"):
        if key in settings:
            number = settings[key]
            if type(number) not in (int, float) or not math.isfinite(number) or not 0 <= number < 0.4:
                raise ValueError(f"Invalid {key_path}.{key}; expected a fraction in [0, 0.4)")
            settings[key] = float(number)
    if "edge_percentile" in settings:
        number = settings["edge_percentile"]
        if type(number) not in (int, float) or not math.isfinite(number) or not 50 <= number <= 100:
            raise ValueError(f"Invalid {key_path}.edge_percentile; expected a value in [50, 100]")
        settings["edge_percentile"] = float(number)
    if "max_deskew_degrees" in settings:
        number = settings["max_deskew_degrees"]
        if type(number) not in (int, float) or not math.isfinite(number) or not 0 < number <= 45:
            raise ValueError(f"Invalid {key_path}.max_deskew_degrees; expected a value in (0, 45]")
        settings["max_deskew_degrees"] = float(number)
    if "target_aspect" in settings:
        aspect = settings["target_aspect"]
        if aspect is None:
            settings.pop("target_aspect")
        else:
            if type(aspect) not in (int, float) or not math.isfinite(aspect) or not 0.5 <= aspect <= 10.0:
                raise ValueError(f"Invalid {key_path}.target_aspect; expected a value in [0.5, 10.0]")
            settings["target_aspect"] = float(aspect)
    if "only_views" in settings:
        views = settings["only_views"]
        if views is not None:
            if (not isinstance(views, (list, tuple)) or not views
                    or any(not isinstance(v, str) or not v for v in views)):
                raise ValueError(f"{key_path}.only_views must be null or a nonempty list of view names")
            settings["only_views"] = list(views)
    return settings


def _roi_table_settings(value, *, key_path="preprocessing.roi_table"):
    if value is None:
        return None
    allowed_keys = {"path", "sha256", "only_views", "fallback"}
    if not isinstance(value, dict) or value.keys() - allowed_keys:
        raise ValueError(f"{key_path} must contain known ROI table options")
    path = value.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError(f"{key_path}.path must be a nonempty string")
    from src.roi_table import load_roi_table_metadata

    portable_path, file_sha256, _ = load_roi_table_metadata(path)
    if "sha256" in value and value["sha256"] != file_sha256:
        raise ValueError(
            f"{key_path}.sha256 mismatch for {portable_path}: expected {value['sha256']}, got {file_sha256}"
        )
    fallback = value.get("fallback", "deskewed_lee")
    if fallback not in ("deskewed_lee", "none"):
        raise ValueError(f"{key_path}.fallback must be 'deskewed_lee' or 'none'")
    only_views = value.get("only_views", ["raw"])
    if only_views is not None:
        if (not isinstance(only_views, (list, tuple)) or not only_views
                or any(not isinstance(v, str) or not v for v in only_views)):
            raise ValueError(f"{key_path}.only_views must be null or a nonempty list of view names")
        only_views = list(only_views)
    return {
        "path": portable_path,
        "sha256": file_sha256,
        "only_views": only_views,
        "fallback": fallback,
    }


def resolve_preprocessing(model_config: dict, options: dict | None = None) -> dict:
    weights = timm.get_pretrained_cfg(model_config["timm_name"])
    settings = {"version": 1, "mean": list(weights.mean), "std": list(weights.std),
                "interpolation": weights.interpolation, "input_size": model_config["input_size"],
                "grayscale": "repeat_three_channels", "resize": "aspect_ratio_letterbox", "padding_value": 0.0}
    options = options or {}
    unknown = options.keys() - (settings.keys() | {"augmentation", "orientation", "roi", "intensity", "lee_mask", "roi_table"})
    if unknown:
        raise ValueError(f"Unsupported preprocessing options: {sorted(unknown)}")
    for key, expected in settings.items():
        if key in options and options[key] != expected:
            raise ValueError(f"preprocessing.{key} must match the checkpoint/core preprocessing: {expected}")
    orientation = options.get("orientation")
    if orientation not in (None, "none", "horizontal"):
        raise ValueError("preprocessing.orientation must be none or horizontal")
    if orientation == "horizontal":
        settings["orientation"] = "horizontal"
    roi = options.get("roi")
    raw_lee = options.get("lee_mask")
    # Preserve legacy mask semantics when loading older checkpoints that stored lee_mask without output.
    legacy_output = "mask" if isinstance(raw_lee, dict) and "output" not in raw_lee else "crop"
    masking = _lee_mask_settings(raw_lee, default_output=legacy_output)
    roi_table = _roi_table_settings(options.get("roi_table"))
    if roi == "auto":
        masking = _lee_mask_settings({}, key_path="preprocessing.roi", default_output="crop")
        roi_table = None
    elif isinstance(roi, dict):
        mode = roi.get("mode")
        if mode == "auto":
            sub = {key: value for key, value in roi.items() if key != "mode"}
            default_out = "mask" if ("background_gain" in sub and "output" not in sub) else "crop"
            masking = _lee_mask_settings(sub, key_path="preprocessing.roi", default_output=default_out)
            roi_table = None
        elif mode == "table":
            sub = {key: value for key, value in roi.items() if key != "mode"}
            roi_table = _roi_table_settings(sub, key_path="preprocessing.roi")
            masking = None
        else:
            raise ValueError("preprocessing.roi mapping requires mode: auto or table")
    elif "roi" in options and roi is None:
        masking = None
        roi_table = None
    else:
        fixed = _roi_box(roi)
        if fixed is not None:
            settings["roi"] = fixed
            masking = None
            roi_table = None
    # Keep the recorded form of the transform and its fingerprint stable.
    if masking is not None:
        settings["lee_mask"] = masking
    if roi_table is not None:
        settings["roi_table"] = roi_table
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


def _apply_local_norm(image: Image.Image, *, window: int, eps: float, clip: float) -> Image.Image:
    """Zero-mean / unit-std local contrast normalization for uneven NIR illumination."""
    from scipy.ndimage import uniform_filter

    pixels = np.asarray(image, dtype=np.float32) / 255.0
    local_mean = uniform_filter(pixels, size=window, mode="nearest")
    local_var = uniform_filter((pixels - local_mean) ** 2, size=window, mode="nearest")
    normalized = (pixels - local_mean) / (np.sqrt(np.maximum(local_var, 0.0)) + eps)
    scaled = np.clip((normalized + clip) / (2.0 * clip), 0.0, 1.0)
    return Image.fromarray(np.rint(scaled * 255.0).astype(np.uint8), mode="L")


def _uniform(radius, generator=None):
    return float(torch.empty(1).uniform_(-radius, radius, generator=generator)) if radius else 0.0


def prepare_image(image: Image.Image, preprocessing: dict, *, training=False, generator=None, view=None):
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
    roi_table_cfg = preprocessing.get("roi_table")
    finger = None
    lee_applied = False
    lee_fg_fraction = None
    lee_skipped_view = False
    deskew_degrees = 0.0
    roi_table_info = None
    if roi_table_cfg is not None:
        only_views = roi_table_cfg.get("only_views")
        if view is not None and only_views is not None and view not in only_views:
            roi_table_info = {"applied": False, "foreground_fraction": None, "skipped_view": view}
        else:
            from src.roi_table import image_roi_key, load_roi_table

            table = load_roi_table(roi_table_cfg["path"], roi_table_cfg.get("sha256"))
            entry = table.get(image_roi_key(image))
            if entry is not None:
                angle = float(entry["angle_degrees"])
                if angle != 0.0:
                    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=0)
                    deskew_degrees = angle
                x0, y0, x1, y1 = entry["crop_ltrb"]
                if x1 > image.width or y1 > image.height:
                    raise ValueError(f"ROI table crop {entry['crop_ltrb']} exceeds image size {image.size}")
                crop = [x0, y0, x1, y1]
                image = image.crop(crop)
                roi_table_info = {
                    "applied": True,
                    "foreground_fraction": entry["foreground_fraction"],
                    "source": "table",
                }
            elif roi_table_cfg.get("fallback") == "deskewed_lee":
                from src.lee_mask import lee_deskewed_roi

                auto_crop, angle, fg = lee_deskewed_roi(np.asarray(image))
                if auto_crop is not None:
                    if angle != 0.0:
                        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=0)
                        deskew_degrees = angle
                    crop = list(auto_crop)
                    image = image.crop(crop)
                    roi_table_info = {
                        "applied": True,
                        "foreground_fraction": fg,
                        "source": "fallback_lee_deskewed",
                    }
                else:
                    roi_table_info = {"applied": False, "foreground_fraction": None, "source": "fallback_miss"}
            else:
                roi_table_info = {"applied": False, "foreground_fraction": None, "source": "miss"}
    elif masking is not None:
        only_views = masking.get("only_views")
        if view is not None and only_views is not None and view not in only_views:
            lee_skipped_view = True
        elif masking.get("output", "mask") == "crop" and masking.get("deskew"):
            from src.lee_mask import lee_deskewed_roi

            auto_crop, angle, lee_fg_fraction = lee_deskewed_roi(
                np.asarray(image),
                filter_height=masking["filter_height"],
                filter_width=masking["filter_width"],
                min_edge_strength=masking["min_edge_strength"],
                min_valid_fraction=masking["min_valid_fraction"],
                polarity=masking.get("polarity", "bright_foreground"),
                horizontal_trim=masking.get("horizontal_trim", 0.08),
                edge_percentile=masking.get("edge_percentile", 70.0),
                vertical_inset=masking.get("vertical_inset", 0.01),
                max_deskew_degrees=masking.get("max_deskew_degrees", 25.0),
                target_aspect=masking.get("target_aspect"),
            )
            if auto_crop is not None:
                lee_applied = True
                if angle != 0.0:
                    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=0)
                    deskew_degrees = angle
                ox, oy = (crop[0], crop[1]) if crop is not None else (0, 0)
                crop = [ox + auto_crop[0], oy + auto_crop[1], ox + auto_crop[2], oy + auto_crop[3]]
                image = image.crop(auto_crop)
        elif masking.get("output", "mask") == "crop":
            from src.lee_mask import lee_inscribed_roi

            auto_crop, lee_fg_fraction = lee_inscribed_roi(
                np.asarray(image),
                filter_height=masking["filter_height"],
                filter_width=masking["filter_width"],
                min_edge_strength=masking["min_edge_strength"],
                min_valid_fraction=masking["min_valid_fraction"],
                polarity=masking.get("polarity", "bright_foreground"),
                horizontal_trim=masking.get("horizontal_trim", 0.08),
                edge_percentile=masking.get("edge_percentile", 85.0),
                vertical_inset=masking.get("vertical_inset", 0.04),
                target_aspect=masking.get("target_aspect"),
            )
            if auto_crop is not None:
                lee_applied = True
                ox, oy = (crop[0], crop[1]) if crop is not None else (0, 0)
                crop = [ox + auto_crop[0], oy + auto_crop[1], ox + auto_crop[2], oy + auto_crop[3]]
                image = image.crop(auto_crop)
        else:
            from src.lee_mask import lee_mask

            finger = lee_mask(np.asarray(image), filter_height=masking["filter_height"],
                              filter_width=masking["filter_width"], min_edge_strength=masking["min_edge_strength"],
                              min_valid_fraction=masking["min_valid_fraction"],
                              polarity=masking.get("polarity", "both"),
                              horizontal_trim=masking.get("horizontal_trim", 0.0))
            if finger is not None:
                lee_applied = True
                lee_fg_fraction = float(finger.mean())
    rotated_horizontal = False
    if preprocessing.get("orientation") == "horizontal" and image.height > image.width:
        image = image.transpose(Image.Transpose.ROTATE_90)
        if finger is not None:
            finger = np.rot90(finger)
        rotated_horizontal = True
    intensity = preprocessing.get("intensity")
    if intensity is not None:
        if intensity["mode"] == "autocontrast":
            image = ImageOps.autocontrast(image, cutoff=intensity["cutoff"])
        elif intensity["mode"] == "local_norm":
            image = _apply_local_norm(
                image, window=intensity["window"], eps=intensity["eps"], clip=intensity["clip"],
            )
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
    if deskew_degrees != 0.0:
        geometry["deskew_degrees"] = deskew_degrees
    if rotated_horizontal:
        geometry["rotated_horizontal"] = True
    if masking is not None:
        lee_info = {"applied": lee_applied, "foreground_fraction": lee_fg_fraction}
        if lee_skipped_view:
            lee_info["skipped_view"] = view
        geometry["lee_mask"] = lee_info
    if roi_table_info is not None:
        geometry["roi_table"] = roi_table_info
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
