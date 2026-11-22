"""Run one configured model on a local image or a synthetic smoke input."""
import json
from pathlib import Path
from tempfile import mkdtemp

from PIL import Image
import torch
import yaml

from src.models import build_model
from src.benchmark import parameter_gate
from src.preprocessing import prepare_image
from src.data import fingerprint


def _selector_report(value):
    if value is None:
        return None
    return {key: value[key] for key in ("selector_id", "mode", "base_grid", "base_token_count",
                                         "added_token_count", "padded_token_count", "draw")} | {
        "selected_patch_sha256": fingerprint(value["selected_patches"]),
        "spatial_metadata": [{"base_index": item["base_index"], "row": item["row"],
                              "column": item["column"], "token_indices": item["token_indices"]}
                             for row in value["spatial"] for item in row],
    }


def inspect_model(config: dict, image_path: Path | None = None) -> tuple[dict, Path]:
    settings = config["runtime"]
    torch.set_num_threads(settings["num_threads"])
    torch.manual_seed(settings["seed"])
    model = build_model(config["model"], preprocessing=config["preprocessing"], extraction_batch_size=config["runtime"]["extraction_batch_size"],
                        selector=config["selector"]).to(settings["device"]).eval()
    if image_path is not None:
        with Image.open(image_path) as image:
            tensor, mask, geometry = prepare_image(image, model.preprocessing)
        images = tensor.unsqueeze(0)
        input_info = {"kind": "local_image", "valid_content_pixels": int(mask.sum()), "geometry": geometry}
        content_mask = mask[None]
        keys = [str(image_path)]
    else:
        size = config["model"]["input_size"]
        gray = torch.rand(settings["batch_size"], 1, size, size)
        mean = torch.tensor(model.preprocessing["mean"])[None, :, None, None]
        std = torch.tensor(model.preprocessing["std"])[None, :, None, None]
        images = (gray.repeat(1, 3, 1, 1) - mean) / std
        input_info = {"kind": "synthetic_smoke_input"}
        content_mask = None
        keys = [f"synthetic-inspection-{index}" for index in range(len(images))]
    if model.selector["mode"] != "none":
        model.backbone.set_selector_context(keys, content_masks=content_mask, draw=0)
    with torch.inference_mode():
        result = model(images.to(settings["device"]))
    if any(not torch.isfinite(value).all() for value in result.values() if value is not None):
        raise RuntimeError("Model returned nonfinite output")
    patch_embed = getattr(model.backbone, "patch_embed", None)
    patch_size = getattr(patch_embed, "patch_size", None)
    patches = None
    if patch_size is not None:
        grid = [config["model"]["input_size"] // p for p in patch_size]
        patches = {"patch_size": list(patch_size), "grid": grid, "count": grid[0] * grid[1]}
    report = {
        "patches": patches,  # Spatial patches only; excludes the CLS token.
        "input": input_info, "input_shape": list(images.shape),
        "output_shapes": {key: list(value.shape) if value is not None else None for key, value in result.items()},
        "embedding_norms": result["z"].norm(dim=-1).cpu().tolist(),
        "parameters": model.parameter_counts(), "parameter_gate": parameter_gate(config, model), "preprocessing": model.preprocessing,
        "checkpoint_revision": model.checkpoint_revision, "selector": model.selector,
        "selector_identity": model.selector_identity,
        "selector_last_batch": _selector_report(getattr(model.backbone, "last_selector", None)),
        "patch_adaptation": model.patch_adaptation,
    }
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="inspection-", dir=output_dir))
    resolved = {**config, "model": {**config["model"], "checkpoint_revision": model.checkpoint_revision}}
    (output / "resolved-config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report, output
