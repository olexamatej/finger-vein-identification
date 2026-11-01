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


def inspect_model(config: dict, image_path: Path | None = None) -> tuple[dict, Path]:
    settings = config["runtime"]
    torch.set_num_threads(settings["num_threads"])
    torch.manual_seed(settings["seed"])
    model = build_model(config["model"], preprocessing=config["preprocessing"], extraction_batch_size=config["runtime"]["extraction_batch_size"]).to(settings["device"]).eval()
    if image_path is not None:
        with Image.open(image_path) as image:
            tensor, mask, geometry = prepare_image(image, model.preprocessing)
        images = tensor.unsqueeze(0)
        input_info = {"kind": "local_image", "valid_content_pixels": int(mask.sum()), "geometry": geometry}
    else:
        size = config["model"]["input_size"]
        gray = torch.rand(settings["batch_size"], 1, size, size)
        mean = torch.tensor(model.preprocessing["mean"])[None, :, None, None]
        std = torch.tensor(model.preprocessing["std"])[None, :, None, None]
        images = (gray.repeat(1, 3, 1, 1) - mean) / std
        input_info = {"kind": "synthetic_smoke_input"}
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
        "occlusion_applied": False,  # Presets configure the future evaluation stage.
        "input": input_info, "input_shape": list(images.shape),
        "output_shapes": {key: list(value.shape) if value is not None else None for key, value in result.items()},
        "embedding_norms": result["z"].norm(dim=-1).cpu().tolist(),
        "parameters": model.parameter_counts(), "parameter_gate": parameter_gate(config, model), "preprocessing": model.preprocessing,
        "checkpoint_revision": model.checkpoint_revision,
    }
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="inspection-", dir=output_dir))
    resolved = {**config, "model": {**config["model"], "checkpoint_revision": model.checkpoint_revision}}
    (output / "resolved-config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report, output
