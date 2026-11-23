"""Validation diagnostics for the standard letterboxed model inputs."""
from collections import defaultdict

from PIL import Image
import torch
from torch.nn import functional as F

from src.data import ManifestDataset
from src.evaluation import evaluate_with_scores
from src.explain import attention_maps, explanation_method, score_maps
from src.extraction import encode, extract
from src.occlusion import RectangleOcclusion, ranked_region_masks, replace_regions
from src.preprocessing import preprocessing_id


# Alternative constants are defined in image space, before model-specific normalization.
FILL_LEVELS = {"black": 0.0, "midgray": 0.5, "white": 1.0}


def _summary(values):
    values = torch.as_tensor(values, dtype=torch.float64).flatten()
    return {"count": values.numel(), "mean": float(values.mean()),
            "median": float(values.quantile(.5)), "p95": float(values.quantile(.95)),
            "min": float(values.min()), "max": float(values.max())}


def _score_delta(values):
    return {"signed_mean": float(values.mean()), "absolute": _summary(values.abs())}


def _spaced_indices(length, count):
    if count is None or count >= length:
        return range(length)
    if count == 1:
        return [length // 2]
    return [round(i * (length - 1) / (count - 1)) for i in range(count)]


def _aspect_ratio(row):
    return int(row["width"]) / int(row["height"])


def mask_geometry(mask, patch_size):
    padded_fraction = 1 - int(mask.sum()) / mask.numel()
    patches = F.avg_pool2d(mask.float(), kernel_size=patch_size, stride=patch_size)
    return {"padded_fraction": padded_fraction,
            "fully_padded_patches": int((patches == 0).sum()),
            "boundary_patches": int(((patches > 0) & (patches < 1)).sum()),
            "total_patches": patches.numel()}


def _save_canvas(path, sample, preprocessing, ranking=None):
    image, mask = sample["image"], sample["content_mask"]
    mean = torch.tensor(preprocessing["mean"])[:, None, None]
    std = torch.tensor(preprocessing["std"])[:, None, None]
    rgb = ((image * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 0)
    canvas = Image.fromarray(rgb.numpy())
    tint = Image.new("RGB", canvas.size, (48, 109, 193))
    padding = Image.fromarray((~mask[0]).byte().mul(160).numpy())
    canvas = Image.composite(tint, canvas, padding)
    if ranking is not None:
        heat = ranking / ranking.max().clamp_min(torch.finfo(ranking.dtype).eps)
        heat = Image.fromarray((heat.clamp(0, 1) * 200).byte().numpy())
        canvas = Image.composite(Image.new("RGB", canvas.size, (255, 95, 30)), canvas, heat)
    canvas.save(path)


def _mask_checks(sample, ranking):
    content = sample["content_mask"]
    key = sample["sample_key"]
    total = int(content.sum())
    checks = {}
    for kind, rectangles in (("block", 1), ("scattered", 5)):
        for percent in (10, 25, 40, 60):
            occlusion = RectangleOcclusion(percent, rectangles)
            achieved = []
            for placement in range(5):
                # A nonzero marker reveals every touched pixel, including zero-valued image content.
                marker = torch.ones_like(content, dtype=torch.float32)
                reported = occlusion.apply(marker, content, sample["geometry"], key, placement)
                changed = marker == 0
                actual = 100 * int(changed.sum()) / total
                if (changed & ~content).any() or abs(actual - reported) > 1e-8:
                    raise ValueError("Rectangle occlusion touched padding or reported incorrect coverage")
                achieved.append(actual)
            checks[f"{kind}_{percent}"] = {"requested_percent": percent, "achieved_percent": achieved}
    deletion = {}
    for name, region in ranked_region_masks(ranking, content, percent=20, seed=42, sample_key=key, repeats=5):
        if (region & ~content).any() or int(region.sum()) != max(1, round(.2 * total)):
            raise ValueError("Ranked deletion touched padding or selected the wrong area")
        for fill in ("zero", "blur"):
            images = sample["image"][None]
            replaced = replace_regions(images, region[None], content[None], fill)
            if not torch.equal(replaced.masked_select(~region), images.masked_select(~region)):
                raise ValueError("Ranked deletion modified pixels outside the selected region")
        deletion[name] = 100 * int(region.sum()) / total
    return {"denominator": "letterbox_content_pixels", "content_pixels": total,
            "rectangles": checks, "deletion": {"requested_percent": 20, "achieved_percent": deletion}}


def measure_padding(rows, root, preprocessing, output, *, sample_limit=None):
    """Measure real prepared masks; retain only representative images as artifacts."""
    sources = defaultdict(list)
    for row in rows:
        sources[row["database"]].append(row)
    databases = {}
    # Patch counts describe the standard patch-16 DeiT, independently of the resize profile.
    patch_size = 16
    fixed_ranking = torch.arange(196, dtype=torch.float32).reshape(14, 14)
    for database, available in sorted(sources.items()):
        ordered = sorted(available, key=lambda row: (_aspect_ratio(row), row["path"]))
        selected = [ordered[i] for i in _spaced_indices(len(ordered), sample_limit)]
        dataset = ManifestDataset(selected, root, preprocessing)
        rows_by_index = [mask_geometry(dataset.sample(i)["content_mask"], patch_size) for i in range(len(dataset))]
        ordered_by_padding = sorted(range(len(dataset)), key=lambda i: rows_by_index[i]["padded_fraction"])
        examples = {}
        for name, index in (("narrowest", 0), ("widest", len(dataset) - 1),
                            ("median_padding", ordered_by_padding[len(dataset) // 2]),
                            ("most_padding", ordered_by_padding[-1])):
            sample = dataset.sample(index)
            name = f"{database}-{preprocessing['input_size']}-{name}.png"
            _save_canvas(output / name, sample, preprocessing)
            examples[name] = {"sample_key": sample["sample_key"], "geometry": sample["geometry"],
                              **rows_by_index[index], "mask_checks": _mask_checks(sample, fixed_ranking)}
        databases[database] = {"available": len(available), "samples": len(dataset),
                               "statistics": {key: _summary([row[key] for row in rows_by_index])
                                              for key in rows_by_index[0]},
                               "overlays": examples}
    return {"preprocessing": preprocessing, "preprocessing_id": preprocessing_id(preprocessing),
            "deit_patch_size": patch_size, "deletion_ranking": "fixed grid for mask geometry checks",
            "databases": databases}


def _fill_probes(model, protocol, root):
    dataset = ManifestDataset(protocol["probes"]["rows"], root, model.preprocessing)
    ordered = sorted(range(len(dataset)), key=lambda i: (_aspect_ratio(dataset.rows[i]), i))
    examples = {ordered[i] for i in _spaced_indices(len(ordered), 3)}
    size = model.extraction_batch_size or 64
    mean = torch.tensor(model.preprocessing["mean"])[:, None, None]
    std = torch.tensor(model.preprocessing["std"])[:, None, None]
    fills = {name: (level - mean) / std for name, level in FILL_LEVELS.items()}
    chunks = {name: [] for name in ("baseline", *fills)}
    retained = {}
    for start in range(0, len(dataset), size):
        samples = [dataset.sample(i) for i in range(start, min(start + size, len(dataset)))]
        images = torch.stack([sample["image"] for sample in samples])
        masks = torch.stack([sample["content_mask"] for sample in samples])
        chunks["baseline"].append(encode(model, images))
        for name, fill in fills.items():
            chunks[name].append(encode(model, torch.where(masks, images, fill)))
        retained.update({i: sample for i, sample in enumerate(samples, start) if i in examples})
    return {name: torch.cat(values) for name, values in chunks.items()}, retained


def _explain_padding(model, samples, reference, output, prefix):
    gallery = reference["gallery"]["embeddings"]
    order = sorted(range(len(gallery)), key=reference["gallery"]["identities"].__getitem__)
    records = {}
    for index, sample in samples.items():
        images = sample["image"][None]
        try:
            method = explanation_method(model)
        except ValueError:
            method = "absolute_input_gradient"
            scores = reference["probes"]["embeddings"][index].double() @ gallery[order].double().T
            nearest = order[int(scores.clamp(-1, 1).argmax())]
            ranking, gradient = score_maps(model, images, gallery[nearest:nearest + 1], with_input_gradient=True)
            displayed = gradient[0]
        else:
            _, ranking, _ = attention_maps(model, images)
            displayed = F.interpolate(ranking[:, None], size=images.shape[-2:],
                                      mode="bilinear", align_corners=False)[0, 0]
        padding = ~sample["content_mask"][0]
        mass = float(displayed.sum())
        name = f"{prefix}-{index}.png"
        _save_canvas(output / name, sample, model.preprocessing, displayed)
        records[name] = {"sample_key": sample["sample_key"], "method": method,
                         "padded_fraction": float(padding.float().mean()),
                         "map_mass_in_padding": float(displayed[padding].sum()) / mass if mass else None,
                         "mask_checks": _mask_checks(sample, ranking[0])}
    return records


def probe_padding(model, bundle, calibration, checkpoint_sha256, output):
    """Score paired fill interventions on validation probes against the fixed gallery."""
    if bundle["split"] != "val" or bundle["protocol_kind"] not in ("closed", "open"):
        raise ValueError("Padding probes require a frozen validation protocol")
    if model.selector["mode"] != "none":
        raise ValueError("Padding probes measure the standard backbones with selector.mode=none")
    if preprocessing_id(model.preprocessing) != bundle["preprocessing_id"]:
        raise ValueError("Protocol preprocessing differs from the checkpoint")
    root = bundle["data_root"]
    variants = defaultdict(dict)
    representative = {}
    for database, protocol in bundle["databases"].items():
        gallery = extract(model, ManifestDataset(protocol["gallery"]["rows"], root, model.preprocessing))["embeddings"]
        embeddings, representative[database] = _fill_probes(model, protocol, root)
        for name, probes in embeddings.items():
            variants[name][database] = {**protocol, "gallery": {**protocol["gallery"], "embeddings": gallery},
                                        "probes": {**protocol["probes"], "embeddings": probes}}
    reports = {}
    for name, databases in variants.items():
        result, raw = evaluate_with_scores({**bundle, "databases": databases}, calibration, checkpoint_sha256,
                                           include_curves=False, include_eer=False)
        if name == "baseline":
            baseline_result, baseline_raw = result, raw
        else:
            for database, facts in raw.items():
                baseline = baseline_raw[database]
                scores = facts["pairs"]["scores"] - baseline["pairs"]["scores"]
                original = variants["baseline"][database]["probes"]["embeddings"]
                changed = databases[database]["probes"]["embeddings"]
                shifts = result["databases"][database]["shifts"] = {
                    "embedding_l2": _summary((changed - original).norm(dim=1)),
                    "pair_cosine_delta": _score_delta(scores),
                    "nearest_cosine_delta": _score_delta(facts["probes"]["nearest_scores"] -
                                                         baseline["probes"]["nearest_scores"]),
                    "decision_flips": int((facts["probes"]["accepted"] != baseline["probes"]["accepted"]).sum()),
                    "nearest_identity_flips": sum(a != b for a, b in zip(facts["probes"]["nearest_identities"],
                                                                        baseline["probes"]["nearest_identities"])),
                }
                original_metrics = baseline_result["databases"][database]
                for metric in ("rank1", "dir", "fpir"):
                    current = result["databases"][database][metric]
                    shifts[f"{metric}_delta"] = current - original_metrics[metric] if current is not None else None
        reports[name] = result
    explanations = {database: _explain_padding(model, samples, variants["baseline"][database], output,
                                               f"{bundle['protocol_kind']}-{database}")
                    for database, samples in representative.items()}
    return {"protocol_kind": bundle["protocol_kind"], "alternatives_grayscale": FILL_LEVELS,
            "preprocessing": model.preprocessing, "fills": reports, "overlays": explanations}
