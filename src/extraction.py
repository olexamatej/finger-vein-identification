"""One bounded extraction path for tensors, raw images, and manifest samples."""
from pathlib import Path
from PIL import Image
import time
import torch

from src.preprocessing import prepare_images, preprocessing_id


def _batch_size(model, size, count):
    size = size if size is not None else getattr(model, "extraction_batch_size", None)
    # Bare models without a runtime config process the explicitly supplied batch.
    size = count if size is None else size
    if type(size) is not int or size < 1 or count < 1:
        raise ValueError("Extraction needs nonempty input and a positive extraction_batch_size")
    return size


@torch.inference_mode()
def encode(model, images, batch_size=None, *, timing=None, keys=(), content_masks=None):
    size = _batch_size(model, batch_size, len(images))
    model.eval()
    if images.ndim != 4:
        raise ValueError("Expected a nonempty [B, C, H, W] tensor")
    device = next(model.parameters()).device
    selector_content_masks = content_masks
    if getattr(model, "selector", {}).get("mode", "none") != "none":
        if keys and len(keys) != len(images):
            raise ValueError("Selector sample-key count must match input images")
        if (isinstance(selector_content_masks, torch.Tensor) and selector_content_masks.ndim == 4
                and selector_content_masks.shape[1] == 1):
            selector_content_masks = selector_content_masks[:, 0]
        if selector_content_masks is not None and (not isinstance(selector_content_masks, torch.Tensor) or
                                                   tuple(selector_content_masks.shape) != (len(images), images.shape[-2], images.shape[-1])):
            raise ValueError("Selector content masks must match images")
        if not keys:
            # Derive from content before batching, so the same tensor keeps its draws.
            from src.caching import sha256_tensor
            keys = [sha256_tensor(image)["sha256"] for image in images]
        model.selector_trace = []
    chunks = []
    traces = []
    offset = 0
    for batch in images.split(size):
        started = time.perf_counter()
        transferred = batch.to(device)
        if timing is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        if timing is not None:
            timing["host_to_device_seconds"] = timing.get("host_to_device_seconds", 0) + time.perf_counter() - started
        started = time.perf_counter()
        result = model.encode(transferred, keys=list(keys[offset:offset + len(batch)]),
                              content_masks=(selector_content_masks[offset:offset + len(batch)]
                                             if selector_content_masks is not None else None))
        if timing is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        if timing is not None:
            timing["model_encode_seconds"] = timing.get("model_encode_seconds", 0) + time.perf_counter() - started
        started = time.perf_counter()
        chunks.append(result.cpu())
        for draw in getattr(model, "selector_trace", []):
            from src.data import fingerprint
            traces.append({**draw,
                           "keys": list(keys[offset:offset + len(batch)]) if keys else [f"tensor-index-{offset + i}" for i in range(len(batch))],
                           "selected_patch_sha256": fingerprint(model.last_selector_draws[draw["draw"]]["selected_patches"])})
        model.selector_trace = list(traces)
        offset += len(batch)
        if timing is not None:
            timing["device_to_host_seconds"] = timing.get("device_to_host_seconds", 0) + time.perf_counter() - started
    embeddings = torch.cat(chunks)
    if not torch.isfinite(embeddings).all():
        raise ValueError("Nonfinite embeddings")
    return embeddings


def extract(model, source, *, with_geometry=False, batch_size=None, occlusion=None, placement=0, profile=False):
    dataset = hasattr(source, "sample")
    if occlusion is not None and not dataset:
        raise ValueError("Occlusion requires manifest samples with content masks and stable sample keys")
    stages = {} if profile else None
    if isinstance(source, torch.Tensor):
        result = {"embeddings": encode(model, source, batch_size, timing=stages),
                  "preprocessing_id": preprocessing_id(model.preprocessing)}
        if stages is not None:
            stages.update(scope="Recorded tensor extraction stages, not full wall time", images=len(source),
                          synchronization="CUDA synchronization around transfer and encode" if next(model.parameters()).device.type == "cuda" else "Synchronous CPU execution")
            result["telemetry"] = stages
        return result
    if isinstance(source, (str, Path, Image.Image)):
        source = [source]
    if dataset and getattr(source, "training", False):
        raise ValueError("Extraction requires a deterministic evaluation dataset")
    size = _batch_size(model, batch_size, len(source))
    embeddings, masks, geometry, covered, selector_records = [], [], [], [], []
    cache = None
    if dataset and occlusion is not None:
        from src.caching import cache_root
        cache = cache_root()
    for start in range(0, len(source), size):
        started = time.perf_counter()
        if dataset:
            samples = [source.sample(i) for i in range(start, min(start+size, len(source)))]
            if stages is not None:
                stages["preprocessing_seconds"] = stages.get("preprocessing_seconds", 0) + time.perf_counter() - started
            started = time.perf_counter()
            images = torch.stack([sample["image"] for sample in samples])
            content_masks = torch.stack([sample["content_mask"] for sample in samples])
            if stages is not None:
                stages["collation_seconds"] = stages.get("collation_seconds", 0) + time.perf_counter() - started
            geometries = [sample["geometry"] for sample in samples]
            if occlusion is not None:
                occlusion_started = time.perf_counter()
                from src.artifacts import value_hash
                from src.caching import artifact_identity, read, validate_prepared, write
                for sample_index, (image, mask, sample) in enumerate(zip(images, content_masks, samples)):
                    identity = {"version": 1, "source_sha256": sample.get("source_sha256"),
                                "pixel_sha256": sample.get("pixel_sha256"), "sample_key": sample["sample_key"],
                                "model": artifact_identity(model),
                                "occlusion": {"type": "rectangle", "percent": occlusion.percent,
                                              "rectangles": occlusion.rectangles, "seed": occlusion.seed,
                                              "placement": placement},
                                "geometry_id": value_hash(sample["geometry"])}
                    value = read(cache[0], "occluded-v1", identity) if cache is not None and identity["source_sha256"] else None
                    if value is not None:
                        validate_prepared(value, model.preprocessing)
                        percentage = value["covered_percent"]
                        if not isinstance(percentage, (float, int)) or not 0 < percentage <= 100:
                            raise ValueError("Cached occlusion coverage is invalid")
                        images[sample_index] = value["image"]
                        covered.append(float(percentage))
                    else:
                        percentage = occlusion.apply(image, mask, sample["geometry"], sample["sample_key"], placement)
                        covered.append(percentage)
                        if cache is not None and identity["source_sha256"]:
                            write(*cache, "occluded-v1", identity,
                                  {"image": image, "content_mask": mask, "geometry": sample["geometry"],
                                   "covered_percent": percentage})
                if stages is not None:
                    stages["occlusion_seconds"] = stages.get("occlusion_seconds", 0) + time.perf_counter() - occlusion_started
        else:
            images, content_masks, geometries = prepare_images(source[start:start+size], model.preprocessing)
            if stages is not None:
                stages["preprocessing_seconds"] = stages.get("preprocessing_seconds", 0) + time.perf_counter() - started
            if content_masks.ndim != 4 or content_masks.shape[1] != 1:
                raise ValueError("Prepared image masks must have shape B x 1 x H x W")
        if dataset:
            keys = [sample["sample_key"] for sample in samples]
        else:
            from src.caching import sha256_file
            import hashlib
            keys = [sha256_file(path) if isinstance(path, (str, Path)) else
                    hashlib.sha256(path.tobytes()).hexdigest() for path in source[start:start + size]]
        embeddings.append(encode(model, images, size, timing=stages, keys=keys, content_masks=content_masks))
        selector_records.extend(getattr(model, "selector_trace", []))
        if with_geometry:
            masks.append(content_masks)
            geometry.extend(geometries)
    result = {"embeddings": torch.cat(embeddings), "preprocessing_id": preprocessing_id(model.preprocessing)}
    if with_geometry:
        result.update(content_masks=torch.cat(masks), geometry=geometry)
    if occlusion is not None:
        result["covered_percent"] = covered
    if stages is not None:
        stages.update(scope="Recorded extraction stages, not full wall time", images=len(source),
                      synchronization="CUDA synchronization around transfer and encode" if next(model.parameters()).device.type == "cuda" else "Synchronous CPU execution")
        result["telemetry"] = stages
    if getattr(model, "selector", {}).get("mode", "none") != "none":
        model.selector_trace = selector_records
        result["selector"] = {"identity": model.selector_identity, "contract": model.selector,
                              "scope": "All model.encode invocations in this extract() call",
                              "trace": getattr(model, "selector_trace", [])}
    return result


def encode_images(model, images, batch_size=None):
    return extract(model, images, with_geometry=True, batch_size=batch_size)
