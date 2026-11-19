"""One bounded extraction path for tensors, raw images, and manifest samples."""
from pathlib import Path
from PIL import Image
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
def encode(model, images, batch_size=None):
    size = _batch_size(model, batch_size, len(images))
    model.eval()
    device = next(model.parameters()).device
    embeddings = torch.cat([model.encode(batch.to(device)).cpu() for batch in images.split(size)])
    if not torch.isfinite(embeddings).all():
        raise ValueError("Nonfinite embeddings")
    return embeddings


def extract(model, source, *, with_geometry=False, batch_size=None, occlusion=None, placement=0):
    dataset = hasattr(source, "sample")
    if occlusion is not None and not dataset:
        raise ValueError("Occlusion requires manifest samples with content masks and stable sample keys")
    if isinstance(source, torch.Tensor):
        return {"embeddings": encode(model, source, batch_size),
                "preprocessing_id": preprocessing_id(model.preprocessing)}
    if isinstance(source, (str, Path, Image.Image)):
        source = [source]
    if dataset and getattr(source, "training", False):
        raise ValueError("Extraction requires a deterministic evaluation dataset")
    size = _batch_size(model, batch_size, len(source))
    embeddings, masks, geometry, covered = [], [], [], []
    for start in range(0, len(source), size):
        if dataset:
            samples = [source.sample(i) for i in range(start, min(start+size, len(source)))]
            images = torch.stack([sample["image"] for sample in samples])
            content_masks = torch.stack([sample["content_mask"] for sample in samples])
            geometries = [sample["geometry"] for sample in samples]
            if occlusion is not None:
                for image, mask, sample in zip(images, content_masks, samples):
                    covered.append(occlusion.apply(image, mask, sample["geometry"], sample["sample_key"], placement))
        else:
            images, content_masks, geometries = prepare_images(source[start:start+size], model.preprocessing)
        embeddings.append(encode(model, images, size))
        if with_geometry:
            masks.append(content_masks)
            geometry.extend(geometries)
    result = {"embeddings": torch.cat(embeddings), "preprocessing_id": preprocessing_id(model.preprocessing)}
    if with_geometry:
        result.update(content_masks=torch.cat(masks), geometry=geometry)
    if occlusion is not None:
        result["covered_percent"] = covered
    return result


def encode_images(model, images, batch_size=None):
    return extract(model, images, with_geometry=True, batch_size=batch_size)
