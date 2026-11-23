"""Paired regional deletion tests on frozen biometric protocols."""
from collections import defaultdict

import torch

from src.data import ManifestDataset
from src.evaluation import RATES, _scores, evaluate
from src.explain import attention_maps, explanation_method, score_maps
from src.extraction import encode
from src.occlusion import ranked_region_masks, replace_regions


def evaluate_explanations(model, bundle, clean, calibration, checkpoint_hash, *, score=False):
    method = explanation_method(model, score=score)
    percent, seed, repeats = 20, 42, 5
    databases = defaultdict(dict)
    deltas = defaultdict(dict)
    coverage = {}
    for database, protocol in bundle["databases"].items():
        reference = clean["databases"][database]
        gallery = reference["gallery"]["embeddings"]
        original_scores, original_pairs, genuine = _scores(reference)
        # Deterministic identity tie order matches the standard evaluator.
        order = sorted(range(len(gallery)), key=reference["gallery"]["identities"].__getitem__)
        nearest = torch.tensor(order)[original_scores[:, order].argmax(1)]
        probes = ManifestDataset(protocol["probes"]["rows"], bundle["data_root"], model.preprocessing)
        size = min(4, model.extraction_batch_size or 4)
        masked = defaultdict(list)
        percentages = []
        for start in range(0, len(probes), size):
            stop = min(start + size, len(probes))
            samples = [probes.sample(i) for i in range(start, stop)]
            images = torch.stack([sample["image"] for sample in samples])
            content = torch.stack([sample["content_mask"] for sample in samples])
            keys = [sample["sample_key"] for sample in samples]
            if score:
                maps = score_maps(model, images, gallery[nearest[start:stop]], keys=keys, content_masks=content)
            else:
                _, maps, _ = attention_maps(model, images, keys=keys, content_masks=content)
            batch_masks = defaultdict(list)
            for ranking, mask, sample in zip(maps, content, samples):
                for key, region in ranked_region_masks(ranking, mask, percent=percent, seed=seed,
                                                       sample_key=sample["sample_key"], repeats=repeats):
                    batch_masks[key].append(region)
                    if key == "top":
                        percentages.append(100 * int(region.sum()) / int(mask.sum()))
            for key, regions in batch_masks.items():
                regions = torch.stack(regions)
                for fill in ("zero", "blur"):
                    masked[fill, key].append(encode(model, replace_regions(images, regions, content, fill),
                                                    size, keys=keys, content_masks=content))
        coverage[database] = {"min": min(percentages), "max": max(percentages),
                              "mean": sum(percentages) / len(percentages)}

        for condition, chunks in masked.items():
            variant = {**reference, "probes": {**reference["probes"], "embeddings": torch.cat(chunks)}}
            databases[condition][database] = variant
            scores, pairs, _ = _scores(variant)
            difference = pairs - original_pairs
            indices = torch.arange(len(nearest))
            deltas[condition][database] = {
                "genuine_mean": float(difference[genuine].mean()) if genuine.any() else None,
                "impostor_mean": float(difference[~genuine].mean()) if (~genuine).any() else None,
                "fixed_clean_match_mean": float((scores - original_scores)[indices, nearest].mean()),
            }

    results = {"zero": {}, "blur": {}}
    for (fill, key), variants in databases.items():
        result = evaluate({**clean, "databases": variants}, calibration, checkpoint_hash,
                          include_curves=False)
        results[fill][key] = {"macro": result["macro"], "databases": result["databases"],
                              "score_delta_by_database": deltas[fill, key]}
    for fill in results.values():
        random_macros = [fill[f"random_{repeat}"]["macro"] for repeat in range(repeats)]
        fill["random_mean_macro"] = {}
        for metric in RATES:
            values = [macro[metric] for macro in random_macros if macro[metric] is not None]
            fill["random_mean_macro"][metric] = sum(values) / len(values) if values else None
    return {"method": method, "score_target": "nearest_clean_gallery_embedding" if score else None,
            "requested_percent": percent, "covered_percent": coverage,
            "random_seed": seed, "random_repeats": repeats, "grid": [14, 14],
            "region_ranking": "mean_over_valid_pixels", "fills": results}
