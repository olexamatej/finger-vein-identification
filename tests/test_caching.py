import io
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.caching import read, write
from src.data import ManifestDataset, read_manifest
from src.explain import export_explanations
from src.extraction import extract
from src.models import build_model
from src.occlusion import RectangleOcclusion
from src.preprocessing import resolve_preprocessing
from test_data import fixture


def manifest_dataset(directory, name="sample"):
    rows, config = fixture(directory)
    config["model"].update(initialization="scratch", input_size=16, num_classes=None, embedding_dim=4)
    config["model"]["kwargs"]["depth"] = 1
    config["preprocessing"] = resolve_preprocessing(config["model"])
    selected = [row for row in read_manifest(config["data"])[0] if row["split"] == "train"][:2]
    dataset = ManifestDataset(selected, config["data"]["root"], config["preprocessing"])
    return dataset, config, directory / selected[0]["path"]


class CachingTests(unittest.TestCase):
    def test_preprocessing_and_occlusion_are_content_bound_and_reusable(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset, config, archive = manifest_dataset(Path(temp))
            cache = Path(temp) / "cache"
            with patch.dict(os.environ, {"FINGER_VEIN_CACHE": str(cache)}):
                clean = dataset.sample(0)
                second = dataset.sample(0)
                self.assertEqual(second["source_sha256"], clean["source_sha256"])
                self.assertTrue(torch.equal(clean["image"], second["image"]))
                clean["image"].zero_()  # hit payloads cannot mutate the immutable cache
                self.assertTrue(torch.equal(dataset.sample(0)["image"], second["image"]))
                before = {p.relative_to(cache): p.read_bytes() for p in cache.rglob("*.pt")}
                model = build_model(config["model"], preprocessing=config["preprocessing"], extraction_batch_size=1).eval()
                occlusion = RectangleOcclusion(20, 1)
                first = extract(model, dataset, occlusion=occlusion, placement=2, batch_size=1, profile=True)
                for key in ("preprocessing", "collation", "host_to_device", "model_encode", "device_to_host"):
                    self.assertIn(f"{key}_seconds", first["telemetry"])
                    self.assertGreaterEqual(first["telemetry"][f"{key}_seconds"], 0)
                with patch("src.occlusion.RectangleOcclusion.apply", side_effect=AssertionError("recomputed")):
                    repeat = extract(model, dataset, occlusion=occlusion, placement=2, batch_size=1)
                self.assertTrue(torch.equal(first["embeddings"], repeat["embeddings"]))
                after = {p.relative_to(cache): p.read_bytes() for p in cache.rglob("*.pt")}
                self.assertEqual(before | {key: value for key, value in after.items() if key not in before}, after)
                self.assertTrue(all(before[key] == after[key] for key in before))
            moved = archive.rename(Path(temp) / "moved.zip")
            with patch.dict(os.environ, {"FINGER_VEIN_CACHE": str(cache)}):
                with self.assertRaises(FileNotFoundError):  # missing original cannot hit an image cache
                    dataset.sample(0)

    def test_cache_cap_preserves_existing_entries_and_returns_copies(self):
        with tempfile.TemporaryDirectory() as temp:
            root, identity = Path(temp), {"source_sha256": "a", "preprocessing_id": "b"}
            self.assertTrue(write(root, 1, "preprocessed-v1", identity, {"value": torch.tensor([1.0])}))
            self.assertFalse(write(root, 1, "preprocessed-v1", {"source_sha256": "c"}, {"value": 2}))
            first = read(root, "preprocessed-v1", identity)
            first["value"].zero_()
            self.assertEqual(read(root, "preprocessed-v1", identity)["value"].item(), 1.0)
            self.assertIsNone(read(root, "preprocessed-v1", {"source_sha256": "a", "preprocessing_id": "different"}))
            path = next(root.rglob("*.pt"))
            payload = torch.load(path, weights_only=True)
            payload["identity"]["source_sha256"] = "forged"
            torch.save(payload, path)
            with self.assertRaises(ValueError):
                read(root, "preprocessed-v1", identity)

    def test_concurrent_writers_share_one_cache_slot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ready = Barrier(2)
            def publish(_):
                ready.wait(timeout=5)
                return write(root, 2, "preprocessed-v1", {"sample": 1}, {"value": 1})
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(publish, range(2))), [True, True])
            self.assertTrue(write(root, 2, "preprocessed-v1", {"sample": 2}, {"value": 2}))
            self.assertFalse(write(root, 2, "preprocessed-v1", {"sample": 3}, {"value": 3}))

    def test_explanations_reuse_bound_payload_without_changing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset, config, _ = manifest_dataset(root)
            image = root / "image.png"
            Image.new("RGB", (24, 12), 140).save(image)
            model = build_model(config["model"], preprocessing=config["preprocessing"], extraction_batch_size=1).eval()
            model.checkpoint_sha256 = "fixture-model-checkpoint"  # no scientific identity is inferred from this fake
            gallery = {"identity": "01_1", "cosine": 0.5}
            cache = root / "cache"
            with patch.dict(os.environ, {"FINGER_VEIN_CACHE": str(cache)}):
                first = export_explanations(model, [image], root / "first", targets=model.encode(torch.zeros(1, 3, 16, 16)),
                                            score_targets=[gallery])
                with patch("src.explain.score_maps", side_effect=AssertionError("recomputed")):
                    second = export_explanations(model, [image], root / "second", targets=model.encode(torch.zeros(1, 3, 16, 16)),
                                                 score_targets=[gallery], checkpoint_sha256="fixture-model-checkpoint")
            self.assertEqual(second[0]["cache"], "hit")
            self.assertEqual((root / "first/0000.png").read_bytes(), (root / "second/0000.png").read_bytes())
            a = torch.load(first[0]["data"], weights_only=True)
            b = torch.load(second[0]["data"], weights_only=True)
            self.assertTrue(torch.equal(a["ranking"], b["ranking"]))
            self.assertEqual(a["cache_identity"], b["cache_identity"])
            Image.new("RGB", (24, 12), 150).save(image)
            with patch.dict(os.environ, {"FINGER_VEIN_CACHE": str(cache)}):
                changed = export_explanations(model, [image], root / "changed", targets=model.encode(torch.zeros(1, 3, 16, 16)),
                                              score_targets=[gallery], checkpoint_sha256="fixture-model-checkpoint")
            self.assertEqual(changed[0]["cache"], "miss")


if __name__ == "__main__":
    unittest.main()
