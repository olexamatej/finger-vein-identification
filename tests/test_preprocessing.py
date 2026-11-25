"""Shared preprocessing parity, augmentation geometry, and image inference."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np
import torch

from src.checkpoints import load_model
from src.config import PROJECT_ROOT, load_config
from src.data import ManifestDataset, make_training_loader
from src.evaluation import embed_protocol
from src.explain import save_overlay
from src.inference import encode_images, enroll, match
from src.models import build_model
from src.preprocessing import prepare_image, prepare_images, preprocessing_id, resolve_preprocessing
from src.training import train


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def config(self):
        return load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml", {
            "model": {"initialization": "scratch", "num_classes": 2, "embedding_dim": 8, "kwargs": {"depth": 1}},
            "training": {"max_epochs": 1, "warmup_epochs": 0, "triplet_warmup_epochs": 0},
        })

    def test_grayscale_geometry_and_checkpoint_normalization_all_models(self):
        for name in ("deit_tiny", "shvit_s1", "convnext_femto"):
            for size in (224, 288):
                with self.subTest(model=name, size=size):
                    cfg = load_config(PROJECT_ROOT / f"configs/experiments/{name}.yaml", {"model": {"input_size": size}})
                    model = build_model({**cfg["model"], "initialization": "scratch"}, preprocessing=cfg["preprocessing"])
                    settings = resolve_preprocessing(cfg["model"], cfg["preprocessing"])
                    self.assertEqual(model.preprocessing, settings)
                    self.assertEqual(settings["mean"], list(model.backbone.pretrained_cfg["mean"]))
                    self.assertEqual(settings["std"], list(model.backbone.pretrained_cfg["std"]))
                    image = Image.new("RGB", (100, 50), (255, 0, 0))
                    tensor, mask, geometry = prepare_image(image, settings)
                    self.assertEqual(geometry["resized_size"], [size, size // 2])
                    self.assertEqual(int(mask.sum()), size * (size // 2))
                    self.assertTrue((tensor.masked_select(~mask.expand_as(tensor)) == 0).all())
                    for channel in range(3):
                        expected = (76 / 255 - settings["mean"][channel]) / settings["std"][channel]
                        self.assertAlmostEqual(float(tensor[channel, size // 2, size // 2]), expected, places=5)
                    # Evaluation/inference must neither consume RNG nor apply enabled augmentation.
                    state = torch.get_rng_state()
                    second = prepare_image(image, settings)
                    torch.testing.assert_close(tensor, second[0], rtol=0, atol=0)
                    torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)

    def test_training_translation_moves_content_mask_and_records_geometry(self):
        settings = copy.deepcopy(self.config()["preprocessing"])
        settings.pop("orientation", None)
        settings["augmentation"].update(rotation_degrees=0, brightness=0, contrast=0)
        with patch("src.preprocessing._uniform", side_effect=[0, 0, 0, .05, 0]):
            tensor, mask, geometry = prepare_image(Image.new("L", (20, 80), 128), settings, training=True)
        self.assertEqual(geometry["padding_ltrb"], [84, 0, 84, 0])
        self.assertEqual(geometry["affine"]["translation_xy"], [11, 0])
        self.assertEqual(int(mask.sum()), 224 * 56)
        self.assertTrue(mask[:, :, 95:151].all())
        self.assertFalse(mask[:, :, :95].any())
        self.assertFalse(mask[:, :, 151:].any())
        self.assertTrue((tensor.masked_select(~mask.expand_as(tensor)) == 0).all())

    def test_training_rotation_and_brightness_are_seeded_and_eval_is_unchanged(self):
        settings = self.config()["preprocessing"]
        image = Image.fromarray(np.arange(80 * 120, dtype=np.uint8).reshape(80, 120))
        torch.manual_seed(42)
        a = prepare_image(image, settings, training=True)
        torch.manual_seed(42)
        b = prepare_image(image, settings, training=True)
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
        self.assertEqual(a[2], b[2])
        self.assertLessEqual(abs(a[2]["affine"]["angle_degrees"]), 8)
        self.assertLessEqual(max(abs(v) for v in a[2]["affine"]["translation_xy"]), 18)
        self.assertNotEqual(a[2]["photometric"]["brightness"], 1)
        self.assertNotEqual(a[2]["photometric"]["contrast"], 1)
        self.assertTrue((a[0].masked_select(~a[1].expand_as(a[0])) == 0).all())
        deterministic = prepare_image(image, settings)
        self.assertFalse(torch.equal(a[0], deterministic[0]))
        self.assertEqual(deterministic[2]["affine"]["angle_degrees"], 0)
        self.assertEqual(deterministic[2]["photometric"]["brightness"], 1)

    def test_invalid_options_and_validation_augmentation_are_rejected(self):
        cfg = self.config()
        for options in ({"mean": [0, 0, 0]}, {"resize": "crop"},
                        {"augmentation": {"brightness": -1}}, {"clahe": True},
                        {"roi": [.9, 0, .1, 1]}, {"roi": [True, 0, 1, 1]},
                        {"intensity": {"mode": "fixed", "contrast": -1}},
                        {"intensity": {"mode": "autocontrast", "cutoff": 50}},
                        {"intensity": {"mode": "autocontrast", "brightness": 2}},
                        {"intensity": {"mode": "local_norm", "window": 20}},
                        {"intensity": {"mode": "local_norm", "window": 1}},
                        {"intensity": {"mode": "local_norm", "eps": 0}},
                        {"intensity": {"mode": "local_norm", "clip": 0}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                resolve_preprocessing(cfg["model"], options)
        with self.assertRaisesRegex(ValueError, "train rows"):
            ManifestDataset([{"split": "val"}], ".", cfg["preprocessing"], training=True)
        modified = copy.deepcopy(cfg["preprocessing"])
        modified["augmentation"]["brightness"] = .2
        self.assertEqual(preprocessing_id(cfg["preprocessing"]), preprocessing_id(modified))
        # local_norm equalizes bright vs dark illumination shifts on the same vein pattern.
        ln_prep = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml",
                              overlays=[PROJECT_ROOT / "configs/preprocessing/local_norm.yaml"])["preprocessing"]
        self.assertEqual(ln_prep["intensity"], {"mode": "local_norm", "window": 21, "eps": 0.03, "clip": 2.5})
        self.assertNotEqual(preprocessing_id(ln_prep), preprocessing_id(cfg["preprocessing"]))
        base_vein = np.full((60, 120), 140, dtype=np.float32)
        base_vein[26:34, :] = 100
        bright_session = Image.fromarray(np.clip(base_vein + 40, 0, 255).astype(np.uint8), mode="L")
        dark_session = Image.fromarray(np.clip(base_vein - 40, 0, 255).astype(np.uint8), mode="L")
        t_raw_b, m_b, _ = prepare_image(bright_session, cfg["preprocessing"])
        t_raw_d, _, _ = prepare_image(dark_session, cfg["preprocessing"])
        t_ln_b, m_ln, _ = prepare_image(bright_session, ln_prep)
        t_ln_d, _, _ = prepare_image(dark_session, ln_prep)
        raw_diff = float((t_raw_b - t_raw_d).abs()[m_b.expand_as(t_raw_b)].mean())
        ln_diff = float((t_ln_b - t_ln_d).abs()[m_ln.expand_as(t_ln_b)].mean())
        self.assertLess(ln_diff, raw_diff * 0.05)

    def test_roi_and_intensity_are_deterministic_and_identity_presets_keep_legacy_id(self):
        cfg = self.config()
        legacy = cfg["preprocessing"]
        identity = resolve_preprocessing(cfg["model"], {
            **legacy, "roi": [0, 0, 1, 1], "intensity": {"mode": "fixed", "contrast": 1},
        })
        self.assertEqual(identity, legacy)
        self.assertEqual(preprocessing_id(identity), preprocessing_id(legacy))
        image = Image.new("L", (8, 6), 15)
        image.paste(60, (2, 0, 4, 3))
        image.paste(120, (4, 0, 6, 3))
        for intensity, expected in (({"mode": "fixed", "brightness": 2}, (120, 240)),
                                    ({"mode": "autocontrast", "cutoff": 1}, (0, 255))):
            with self.subTest(intensity=intensity):
                options = {"roi": [.25, 0, .75, .5], "intensity": intensity,
                           "augmentation": {"enabled": False}}
                settings = resolve_preprocessing(cfg["model"], options)
                tensor, mask, geometry = prepare_image(image, settings, training=True)
                inference, _, _ = prepare_image(image, settings)
                torch.testing.assert_close(tensor, inference, rtol=0, atol=0)
                self.assertEqual(geometry["original_size"], [8, 6])
                self.assertEqual(geometry["crop_ltrb"], [2, 0, 6, 3])
                self.assertEqual(geometry["resized_size"], [224, 168])
                self.assertEqual(int(mask.sum()), 224 * 168)
                recovered = (tensor[0, 112, [30, 194]] * settings["std"][0] + settings["mean"][0]) * 255
                torch.testing.assert_close(recovered, torch.tensor(expected, dtype=torch.float32))
                self.assertNotEqual(preprocessing_id(settings), preprocessing_id(legacy))

    def test_overlay_is_mapped_back_to_the_roi_offset(self):
        cfg = self.config()
        settings = resolve_preprocessing(cfg["model"], {"roi": [.25, .5, .75, 1]})
        original = Image.new("RGB", (32, 24), (50, 50, 50))
        _, mask, geometry = prepare_image(original, settings)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            output = Path(directory) / "overlay.png"
            original.save(source)
            save_overlay(source, torch.tensor([[0., 1.], [0., 1.]]), mask, geometry, output)
            with Image.open(output) as overlay:
                self.assertEqual(overlay.size, original.size)
                changed = np.any(np.asarray(overlay) != np.asarray(original), axis=-1)
                self.assertFalse(changed[:12].any())
                self.assertFalse(changed[:, :8].any())
                self.assertFalse(changed[:, 24:].any())
                self.assertTrue(changed[18, 22])

    def test_dataset_and_raw_inference_match_and_checkpoint_restores_settings(self):
        # Reuse the manifest fixture; no real validation/test images are decoded.
        from test_data import fixture
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows, raw = fixture(root)
            raw["preprocessing"].update(roi=[.125, 0, .875, 1],
                                        intensity={"mode": "fixed", "brightness": 1.1, "contrast": 1.2})
            cfg, loader, _ = make_training_loader(raw)
            model, _ = train(cfg, loader, root / "run", stop_after=1)
            model, saved = load_model(root / "run/latest.pt")
            self.assertEqual(saved["preprocessing"], loader.dataset.preprocessing)
            self.assertEqual(saved["config"]["preprocessing"], model.preprocessing)
            training_rows = [r for r in rows if r["split"] == "train"]
            train_rows = [training_rows[0], training_rows[-1], training_rows[len(training_rows) // 2]]
            dataset = ManifestDataset(train_rows, root, model.preprocessing)
            paths = [root / r["path"] for r in train_rows]
            tensors, masks, geometry = prepare_images(paths, model.preprocessing)
            for i in range(3):
                sample = dataset.sample(i)
                torch.testing.assert_close(tensors[i], sample["image"], rtol=0, atol=0)
                torch.testing.assert_close(masks[i], sample["content_mask"], rtol=0, atol=0)
                self.assertEqual(geometry[i], sample["geometry"])
            encoded = encode_images(model, paths)
            self.assertEqual(encoded["content_masks"].shape, (3, 1, 224, 224))
            torch.testing.assert_close(encoded["embeddings"], model.encode(tensors), rtol=0, atol=0)
            checkpoint = root / "run/latest.pt"
            gallery = root / "gallery.pt"
            enroll(checkpoint, [(paths[:2], ["a", "b"])], gallery, database="fixture")
            results = match(checkpoint, paths[:2], gallery)
            self.assertEqual([r["identity"] for r in results], ["a", "b"])
            self.assertEqual(results[0]["preprocessing_id"], encoded["preprocessing_id"])
            self.assertEqual(results[0]["valid_content_pixels"], int(masks[0].sum()))
            with self.assertRaisesRegex(ValueError, "preprocessing_id"):
                match(checkpoint, paths[:1], gallery, preprocessing_id="wrong")
            changed = copy.deepcopy(raw)
            changed["preprocessing"]["augmentation"]["rotation_degrees"] = 2
            changed_cfg, changed_loader, _ = make_training_loader(changed)
            with self.assertRaisesRegex(ValueError, "preprocessing|fingerprint"):
                train(changed_cfg, changed_loader, root / "run", resume=checkpoint)
            bundle = {"split": "val", "protocol_id": "synthetic-raw-protocol",
                      "preprocessing_id": encoded["preprocessing_id"], "databases": {"fixture": {
                          "gallery": {"images": [str(p) for p in paths[:2]], "identities": ["a", "b"], "sample_keys": ["g0", "g1"]},
                          "probes": {"images": [str(paths[2])], "identities": ["a"], "sample_keys": ["p0"]},
                          "pairs": torch.tensor([[0, 0], [0, 1]])}}}
            embedded = embed_protocol(model, bundle)
            torch.testing.assert_close(embedded["databases"]["fixture"]["gallery"]["embeddings"], encoded["embeddings"][:2])


if __name__ == "__main__":
    unittest.main()
