"""Regression checks for the optional Lee-style finger mask."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch
import yaml

from src.checkpoints import load_model
from src.config import PROJECT_ROOT, load_config
from src.extraction import encode_images
from src.lee_mask import lee_mask
from src.models import build_model
from src.preprocessing import prepare_image, preprocessing_id


class LeeMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_locates_both_edge_polarities_with_no_coordinate_change(self):
        pixels = np.full((60, 126), 20, dtype=np.uint8)
        pixels[13:46] = 175
        expected = pixels == 175
        parameters = dict(filter_height=4, filter_width=40, min_edge_strength=.02, min_valid_fraction=.8)
        for image in (pixels, 255 - pixels):
            for orientation in (0, 1):
                with self.subTest(portrait=orientation, dark_finger=image[30, 0] < image[0, 0]):
                    np.testing.assert_array_equal(lee_mask(np.rot90(image, orientation), **parameters),
                                                  np.rot90(expected, orientation))

    def test_fallback_keeps_the_unmasked_input_and_identity_override_is_compatible(self):
        config_path = PROJECT_ROOT / "configs/experiments/deit_tiny.yaml"
        base = load_config(config_path)["preprocessing"]
        disabled = load_config(config_path, {"preprocessing": {"lee_mask": {"background_gain": 1}}})["preprocessing"]
        enabled = load_config(config_path, {"preprocessing": {"lee_mask": {}}})["preprocessing"]
        self.assertEqual(base, disabled)
        self.assertNotEqual(preprocessing_id(base), preprocessing_id(enabled))
        for invalid in (True, {"filter_height": 3}, {"filter_width": 0},
                        {"min_edge_strength": 0}, {"min_valid_fraction": 1.1}, {"background_gain": -1}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "preprocessing.lee_mask"):
                load_config(config_path, {"preprocessing": {"lee_mask": invalid}})
        for image in (Image.new("L", (126, 60), 90), Image.new("L", (18, 5), 90)):
            unmasked, content, _ = prepare_image(image, base)
            masked, masked_content, geometry = prepare_image(image, enabled)
            torch.testing.assert_close(masked, unmasked, rtol=0, atol=0)
            torch.testing.assert_close(masked_content, content)
            self.assertEqual(geometry["lee_mask"], {"applied": False, "foreground_fraction": None})

    def test_auto_roi_matches_existing_presets_and_can_be_disabled(self):
        model = PROJECT_ROOT / "configs/experiments/deit_tiny.yaml"
        preset = PROJECT_ROOT / "configs/preprocessing/lee_mask.yaml"
        legacy = load_config(model, {"preprocessing": {"lee_mask": {}}})["preprocessing"]
        automatic = load_config(model, overlays=[preset])["preprocessing"]
        self.assertEqual(automatic, legacy)
        self.assertEqual(preprocessing_id(automatic), preprocessing_id(legacy))
        custom = load_config(model, {"preprocessing": {
            "roi": {"mode": "auto", "filter_width": 24, "background_gain": .2},
        }})["preprocessing"]
        self.assertEqual(custom["lee_mask"]["filter_width"], 24)
        self.assertEqual(custom["lee_mask"]["background_gain"], .2)
        with self.assertRaisesRegex(ValueError, "preprocessing.roi"):
            load_config(model, {"preprocessing": {"roi": {"mode": "auto", "filter_height": 3}}})
        disabled = load_config(model, {"preprocessing": {"roi": None}}, overlays=[preset])
        self.assertEqual(disabled["preprocessing"], load_config(model)["preprocessing"])
        with TemporaryDirectory() as directory:
            resolved = Path(directory) / "resolved.yaml"
            saved = load_config(model, overlays=[preset])
            resolved.write_text(yaml.safe_dump(saved))
            box = [.1, .2, .9, .8]
            fixed = load_config(resolved, {"preprocessing": {"roi": box}})["preprocessing"]
            self.assertEqual(fixed["roi"], box)
            self.assertNotIn("lee_mask", fixed)
            self.assertNotIn("roi", load_config(resolved, overlays=[preset])["preprocessing"])

    def test_checkpoint_and_shared_preprocessing_work_for_all_three_models(self):
        pixels = np.full((60, 126), 20, dtype=np.uint8)
        pixels[13:46] = 175
        image = Image.fromarray(pixels)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path, checkpoint = root / "probe.png", root / "checkpoint.pt"
            image.save(path)
            for name in ("deit_tiny", "shvit_s1", "convnext_femto"):
                with self.subTest(model=name):
                    config = load_config(PROJECT_ROOT / f"configs/experiments/{name}.yaml", {
                        "model": {"initialization": "scratch", "embedding_dim": 8},
                        "preprocessing": {"roi": "auto", "augmentation": {"enabled": False}},
                    })
                    prep = config["preprocessing"]
                    baseline = {key: value for key, value in prep.items() if key != "lee_mask"}
                    old, old_content, _ = prepare_image(image, baseline)
                    prepared, content, geometry = prepare_image(image, prep, training=True)
                    self.assertTrue(geometry["lee_mask"]["applied"])
                    self.assertEqual(geometry["lee_mask"]["foreground_fraction"], .55)
                    torch.testing.assert_close(content, old_content)
                    torch.testing.assert_close(prepared[:, 112, 112], old[:, 112, 112])
                    self.assertTrue((prepared[:, 67, :] == 0).all())
                    self.assertTrue((old[:, 67, :] != 0).any())
                    model = build_model(config["model"], preprocessing=prep)
                    torch.save({"config": config, "model": model.state_dict()}, checkpoint)
                    loaded, _ = load_model(checkpoint)
                    result = encode_images(loaded, [path])
                    with torch.inference_mode():
                        torch.testing.assert_close(result["embeddings"], loaded.encode(prepared[None]))
                    self.assertEqual(result["preprocessing_id"], preprocessing_id(prep))
                    self.assertEqual(result["geometry"][0], geometry)


if __name__ == "__main__":
    unittest.main()
