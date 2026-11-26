"""Regression checks for Lee-style finger edge localization and inscribed ROI cropping."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch
import yaml

from src.checkpoints import load_model
from src.config import PROJECT_ROOT, load_config
from src.explain import save_overlay
from src.extraction import encode_images
from src.lee_mask import lee_deskewed_roi, lee_inscribed_roi, lee_mask, mask_to_deskewed_roi
from src.models import build_model
from src.preprocessing import prepare_image, preprocessing_id
from src.roi_table import image_roi_key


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

    def test_inscribed_roi_crops_bright_finger_in_both_orientations_and_rejects_inverted(self):
        pixels = np.full((120, 200), 15, dtype=np.uint8)
        pixels[30:90, :] = 180
        # Bright vertical camera rails on far left/right edges should be trimmed away.
        pixels[:, :8] = 220
        pixels[:, -8:] = 220
        for portrait in (False, True):
            arr = np.rot90(pixels) if portrait else pixels
            crop, frac = lee_inscribed_roi(arr)
            self.assertIsNotNone(crop)
            self.assertGreater(frac, 0.25)
            l, t, r, b = crop
            cropped = arr[t:b, l:r]
            # Strictly inside the bright finger interior (no dark background, no rails).
            self.assertTrue((cropped == 180).all(), f"portrait={portrait}, crop={crop}, unique={np.unique(cropped)}")
        # Dark band in bright ROI (e.g. a vein inside MMCBNU) must be rejected under bright_foreground polarity.
        inverted = 255 - pixels
        crop_inv, frac_inv = lee_inscribed_roi(inverted, polarity="bright_foreground")
        self.assertIsNone(crop_inv)
        self.assertIsNone(frac_inv)

    def test_fallback_keeps_the_unmasked_input_and_identity_override_is_compatible(self):
        config_path = PROJECT_ROOT / "configs/experiments/deit_tiny.yaml"
        base = load_config(config_path, {"preprocessing": {"roi": None}})["preprocessing"]
        disabled = load_config(config_path, {"preprocessing": {"lee_mask": {"background_gain": 1}}})["preprocessing"]
        legacy_mask = load_config(config_path, {"preprocessing": {"lee_mask": {}}})["preprocessing"]
        auto_crop = load_config(config_path, {"preprocessing": {"roi": "auto"}})["preprocessing"]
        default_deskew = load_config(config_path)["preprocessing"]
        self.assertEqual(base, disabled)
        self.assertTrue(default_deskew["lee_mask"]["deskew"])
        self.assertNotEqual(preprocessing_id(base), preprocessing_id(legacy_mask))
        self.assertNotEqual(preprocessing_id(base), preprocessing_id(auto_crop))
        self.assertNotEqual(preprocessing_id(base), preprocessing_id(default_deskew))
        self.assertNotEqual(preprocessing_id(legacy_mask), preprocessing_id(auto_crop))
        for invalid in (True, {"filter_height": 3}, {"filter_width": 0},
                        {"min_edge_strength": 0}, {"min_valid_fraction": 1.1},
                        {"background_gain": -1}, {"output": "invalid"},
                        {"polarity": "wrong"}, {"horizontal_trim": 0.5},
                        {"vertical_inset": -0.1}, {"edge_percentile": 40},
                        {"only_views": []}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "preprocessing.lee_mask"):
                load_config(config_path, {"preprocessing": {"lee_mask": invalid}})
        for image in (Image.new("L", (126, 60), 90), Image.new("L", (18, 5), 90)):
            unmasked, content, _ = prepare_image(image, base)
            for settings in (legacy_mask, auto_crop, default_deskew):
                prepared, prepared_content, geometry = prepare_image(image, settings)
                torch.testing.assert_close(prepared, unmasked, rtol=0, atol=0)
                torch.testing.assert_close(prepared_content, content)
                self.assertEqual(geometry["lee_mask"], {"applied": False, "foreground_fraction": None})
                self.assertNotIn("crop_ltrb", geometry)

    def test_auto_roi_preset_and_only_views_gating_and_disable(self):
        model = PROJECT_ROOT / "configs/experiments/deit_tiny.yaml"
        preset = PROJECT_ROOT / "configs/preprocessing/lee_mask.yaml"
        automatic = load_config(model, overlays=[preset])["preprocessing"]
        self.assertEqual(automatic["lee_mask"]["output"], "crop")
        self.assertEqual(automatic["lee_mask"]["polarity"], "bright_foreground")
        self.assertEqual(automatic["lee_mask"]["only_views"], ["raw"])
        # Legacy background-zeroing mask remains accessible via explicit background_gain / output: mask.
        custom_mask = load_config(model, {"preprocessing": {
            "roi": {"mode": "auto", "filter_width": 24, "background_gain": .2},
        }})["preprocessing"]
        self.assertEqual(custom_mask["lee_mask"]["filter_width"], 24)
        self.assertEqual(custom_mask["lee_mask"]["background_gain"], .2)
        with self.assertRaisesRegex(ValueError, "preprocessing.roi"):
            load_config(model, {"preprocessing": {"roi": {"mode": "auto", "filter_height": 3}}})
        disabled = load_config(model, {"preprocessing": {"roi": None}}, overlays=[preset])
        self.assertNotIn("lee_mask", disabled["preprocessing"])
        self.assertEqual(disabled["preprocessing"], load_config(model, {"preprocessing": {"roi": None}})["preprocessing"])
        # View gating: raw is cropped, pre-cropped ROIs are skipped untouched.
        pixels = np.full((120, 200), 15, dtype=np.uint8)
        pixels[30:90, :] = 180
        image = Image.fromarray(pixels)
        base = load_config(model, {"preprocessing": {"roi": None}})["preprocessing"]
        base_tensor, base_mask, _ = prepare_image(image, base)
        roi_tensor, roi_mask, roi_geom = prepare_image(image, automatic, view="ROIs")
        torch.testing.assert_close(roi_tensor, base_tensor, rtol=0, atol=0)
        torch.testing.assert_close(roi_mask, base_mask)
        self.assertEqual(roi_geom["lee_mask"], {"applied": False, "foreground_fraction": None, "skipped_view": "ROIs"})
        self.assertNotIn("crop_ltrb", roi_geom)
        raw_tensor, raw_mask, raw_geom = prepare_image(image, automatic, view="raw")
        self.assertTrue(raw_geom["lee_mask"]["applied"])
        self.assertIn("crop_ltrb", raw_geom)
        self.assertGreater(int(raw_mask.sum()), 0)
        # Overlay projection back onto original image respects crop_ltrb.
        with TemporaryDirectory() as directory:
            src_path = Path(directory) / "src.png"
            out_path = Path(directory) / "overlay.png"
            image.save(src_path)
            save_overlay(src_path, torch.ones(4, 4), raw_mask, raw_geom, out_path)
            with Image.open(out_path) as ov:
                self.assertEqual(ov.size, image.size)
                diff = np.any(np.asarray(ov) != np.asarray(image.convert("RGB")), axis=-1)
                l, t, r, b = raw_geom["crop_ltrb"]
                self.assertFalse(diff[:t, :].any())
                self.assertFalse(diff[b:, :].any())
                self.assertFalse(diff[:, :l].any())
                self.assertFalse(diff[:, r:].any())
            resolved = Path(directory) / "resolved.yaml"
            saved = load_config(model, overlays=[preset])
            resolved.write_text(yaml.safe_dump(saved))
            box = [.1, .2, .9, .8]
            fixed = load_config(resolved, {"preprocessing": {"roi": box}})["preprocessing"]
            self.assertEqual(fixed["roi"], box)
            self.assertNotIn("lee_mask", fixed)
            self.assertNotIn("roi", load_config(resolved, overlays=[preset])["preprocessing"])

    def test_checkpoint_and_shared_preprocessing_work_for_all_three_models(self):
        pixels = np.full((120, 200), 20, dtype=np.uint8)
        pixels[26:94] = 175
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
                    prepared, content, geometry = prepare_image(image, prep, training=True)
                    self.assertTrue(geometry["lee_mask"]["applied"])
                    self.assertIn("crop_ltrb", geometry)
                    # Cropped ROI should contain only bright finger pixels (no dark 20-gray background inside mask).
                    expected_val = (175 / 255.0 - prep["mean"][0]) / prep["std"][0]
                    valid_pixels = prepared[0][content[0]]
                    self.assertAlmostEqual(float(valid_pixels.min()), expected_val, places=3)
                    model = build_model(config["model"], preprocessing=prep)
                    torch.save({"config": config, "model": model.state_dict()}, checkpoint)
                    loaded, _ = load_model(checkpoint)
                    result = encode_images(loaded, [path])
                    with torch.inference_mode():
                        torch.testing.assert_close(result["embeddings"], loaded.encode(prepared[None]))
                    self.assertEqual(result["preprocessing_id"], preprocessing_id(prep))
                    self.assertEqual(result["geometry"][0], geometry)

    def test_horizontal_orientation_rotates_portrait_and_aligns_overlay(self):
        portrait = Image.new("L", (40, 120), 30)
        # Put a bright patch in the upper half of the portrait image.
        arr = np.asarray(portrait).copy()
        arr[:40, :] = 200
        portrait = Image.fromarray(arr)
        cfg_horiz = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml")["preprocessing"]
        cfg_none = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml",
                               {"preprocessing": {"orientation": "none"}})["preprocessing"]
        self.assertEqual(cfg_horiz["orientation"], "horizontal")
        self.assertNotIn("orientation", cfg_none)
        self.assertNotEqual(preprocessing_id(cfg_horiz), preprocessing_id(cfg_none))
        _, mask_h, geom_h = prepare_image(portrait, cfg_horiz)
        self.assertTrue(geom_h["rotated_horizontal"])
        self.assertGreater(geom_h["resized_size"][0], geom_h["resized_size"][1])
        # Landscape images are untouched.
        _, _, geom_l = prepare_image(Image.new("L", (120, 40), 30), cfg_horiz)
        self.assertNotIn("rotated_horizontal", geom_l)
        # Overlay rotates heatmap back to original portrait dimensions.
        with TemporaryDirectory() as tmp:
            src_path, out_path = Path(tmp) / "p.png", Path(tmp) / "ov.png"
            portrait.save(src_path)
            save_overlay(src_path, torch.ones(4, 4), mask_h, geom_h, out_path)
            with Image.open(out_path) as ov:
                self.assertEqual(ov.size, portrait.size)

    def test_fix1_deskewed_lee_recovers_tilt_and_increases_interior_height(self):
        # Construct a synthetic bright finger tilted downward (+10 deg) inside a dark frame.
        base = np.full((160, 260), 15, dtype=np.uint8)
        base[52:108, :] = 180
        tilted = np.asarray(
            Image.fromarray(base, mode="L").rotate(-10.0, resample=Image.Resampling.BILINEAR, fillcolor=15)
        )
        axis_crop, _ = lee_inscribed_roi(tilted, edge_percentile=85.0, vertical_inset=0.04)
        deskew_crop, angle, frac = lee_deskewed_roi(tilted, edge_percentile=70.0, vertical_inset=0.01)
        self.assertIsNotNone(axis_crop)
        self.assertIsNotNone(deskew_crop)
        # Finger tilted downward left-to-right requires positive CCW deskew angle near +10 deg.
        self.assertAlmostEqual(angle, 10.0, delta=2.0)
        axis_h = axis_crop[3] - axis_crop[1]
        deskew_h = deskew_crop[3] - deskew_crop[1]
        self.assertGreater(deskew_h, axis_h + 15)
        self.assertGreater(frac, 0.25)
        # Preset config matches base default, differs from roi: None, records deskew_degrees, and renders overlay.
        model_cfg = PROJECT_ROOT / "configs/experiments/deit_tiny.yaml"
        preset = PROJECT_ROOT / "configs/preprocessing/lee_mask_deskewed.yaml"
        prep = load_config(model_cfg, overlays=[preset])["preprocessing"]
        self.assertTrue(prep["lee_mask"]["deskew"])
        self.assertEqual(prep["lee_mask"]["edge_percentile"], 70.0)
        self.assertEqual(preprocessing_id(prep), preprocessing_id(load_config(model_cfg)["preprocessing"]))
        self.assertNotEqual(preprocessing_id(prep), preprocessing_id(load_config(model_cfg, {"preprocessing": {"roi": None}})["preprocessing"]))
        img = Image.fromarray(tilted, mode="L")
        tensor, content, geom = prepare_image(img, prep, view="raw")
        self.assertTrue(geom["lee_mask"]["applied"])
        self.assertAlmostEqual(geom["deskew_degrees"], angle, places=2)
        self.assertGreater(int(content.sum()), 0)
        # Aspect ratio clamp trims width without expanding outside finger.
        clamped_crop, _, _ = lee_deskewed_roi(tilted, target_aspect=2.0)
        self.assertLessEqual((clamped_crop[2] - clamped_crop[0]) / (clamped_crop[3] - clamped_crop[1]), 2.05)
        with TemporaryDirectory() as tmp:
            src_path, out_path = Path(tmp) / "tilted.png", Path(tmp) / "ov.png"
            img.save(src_path)
            save_overlay(src_path, torch.ones(4, 4), content, geom, out_path)
            with Image.open(out_path) as ov:
                self.assertEqual(ov.size, img.size)

    def test_fix2_mask_geometry_and_roi_table_lookup_sha_and_fallback(self):
        import json

        base = np.full((160, 260), 15, dtype=np.uint8)
        base[50:110, :] = 180
        tilted = np.asarray(
            Image.fromarray(base, mode="L").rotate(-8.0, resample=Image.Resampling.BILINEAR, fillcolor=15)
        )
        # Build a noisy mask with a background blob and an internal hole.
        mask = tilted > 100
        mask[5:15, 5:20] = True
        mask[76:84, 120:140] = False
        rec = mask_to_deskewed_roi(mask)
        self.assertIsNotNone(rec)
        self.assertAlmostEqual(rec["angle_degrees"], 8.0, delta=2.0)
        self.assertGreaterEqual(rec["mask_purity"], 0.98)

        img = Image.fromarray(tilted, mode="L")
        unseen = Image.fromarray(base, mode="L")
        with TemporaryDirectory() as tmp:
            table_path = Path(tmp) / "roi_table.json"
            payload = {"version": 1, "entries": {image_roi_key(img): rec}}
            table_path.write_text(json.dumps(payload), encoding="utf-8")

            model_cfg = PROJECT_ROOT / "configs/experiments/deit_tiny.yaml"
            cfg = load_config(model_cfg, {
                "model": {"initialization": "scratch", "embedding_dim": 8},
                "preprocessing": {
                    "roi": {"mode": "table", "path": str(table_path), "only_views": ["raw"], "fallback": "deskewed_lee"},
                    "augmentation": {"enabled": False},
                },
            })
            prep = cfg["preprocessing"]
            self.assertIn("roi_table", prep)
            self.assertNotIn("lee_mask", prep)
            self.assertNotEqual(preprocessing_id(prep), preprocessing_id(load_config(model_cfg)["preprocessing"]))

            # Hit on raw view applies deskew + crop from table.
            t_hit, m_hit, g_hit = prepare_image(img, prep, view="raw")
            self.assertEqual(g_hit["roi_table"]["source"], "table")
            self.assertTrue(g_hit["roi_table"]["applied"])
            self.assertEqual(g_hit["crop_ltrb"], rec["crop_ltrb"])
            self.assertAlmostEqual(g_hit["deskew_degrees"], rec["angle_degrees"], places=3)

            # Non-raw view is skipped untouched.
            t_skip, _, g_skip = prepare_image(img, prep, view="ROIs")
            self.assertFalse(g_skip["roi_table"]["applied"])
            self.assertEqual(g_skip["roi_table"]["skipped_view"], "ROIs")
            self.assertNotIn("crop_ltrb", g_skip)

            # Unseen raw image triggers deskewed_lee fallback.
            _, _, g_fb = prepare_image(unseen, prep, view="raw")
            self.assertEqual(g_fb["roi_table"]["source"], "fallback_lee_deskewed")
            self.assertTrue(g_fb["roi_table"]["applied"])

            # Checkpoint save/load round-trips roi_table and matches direct encode_images.
            ckpt_path = Path(tmp) / "ckpt.pt"
            img_path = Path(tmp) / "probe.png"
            img.save(img_path)
            model = build_model(cfg["model"], preprocessing=prep)
            torch.save({"config": cfg, "model": model.state_dict()}, ckpt_path)
            loaded, _ = load_model(ckpt_path)
            encoded = encode_images(loaded, [img_path])
            self.assertEqual(encoded["geometry"][0], g_hit)
            with torch.inference_mode():
                torch.testing.assert_close(encoded["embeddings"], loaded.encode(t_hit[None]))

            # Modifying the table invalidates the recorded SHA-256.
            table_path.write_text(json.dumps({"version": 1, "entries": {image_roi_key(img): {**rec, "angle_degrees": 0.0}}}),
                                  encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sha256"):
                load_config(model_cfg, {"preprocessing": {"roi_table": prep["roi_table"]}})


if __name__ == "__main__":
    unittest.main()
