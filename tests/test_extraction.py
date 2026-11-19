"""Public extraction and CLI calibration contracts on offline image fixtures."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts.evaluate import main as evaluate_cli
from src.checkpoints import load_model
from src.config import PROJECT_ROOT, extraction_override, load_config
from src.evaluation import embed_protocol, make_validator
from src.extraction import encode, encode_images
from src.inference import enroll_protocol
from src.occlusion import RectangleOcclusion
from src.protocols import load_protocol, prepare_protocols
from src.data import make_training_loader
from src.training import train
from test_data import fixture


class ExtractionTests(unittest.TestCase):
    def prepare(self, root):
        _, config = fixture(root)
        config["parameter_gate"]["enabled"] = False
        config["protocol"].update(target_fmr=.25, output_dir=str(root/"protocols"),
            gallery_sessions={"fv_usm": "1"}, probe_sessions={"fv_usm": "2"})
        config["runtime"]["extraction_batch_size"] = 3
        paths = prepare_protocols(config, ("val",))
        config, loader, _ = make_training_loader(config)
        train(config, loader, root/"run", stop_after=1)
        return root/"run/latest.pt", paths, config

    def test_cli_uses_checkpoint_fmr_and_explicit_override_and_loads_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, paths, config = self.prepare(root)
            bundle = load_protocol(paths["val-closed"], config)
            self.assertEqual(make_validator(bundle, config["protocol"]["target_fmr"]).metadata["target_fmr"], .25)
            for index, override in enumerate(([], ["--target-fmr", "0.5"])):
                output = root/f"calibration-{index}.json"
                with patch("scripts.evaluate.load_model", wraps=load_model) as loading, contextlib.redirect_stdout(io.StringIO()):
                    evaluate_cli(["--mode", "calibrate", "--split", "val", "--checkpoint", str(checkpoint),
                        "--input", str(paths["val-closed"]), "--output", str(output), *override])
                self.assertEqual(loading.call_count, 1)
                result = json.loads(output.read_text())
                self.assertEqual(result["extraction_batch_size"], 3)
                for database in result["databases"].values():
                    self.assertEqual(database["target_fmr"], .25 if not override else .5)
                    self.assertLessEqual(database["achieved_fmr"], database["target_fmr"])

    def test_probe_occlusion_cli_keeps_clean_metrics_and_calibration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, paths, _ = self.prepare(root)
            args = ["--split", "val", "--checkpoint", str(checkpoint), "--input", paths["val-open"]]
            calibration = root / "calibration.json"
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate_cli(["--mode", "calibrate", "--split", "val", "--checkpoint", str(checkpoint),
                              "--input", paths["val-closed"], "--output", str(calibration)])
                evaluate_args = ["--mode", "evaluate", "--calibration", str(calibration), *args]
                evaluate_cli([*evaluate_args, "--output", str(root / "clean.json")])
                evaluate_cli([*evaluate_args, "--output", str(root / "masked.json"),
                              "--occlusion-percent", "25", "--occlusion-rectangles", "4"])
            result = json.loads((root / "masked.json").read_text())
            occlusion = result.pop("occlusion")
            self.assertEqual(result, json.loads((root / "clean.json").read_text()))
            self.assertEqual(len(occlusion["placements"]), 5)
            for placement in occlusion["placements"]:
                for db, metrics in placement["databases"].items():
                    self.assertEqual(metrics["threshold"], result["databases"][db]["threshold"])
                    self.assertAlmostEqual(placement["covered_percent"][db]["mean"], 25, delta=2)

    def test_rectangles_mask_only_content_and_are_reproducible(self):
        geometry = {"padding_ltrb": [3, 2, 3, 2], "resized_size": [40, 20]}
        content = torch.zeros(1, 24, 46, dtype=torch.bool)
        content[:, 2:22, 3:43] = True
        occlusion = RectangleOcclusion(25, 4)
        images = [torch.ones(3, 24, 46) for _ in range(3)]
        for image, placement in zip(images, (0, 0, 1)):
            covered = occlusion.apply(image, content, geometry, "probe-key", placement)
            self.assertAlmostEqual(covered, 25, delta=2)
            self.assertEqual(covered, 100 * int((image[0] == 0).sum()) / 800)
            self.assertTrue((image[:, ~content[0]] == 1).all())
        torch.testing.assert_close(images[0], images[1])
        self.assertFalse(torch.equal(images[0], images[2]))

    def test_single_pixel_high_content_respects_requested_area(self):
        geometry = {"padding_ltrb": [0, 1, 0, 1], "resized_size": [224, 1]}
        content = torch.zeros(1, 3, 224, dtype=torch.bool)
        content[:, 1] = True
        for count in (1, 4):
            with self.subTest(count=count):
                image = torch.ones(3, 3, 224)
                covered = RectangleOcclusion(10, count).apply(image, content, geometry, "thin-probe", 0)
                self.assertAlmostEqual(covered, 10, delta=1)
                self.assertTrue((image[:, ~content[0]] == 1).all())

    def test_legacy_checkpoint_uses_shared_default_and_overrides_remain_bounded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, _, _ = self.prepare(root)
            saved = torch.load(checkpoint, weights_only=True)
            saved["config"]["runtime"].pop("extraction_batch_size")
            legacy = root/"legacy.pt"
            torch.save(saved, legacy)
            default = load_config(PROJECT_ROOT/"configs/experiments/deit_tiny.yaml")["runtime"]["extraction_batch_size"]
            images = torch.randn(default+1, 3, 224, 224, generator=torch.Generator().manual_seed(1))
            modern, _ = load_model(checkpoint)
            self.assertEqual(modern.extraction_batch_size, 3)
            reference = encode(modern, images)
            for source, override, expected, count in ((legacy, None, default, len(images)),
                    (checkpoint, 2, 2, 7), (legacy, 2, 2, 7)):
                with self.subTest(source=source.name, override=override):
                    model, _ = load_model(source, extraction_batch_size=override)
                    self.assertEqual(model.extraction_batch_size, expected)
                    with patch.object(model, "encode", wraps=model.encode) as encoding:
                        actual = encode(model, images[:count])
                    sizes = [len(call.args[0]) for call in encoding.call_args_list]
                    self.assertLessEqual(max(sizes), expected)
                    self.assertEqual(sum(sizes), count)
                    self.assertGreater(len(sizes), 1)
                    torch.testing.assert_close(actual, reference[:count], atol=1e-5, rtol=1e-5)

    def test_invalid_checkpoint_and_explicit_batch_sizes_fail_before_model_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, _, _ = self.prepare(root)
            for invalid in (0, -1, True, 1.0, "3", float("nan")):
                with self.subTest(override=invalid), patch("src.checkpoints.build_model") as factory:
                    with self.assertRaisesRegex(ValueError, "runtime.extraction_batch_size"):
                        load_model(checkpoint, extraction_batch_size=invalid)
                    factory.assert_not_called()
            saved = torch.load(checkpoint, weights_only=True)
            malformed = root/"malformed.pt"
            for invalid in (None, 0, -1, True, 1.0, "3", float("nan")):
                saved["config"]["runtime"]["extraction_batch_size"] = invalid
                torch.save(saved, malformed)
                for override in (None, 2):
                    with self.subTest(saved=invalid, override=override), patch("src.checkpoints.build_model") as factory:
                        with self.assertRaisesRegex(ValueError, "runtime.extraction_batch_size"):
                            load_model(malformed, extraction_batch_size=override)
                        factory.assert_not_called()

    def test_yaml_batch_size_controls_all_extraction_without_changing_embeddings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, paths, config = self.prepare(root)
            bundle = load_protocol(paths["val-closed"], config)
            outputs = []
            for size in (1, 3):
                overlay = root/f"batch-{size}.yaml"
                overlay.write_text(f"runtime:\n  extraction_batch_size: {size}\n")
                actual_size = extraction_override([overlay])
                model, _ = load_model(checkpoint, extraction_batch_size=actual_size)
                with patch.object(model, "encode", wraps=model.encode) as encoding:
                    embedded = embed_protocol(model, bundle)
                    images = [root/r["path"] for r in bundle["databases"]["fv_usm"]["gallery"]["rows"]]
                    raw = encode_images(model, images)
                sizes = [len(call.args[0]) for call in encoding.call_args_list]
                self.assertTrue(sizes)
                self.assertLessEqual(max(sizes), size)
                self.assertEqual(max(sizes), size)
                with patch("src.inference.load_model", return_value=(model, {"config": config})) as loading:
                    with patch.object(model, "encode", wraps=model.encode) as enrollment_encoding:
                        gallery = enroll_protocol(checkpoint, paths["val-closed"], root/f"gallery-{size}.pt",
                                                  "fv_usm", extraction_batch_size=actual_size)
                self.assertEqual(loading.call_count, 1)
                self.assertLessEqual(max(len(c.args[0]) for c in enrollment_encoding.call_args_list), size)
                outputs.append((embedded, raw, gallery))
            for database in bundle["databases"]:
                for part in ("gallery", "probes"):
                    torch.testing.assert_close(outputs[0][0]["databases"][database][part]["embeddings"],
                        outputs[1][0]["databases"][database][part]["embeddings"], atol=1e-5, rtol=1e-5)
            for index in (1, 2):
                torch.testing.assert_close(outputs[0][index]["embeddings"], outputs[1][index]["embeddings"], atol=1e-5, rtol=1e-5)
            invalid = root/"invalid.yaml"
            invalid.write_text("runtime:\n  extraction_batch_size: 2\nmodel:\n  input_size: 288\n")
            with self.assertRaisesRegex(ValueError, "only runtime.extraction_batch_size"):
                extraction_override([invalid])


if __name__ == "__main__":
    unittest.main()
