"""Letterbox geometry and a paired, frozen validation experiment."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
import yaml

from scripts.audit_padding import main
from src.checkpoints import load_model
from src.config import validate_config
from src.data import make_training_loader
from src.evaluation import calibrate, embed_protocol, evaluate, make_validator, write_result
from src.explain import score_maps
from src.extraction import encode
from src.padding_audit import mask_geometry
from src.protocols import load_protocol, prepare_protocols
from src.training import train
from test_data import fixture, write_manifest


class PaddingAuditTests(unittest.TestCase):
    def test_input_sensitivity_can_show_zero_pixels(self):
        class TestExtractor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.offset = torch.nn.Parameter(torch.ones(1))
                self.backbone = torch.nn.Identity()

            def encode(self, images, **kwargs):
                averages = images[:, 0].mean(dim=(1, 2))
                return torch.nn.functional.normalize(torch.stack([averages, self.offset.expand_as(averages)], dim=1))

        image = torch.zeros(1, 3, 4, 4)
        ranking, sensitivity = score_maps(TestExtractor(), image, torch.tensor([[1., 0.]]),
                                          with_input_gradient=True)
        self.assertEqual(int(ranking.count_nonzero()), 0)
        self.assertTrue((sensitivity > 0).all())

    def test_measure_reports_both_resolutions_and_real_content_masks(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            _, config = fixture(root)
            model_yaml = root / "resolved.yaml"
            model_yaml.write_text(yaml.safe_dump(config))
            output = root / "geometry"
            main(["measure", "--config", str(model_yaml), "--samples-per-database", "3", "--output", str(output)])
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(set(report["resolutions"]), {"224", "288"})
            for size, total in ((224, 196), (288, 324)):
                source = report["resolutions"][str(size)]["databases"]["fv_usm"]
                self.assertEqual(source["samples"], 3)
                self.assertAlmostEqual(source["statistics"]["padded_fraction"]["mean"], 1 - round(size / 3) / size)
                self.assertEqual(source["statistics"]["total_patches"]["mean"], total)
                overlay = next(iter(source["overlays"]))
                with Image.open(output / overlay) as png:
                    self.assertEqual(png.size, (size, size))
                checks = source["overlays"][overlay]["mask_checks"]
                self.assertEqual(len(checks["rectangles"]), 8)
                self.assertEqual(set(checks["deletion"]["achieved_percent"]),
                                 {"top", "bottom", *(f"random_{i}" for i in range(5))})
            mask = torch.zeros(1, 32, 32, dtype=torch.bool)
            mask[:, :9, :] = True
            self.assertEqual(mask_geometry(mask, 16)["fully_padded_patches"], 2)
            self.assertEqual(mask_geometry(mask, 16)["boundary_patches"], 2)

    def test_trained_288_pilot_keeps_content_protocol_and_calibration_fixed(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            rows, config = fixture(root)
            # Four validation people per database allow disjoint selection and calibration.
            for row in rows:
                if row["subject"] in ("6", "7"):
                    row["split"] = "val"
            write_manifest(root, rows)
            config["model"]["input_size"] = 288
            config["preprocessing"].pop("input_size")
            config["protocol"].update(output_dir=str(root / "protocols"),
                                      validation_calibration_fraction=.5, target_fmr=.25,
                                      gallery_sessions={"fv_usm": "1"}, probe_sessions={"fv_usm": "2"})
            config["training"]["max_epochs"] = 1
            config["parameter_gate"]["enabled"] = False
            config, loader, _ = make_training_loader(validate_config(config))
            protocols = prepare_protocols(config, ("val", "test"))
            selection = load_protocol(protocols["val-selection-closed"], config)
            calibration_pool = load_protocol(protocols["val-calibration-closed"], config)
            train(config, loader, root / "pilot", validate=make_validator(selection, .25, calibration_pool))
            checkpoint = root / "pilot" / "best.pt"
            model, _ = load_model(checkpoint)
            closed = embed_protocol(model, selection)
            calibration = calibrate(embed_protocol(model, calibration_pool), model.checkpoint_sha256, .25)
            clean = evaluate(closed, calibration, model.checkpoint_sha256, include_curves=False, include_eer=False)
            calibration_path = root / "calibration.json"
            write_result(calibration_path, calibration)
            output = root / "fill-probe"
            arguments = ["probe", "--checkpoint", str(checkpoint),
                         "--closed-protocol", protocols["val-selection-closed"], "--output", str(output)]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as error:
                main([*arguments, "--open-protocol", protocols["test-open"], "--calibration", str(calibration_path)])
            self.assertIn("open-set validation protocol", error.getvalue())
            different_policy = {**config, "protocol": {**config["protocol"], "max_probes_per_identity": 1}}
            different_open = prepare_protocols(different_policy, ("val",))["val-selection-open"]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as error:
                main([*arguments, "--open-protocol", different_open, "--calibration", str(calibration_path)])
            self.assertIn("same frozen pool and protocol policy", error.getvalue())
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as error:
                main([*arguments, "--open-protocol", protocols["val-selection-open"],
                      "--calibration-protocol", protocols["val-selection-closed"]])
            self.assertIn("matching closed-set validation calibration pool", error.getvalue())
            wrong_artifact = root / "wrong-calibration.json"
            write_result(wrong_artifact, calibrate(closed, model.checkpoint_sha256, .25))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as error:
                main([*arguments, "--open-protocol", protocols["val-selection-open"],
                      "--calibration", str(wrong_artifact)])
            self.assertIn("different validation calibration protocol", error.getvalue())
            self.assertFalse(output.exists())

            with patch("src.padding_audit.encode", wraps=encode) as encoded:
                main([*arguments, "--open-protocol", protocols["val-selection-open"],
                      "--calibration-protocol", protocols["val-calibration-closed"]])
            batches = [call.args[1] for call in encoded.call_args_list]
            for i in range(0, len(batches), 4):
                baseline = batches[i]
                for filled in batches[i + 1:i + 4]:
                    torch.testing.assert_close(filled[:, :, 96:192], baseline[:, :, 96:192], atol=0, rtol=0)
                    self.assertFalse(torch.equal(filled[:, :, :96], baseline[:, :, :96]))
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(json.loads((output / "calibration.json").read_text()), calibration)
            self.assertEqual(report["protocol_ids"]["closed"], selection["protocol_id"])
            for kind, protocol in report["protocols"].items():
                fills = protocol["fills"]
                self.assertEqual(set(fills), {"baseline", "black", "midgray", "white"})
                for result in fills.values():
                    self.assertEqual(result["calibration_sha256"], clean["calibration_sha256"])
                    self.assertEqual(result["protocol_id"], fills["baseline"]["protocol_id"])
                    self.assertEqual(result["databases"]["fv_usm"]["threshold"],
                                     calibration["databases"]["fv_usm"]["threshold"])
                for name in ("black", "midgray", "white"):
                    metrics = fills[name]["databases"]["fv_usm"]
                    self.assertGreater(metrics["shifts"]["embedding_l2"]["max"], 0)
                    if kind == "open":
                        self.assertIsNotNone(metrics["shifts"]["fpir_delta"])
                        self.assertIsNotNone(metrics["shifts"]["dir_delta"])
            self.assertEqual(report["protocols"]["closed"]["fills"]["baseline"], clean)


if __name__ == "__main__":
    unittest.main()
