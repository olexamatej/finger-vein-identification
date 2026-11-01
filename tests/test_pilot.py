"""The YAML pilot exercises shared manifest construction and validation-only resume."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from src.config import load_config
from src.pilot import run_pilot
from test_data import fixture


class PilotTests(unittest.TestCase):
    def test_manifest_pilot_resumes_calibrates_enrolls_and_matches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, config = fixture(root)
            config["parameter_gate"]["enabled"] = False
            config["preprocessing"]["augmentation"]["enabled"] = False
            config["training"].update(max_epochs=3, head_warmup_epochs=0, identities_per_batch=2,
                acquisitions_per_identity=2, batches_per_epoch=1, validation_interval=2)
            config["protocol"].update(output_dir=str(root/"protocols"), target_fmr=.25,
                gallery_sessions={"fv_usm":"1"}, probe_sessions={"fv_usm":"2"},
                max_people_per_database=2, max_probes_per_identity=1)
            # A short integration budget; the real overfit preset retains its strict targets.
            config["pilot"] = {"database":"fv_usm", "pause_after_epochs":1,
                "max_cross_entropy":10.0, "min_training_accuracy":0.0,
                "output_dir":str(root/"reports")}
            path = root/"pilot.yaml"
            path.write_text(yaml.safe_dump(config))
            report = run_pilot(load_config(path), root/"run")
            self.assertTrue(report["overfit_passed"])
            self.assertFalse(report["test_evaluation_run"])
            self.assertTrue(report["matching_completed"])
            self.assertEqual(report["epochs"], 3)
            self.assertEqual(report["updates"], 3)
            self.assertEqual(report["training_images"], 4)
            self.assertEqual(report["training_classes"], 2)
            saved = torch.load(root/"run/latest.pt", weights_only=True)
            self.assertEqual(saved["epoch"], 2)
            self.assertEqual(len(saved["class_mapping"]), 2)
            provenance = saved["config"]["data_provenance"]
            self.assertIn("pilot_rows_id", provenance)
            audits = list((root/"artifacts").glob("*/audit.json"))
            self.assertEqual(len(audits), 1)  # No discarded full-pool loader/artifacts.
            audit = json.loads(audits[0].read_text())
            self.assertEqual(audit["training_classes"], 2)
            self.assertEqual(audit["provenance"], provenance)
            result_dir = root/"reports/run"
            calibration = json.loads((result_dir/"calibration.json").read_text())
            for database in calibration["databases"].values():
                self.assertEqual(database["target_fmr"], .25)
            self.assertTrue((result_dir/"gallery.pt").is_file())
            self.assertEqual(json.loads((result_dir/"val-open.json").read_text())["split"], "val")


if __name__ == "__main__":
    unittest.main()
