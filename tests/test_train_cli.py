"""Production training accepts frozen JSON protocols and keeps validation on resume."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from scripts.train import main as train_cli
from src.protocols import prepare_protocols
from test_data import fixture


class TrainCLITests(unittest.TestCase):
    def test_tensor_validation_and_calibration_formats_fail_before_loading_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tensor = root/"validation.pt"
            torch.save({"split":"val", "databases":{}}, tensor)
            for options, flag in ((["--validation", str(tensor)], "--validation"),
                    (["--validation", "frozen.json", "--calibration-protocol", str(tensor)], "--calibration-protocol")):
                with self.subTest(flag=flag), patch("scripts.train.load_config") as config_loader:
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                        train_cli(["--config", "missing.yaml", "--output", str(root/"run"), *options])
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(flag+" requires a frozen JSON protocol", stderr.getvalue())
                    config_loader.assert_not_called()

    def test_json_training_and_resolved_resume_require_actual_validator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, config = fixture(root)
            config["parameter_gate"]["enabled"] = False
            config["protocol"].update(output_dir=str(root/"protocols"),
                gallery_sessions={"fv_usm":"1"}, probe_sessions={"fv_usm":"2"})
            paths = prepare_protocols(config, ("val",))
            path = root/"config.yaml"
            path.write_text(yaml.safe_dump(config))
            output = root/"run"
            validation = ["--validation", str(paths["val-closed"]),
                          "--calibration-protocol", str(paths["val-closed"])]
            with contextlib.redirect_stdout(io.StringIO()):
                train_cli(["--config", str(path), "--output", str(output), *validation])
            self.assertTrue((output/"best.pt").is_file())
            saved = torch.load(output/"latest.pt", weights_only=True)
            self.assertTrue(all("validation" in row for row in saved["history"]))
            args = ["--config", str(output/"resolved-config.yaml"), "--output", str(output),
                    "--resume", str(output/"latest.pt")]
            with self.assertRaisesRegex(ValueError, "actual matching validator"):
                train_cli(args)
            with contextlib.redirect_stdout(io.StringIO()):
                train_cli([*args, *validation])
            resumed = torch.load(output/"latest.pt", weights_only=True)
            self.assertEqual(resumed["config"]["validation"], saved["config"]["validation"])
            malformed = root/"not-json.json"
            malformed.write_text("not a JSON protocol")
            for options in (["--validation", str(malformed)],
                    ["--validation", str(paths["val-closed"]), "--calibration-protocol", str(malformed)]):
                stderr = io.StringIO()
                with self.subTest(options=options), contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    train_cli(["--config", str(path), "--output", str(root/"unused"), *options])
                self.assertEqual(error.exception.code, 2)
                self.assertIn("must contain valid JSON", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
