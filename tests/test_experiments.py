"""Default matrix expansion and a restartable offline experiment study."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from scripts.evaluate import main as evaluate_cli
from scripts.reproduce_results import main
from src.config import PROJECT_ROOT
from src.data import make_training_loader
from src.evaluation import make_validator
from src.experiments import analysis_selected, build_plan, read_json, run_dir, study_protocols
from src.protocols import load_protocol
from src.training import train
from test_data import fixture


class StudyTests(unittest.TestCase):
    def test_default_matrix_has_75_ready_runs_and_6_pending_width_variants(self):
        path = PROJECT_ROOT / "configs/studies/finger_vein.yaml"
        plan = build_plan(path)
        self.assertEqual(len(plan["runs"]), 75)
        self.assertEqual(sum("core" in run["groups"] for run in plan["runs"]), 54)
        self.assertEqual(sum("resolution" in run["groups"] for run in plan["runs"]), 18)
        self.assertEqual(sum("matched" in run["groups"] for run in plan["runs"]), 9)
        self.assertEqual(sum("tokenization" in run["groups"] for run in plan["runs"]), 6)
        self.assertEqual(sum(run["model"] == "deit_patch8" for run in plan["runs"]), 3)
        self.assertEqual(sum(analysis_selected(run, plan["analysis"]) for run in plan["runs"]), 18)
        self.assertEqual(len(plan["embedding"]["dimensions"]), 2)
        self.assertEqual(plan, build_plan(path))

    def test_optional_subdivision_preserves_core_and_adds_matched_modes(self):
        original = build_plan(PROJECT_ROOT / "configs/studies/finger_vein.yaml")
        extended = build_plan(PROJECT_ROOT / "configs/studies/finger_vein_subdivision.yaml")
        self.assertEqual(len(extended["runs"]), 81)
        retained = {run["id"]: run for run in extended["runs"]}
        self.assertEqual({run["id"]: run for run in original["runs"]},
                         {run_id: run for run_id, run in retained.items() if "subdivision" not in run["groups"][0]})
        for mode in ("random", "guided"):
            runs = [run for run in extended["runs"] if f"subdivision_{mode}" in run["groups"]]
            self.assertEqual(len(runs), 3)
            self.assertTrue(all(run["base_model"] == "deit_tiny" for run in runs))
            self.assertTrue(all(run["config"]["model"]["initialization"] == "imagenet" for run in runs))
            self.assertTrue(all(run["config"]["selector"]["mode"] == mode for run in runs))
            self.assertEqual(len({run["config"]["runtime"]["seed"] for run in runs}), 3)
        self.assertEqual(sum(analysis_selected(run, extended["analysis"]) for run in extended["runs"]), 24)
        self.assertEqual(sum(analysis_selected(run, original["analysis"]) for run in original["runs"]), 18)

    def test_cli_resumes_selects_width_freezes_test_and_reports_without_data(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            rows, _ = fixture(root)
            manifest = root / "study.yaml"
            manifest.write_text(yaml.safe_dump({
                "models": {"deit": "configs/experiments/deit_tiny.yaml"},
                "initializations": ["scratch"], "data_fractions": [1], "seeds": [9],
                "baseline": {"input_size": 224, "embedding_dim": 8},
                "subdivision": {"model": "deit", "modes": ["random"], "initialization": "scratch",
                                "data_fraction": 1, "input_sizes": [224], "embedding_dim": 8,
                                "selector": {"fraction": 0.1, "subdivision_factor": 2, "inference_draws": 1}},
                "embedding": {"candidates": ["deit"], "dimensions": [4], "data_fraction": 1},
                "analysis": {"models": ["deit"], "initialization": "scratch", "data_fraction": 1,
                             "input_size": 224, "embedding_dim": 8, "selector": "random", "occlusion": False},
                "overrides": {"model": {"kwargs": {"depth": 1}},
                              "parameter_gate": {"enabled": False},
                              "data": {"root": str(root), "manifest": str(root / "manifest.csv"),
                                       "artifact_dir": str(root / "artifacts"), "sources": ["fv_usm"]},
                              "training": {"max_epochs": 2, "warmup_epochs": 0, "triplet_warmup_epochs": 0,
                                           "identities_per_batch": 2, "acquisitions_per_identity": 2,
                                           "batches_per_epoch": 1},
                              "protocol": {"gallery_sessions": {"fv_usm": "1"},
                                           "probe_sessions": {"fv_usm": "2"}}},
            }))
            study = root / "study"

            def phase(mode, *flags):
                main(["--mode", mode, "--output", str(study), *flags])

            def rejected(mode, *flags):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    phase(mode, *flags)

            phase("plan", "--manifest", str(manifest))
            plan = read_json(study / "study.json")
            data_manifest = root / "manifest.csv"
            original = data_manifest.read_bytes()
            data_manifest.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "manifest_sha256"):
                phase("train")
            data_manifest.write_bytes(original)
            entry = plan["runs"][0]
            directory = run_dir(study, entry)
            paths = study_protocols(study, entry["config"], "val")
            config, loader, _ = make_training_loader(entry["config"])
            validator = make_validator(load_protocol(paths["val-closed"], config), config["protocol"]["target_fmr"])
            train(config, loader, directory, validate=validator, stop_after=1)
            phase("report")
            self.assertIn("partial", (study / "report/runs.csv").read_text())
            phase("train")
            self.assertEqual(read_json(directory / "trained.json")["epochs"], 2)
            latest = directory / "latest.pt"
            before = latest.stat().st_mtime_ns
            phase("train")
            self.assertEqual(latest.stat().st_mtime_ns, before)
            rejected("evaluate", "--split", "test")
            rejected("evaluate", "--split", "test", "--final-test")
            self.assertFalse((study / "test-protocols.json").exists())
            phase("evaluate")
            relocated = root / "relocated"
            relocated.mkdir()
            data_manifest.rename(relocated / data_manifest.name)
            phase("select", "--data-root", str(relocated))
            (relocated / data_manifest.name).rename(data_manifest)
            selection = read_json(study / "embedding-selection.json")
            self.assertEqual(len(selection["runs"]), 3)
            self.assertEqual(sum("core" in run["groups"] and "embedding" in run["groups"]
                                              and (run["config"].get("selector") or {}).get("mode", "none") == "none"
                                              for run in selection["runs"]), 1)
            phase("train")
            phase("evaluate")
            phase("evaluate", "--split", "test", "--final-test")
            frozen_path = study / "final-test.json"
            frozen = read_json(frozen_path)
            self.assertEqual(len(frozen["runs"]), 3)
            self.assertEqual(frozen["runs"].keys(), frozen["calibrations"].keys())
            self.assertTrue(any(study.glob("runs/*/explanations-test-closed.json")))
            changed_calibration = root / "changed-calibration.json"
            artifact = read_json(directory / "calibration.json")
            artifact["databases"]["fv_usm"]["threshold"] = 1.01
            changed_calibration.write_text(json.dumps(artifact))
            protocol_path = study / frozen["test_protocols"]["test-closed"]["path"]
            standalone = ["--mode", "evaluate", "--split", "test", "--final-test", "--final-manifest",
                          str(frozen_path), "--checkpoint", str(directory / "best.pt"), "--input",
                          str(protocol_path), "--output", str(root / "standalone.json")]
            with contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
                evaluate_cli([*standalone, "--calibration", str(changed_calibration)])
            self.assertIn("checkpoint and calibration together", error.getvalue())
            evaluate_cli([*standalone, "--calibration", str(directory / "calibration.json")])
            probe = root / rows[0]["path"]
            phase("benchmark", "--image", str(probe), "--warmup", "0", "--iterations", "2")
            (root / "manifest.csv").unlink()
            phase("report")
            report = study / "report"
            with (report / "summary.csv").open(newline="") as stream:
                summary = list(csv.DictReader(stream))
            macros = [row for row in summary if row["database"] == "macro"]
            self.assertEqual(len(macros), 12)
            self.assertEqual(sum(row["selector_mode"] == "none" for row in macros), 8)
            self.assertEqual(sum(row["selector_mode"] == "random" for row in macros), 4)
            self.assertTrue(all(row["completed"] == row["planned"] == "1" for row in macros))
            with (report / "explanations.csv").open(newline="") as stream:
                explanation_scopes = {(row["split"], row["protocol"]) for row in csv.DictReader(stream)}
            self.assertEqual(explanation_scopes, {("val", "closed"), ("val", "open"),
                                                  ("test", "closed"), ("test", "open")})
            self.assertFalse(any(warning["type"] == "analysis_missing"
                                 for warning in read_json(report / "warnings.json")))
            self.assertTrue((report / "embedding-test-closed-rank1.png").is_file())
            self.assertTrue((report / "core-test-closed-fmr.png").is_file())
            self.assertTrue((report / "core-test-closed-eer.png").is_file())
            self.assertTrue((report / "roc-test-closed-fv_usm.png").is_file())
            self.assertTrue((report / "det-test-closed-fv_usm.png").is_file())
            self.assertTrue((report / "fpir-dir-test-open-fv_usm.png").is_file())
            self.assertTrue((report / "operating-points.csv").is_file())
            self.assertTrue((report / "operating-points-summary.csv").is_file())
            self.assertTrue((report / "latency-1.png").is_file())


if __name__ == "__main__":
    unittest.main()
