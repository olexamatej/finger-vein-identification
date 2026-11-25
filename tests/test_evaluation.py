"""Hand-computable calibration/metrics and the full synthetic validation path."""
import copy
import itertools
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.checkpoints import load_model
from src.config import PROJECT_ROOT, load_config
from src.evaluation import (calibrate, calibrate_threshold, embed_protocol, evaluate,
                            evaluate_occlusion_grid, make_validator, write_result)
from src.inference import checkpoint_hash, enroll, match
from src.statistics import cmc_curve, verification_curve
from src.training import train


def protocol(split="val"):
    gallery = {"embeddings": torch.eye(2, dtype=torch.float64),
               "identities": ["a", "b"], "people": ["person-a", "person-b"],
               "sample_keys": [f"{split}/ga", f"{split}/gb"]}
    probes = {"embeddings": torch.tensor([[.8, .6], [.6, .8], [1/math.sqrt(2), 1/math.sqrt(2)]], dtype=torch.float64),
              "identities": ["a", "b", "unknown"],
              "people": ["person-a", "person-b", "person-c"],
              "sample_keys": [f"{split}/pa", f"{split}/pb", f"{split}/pu"]}
    return {"split": split, "protocol_id": f"fixture-{split}", "preprocessing_id": "fixture-v1",
            "databases": {"fixture": {"gallery": gallery, "probes": probes,
                                       "pairs": torch.tensor(list(itertools.product(range(3), range(2))))}}}


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_conservative_thresholds_and_zero_false_accepts(self):
        result = calibrate_threshold([.9, .9, .2, .1], .25)
        self.assertGreater(result["threshold"], .9)
        self.assertEqual(result["achieved_fmr"], 0)
        result = calibrate_threshold([.9, .8, .2, .1], .25)
        self.assertEqual(result["false_accepts"], 1)
        self.assertEqual(result["achieved_fmr"], .25)
        self.assertGreater(calibrate_threshold([1.0], 0)["threshold"], 1)
        with self.assertRaises(ValueError):
            calibrate_threshold([], .01)
        with self.assertRaises(ValueError):
            calibrate_threshold([float("nan")], .01)

    def test_metrics_and_fixed_validation_threshold_on_test(self):
        calibration = calibrate(protocol(), "checkpoint", 0)
        result = evaluate(protocol(), calibration, "checkpoint")["databases"]["fixture"]
        self.assertEqual(result["fnmr"], 0)
        self.assertEqual(result["fmr"], 0)
        self.assertEqual(result["rank1"], 1)
        self.assertIsNone(result["rank5"])
        self.assertEqual(result["dir"], 1)
        self.assertEqual(result["unknown_rejection"], 1)
        changed = protocol("test")
        changed["databases"]["fixture"]["probes"]["embeddings"][2] = torch.tensor([1., 0.])
        result = evaluate(changed, calibration, "checkpoint")["databases"]["fixture"]
        self.assertEqual(result["threshold"], calibration["databases"]["fixture"]["threshold"])
        self.assertEqual(result["fpir"], 1)
        self.assertEqual(result["fmr"], .25)
        self.assertEqual(result["false_accepts"], 1)
        self.assertEqual(result["impostor_pairs"], 4)

    def test_macro_averages_databases_equally(self):
        bundle = protocol()
        bundle["databases"]["second"] = copy.deepcopy(bundle["databases"]["fixture"])
        calibration = calibrate(bundle, "checkpoint", 0)
        bundle["databases"]["second"]["probes"]["embeddings"][:2] = torch.tensor([[0., 1.], [1., 0.]])
        result = evaluate(bundle, calibration, "checkpoint")
        self.assertEqual(result["macro"]["rank1"], .5)
        self.assertEqual(result["macro"]["fnmr"], .5)

    def test_guards_test_calibration_provenance_and_protocol_errors(self):
        artifact = calibrate(protocol(), "checkpoint", target_fmr=0.01)
        with self.assertRaisesRegex(ValueError, "validation"):
            calibrate(protocol("test"), "checkpoint", target_fmr=0.01)
        with self.assertRaisesRegex(ValueError, "split=val"):
            make_validator(protocol("test"), target_fmr=0.01)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            evaluate(protocol(), artifact, "wrong")
        bundle = protocol()
        bundle["preprocessing_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            evaluate(bundle, artifact, "checkpoint")
        bundle = protocol()
        bundle["databases"]["fixture"]["probes"]["sample_keys"][0] = "val/ga"
        with self.assertRaisesRegex(ValueError, "disjoint"):
            calibrate(bundle, "checkpoint", target_fmr=0.01)
        bundle = protocol()
        bundle["databases"]["fixture"]["pairs"] = torch.tensor([[0, 0], [1, 1]])
        with self.assertRaisesRegex(ValueError, "impostor"):
            calibrate(bundle, "checkpoint", target_fmr=0.01)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            write_result(path, artifact)
            with self.assertRaises(FileExistsError):
                write_result(path, artifact)

    def test_rank5_and_exact_tie_order(self):
        bundle = protocol()
        data = bundle["databases"]["fixture"]
        data["gallery"] = {"embeddings": torch.eye(5), "identities": ["e", "d", "c", "b", "a"],
                           "sample_keys": [f"g{i}" for i in range(5)]}
        data["probes"] = {"embeddings": torch.ones(1, 5) / math.sqrt(5),
                          "identities": ["e"], "sample_keys": ["p"]}
        data["pairs"] = torch.tensor([[0, j] for j in range(5)])
        calibration = calibrate(bundle, "checkpoint", 0)
        result = evaluate(bundle, calibration, "checkpoint")["databases"]["fixture"]
        self.assertEqual(result["rank1"], 0)
        self.assertEqual(result["rank5"], 1)
        self.assertIsNone(result["fpir"])

    def test_descriptive_curves_cmc_and_person_bootstrap(self):
        curve = verification_curve(torch.tensor([.9, .4, .8, .1]),
                                   torch.tensor([True, True, False, False]))
        self.assertEqual(curve["eer"], .5)
        self.assertAlmostEqual(curve["eer_threshold"], .8, places=6)
        self.assertEqual(cmc_curve(torch.tensor([1, 3, 0]), gallery_size=5), [.5, .5, 1., 1., 1.])
        artifact = calibrate(protocol(), "checkpoint", 0)
        first = evaluate(protocol(), artifact, "checkpoint", bootstrap=20, bootstrap_seed=17)
        second = evaluate(protocol(), artifact, "checkpoint", bootstrap=20, bootstrap_seed=17)
        self.assertEqual(first, second)
        interval = first["macro"]["uncertainty"]["fnmr"]
        self.assertNotIn("rank5", first["macro"]["uncertainty"])
        self.assertEqual(interval["samples"], 20)
        self.assertEqual(interval["unit"], "person")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "metrics.json"
            from src.evaluation import evaluate_with_scores, write_raw_scores
            result, raw = evaluate_with_scores(protocol(), artifact, "checkpoint", bootstrap=2)
            provenance = write_raw_scores(Path(temporary) / "scores.pt", result, raw)
            saved = torch.load(provenance["path"], weights_only=True)
            self.assertEqual(saved["protocol_id"], "fixture-val")
            self.assertEqual(saved["databases"]["fixture"]["pairs"]["scores"].numel(), 6)
            write_result(output, result)
            self.assertEqual(write_raw_scores(Path(temporary) / "scores.pt", result, raw), provenance)
            raw["fixture"]["pairs"]["scores"][0] = 0
            with self.assertRaisesRegex(ValueError, "contents"):
                write_raw_scores(Path(temporary) / "scores.pt", result, raw)

    def test_required_occlusion_grid_has_eight_frozen_conditions(self):
        returned = {"mean_macro": {}, "placements": []}
        with patch("src.evaluation.evaluate_occlusion", return_value=returned) as operation:
            result = evaluate_occlusion_grid(object(), {}, {}, {}, "checkpoint")
        self.assertEqual([(row["type"], row["percent"]) for row in result["conditions"]],
                         [(kind, percent) for kind in ("block", "scattered")
                          for percent in (10, 25, 40, 60)])
        self.assertEqual([call.args[-1].rectangles for call in operation.call_args_list], [1] * 4 + [5] * 4)
        self.assertEqual(sum(call.args[-1].seed == 42 for call in operation.call_args_list), 8)
        with self.assertRaisesRegex(ValueError, "exactly"):
            evaluate_occlusion_grid(object(), {}, {}, {}, "checkpoint", percentages=(25,))

    def test_train_calibrate_enroll_match_evaluate_synthetic_images(self):
        cfg = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml", {
            "model": {"initialization": "scratch", "num_classes": 2, "embedding_dim": 8,
                      "kwargs": {"depth": 1}},
            "training": {"max_epochs": 1, "warmup_epochs": 0, "triplet_warmup_epochs": 0},
        })
        images = torch.randn(14, 3, 224, 224, generator=torch.Generator().manual_seed(42))
        val, test = protocol(), protocol("test")
        for bundle, start in ((val, 4), (test, 9)):
            data = bundle["databases"]["fixture"]
            del data["gallery"]["embeddings"], data["probes"]["embeddings"]
            data["gallery"]["images"], data["probes"]["images"] = images[start:start+2], images[start+2:start+5]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model, history = train(cfg, [(images[:4], torch.tensor([0, 0, 1, 1]))], tmp,
                                   validate=make_validator(val, target_fmr=0.01), synthetic=True)
            self.assertIn("fnmr", history[0]["validation"])
            checkpoint = tmp / "best.pt"
            model, _ = load_model(checkpoint)
            self.assertEqual(_["config"]["validation"]["selection_calibration_pool"], "shared")
            fingerprint = checkpoint_hash(checkpoint)
            artifact = calibrate(embed_protocol(model, val), fingerprint, target_fmr=0.01)
            write_result(tmp / "calibration.json", artifact)
            enrolled = val["databases"]["fixture"]["gallery"]
            enroll(checkpoint, [(enrolled["images"], enrolled["identities"])], tmp / "gallery.pt", preprocessing_id="fixture-v1", database="fixture")
            matches = match(checkpoint, val["databases"]["fixture"]["probes"]["images"], tmp / "gallery.pt",
                            calibration_path=tmp / "calibration.json", database="fixture", preprocessing_id="fixture-v1")
            self.assertEqual(len(matches), 3)
            result = evaluate(embed_protocol(model, test), artifact, fingerprint)
            write_result(tmp / "metrics.json", result)
            self.assertEqual(result["split"], "test")
            self.assertEqual(result["databases"]["fixture"]["threshold"], artifact["databases"]["fixture"]["threshold"])
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                match(checkpoint, images[:1], tmp / "gallery.pt", calibration_path=tmp / "calibration.json",
                      database="fixture", preprocessing_id="wrong")

    def test_extra_operating_points_and_open_set_fpir_dir_curve(self):
        val = protocol("val")
        cal = calibrate(val, "ckpt-1", target_fmr=0.01, extra_target_fmrs=[0.001])
        self.assertIn("0.001", cal["extra_operating_points"])
        res = evaluate(val, cal, "ckpt-1", include_curves=True)
        db = res["databases"]["fixture"]
        self.assertIn("0.001", db["operating_points"])
        self.assertIn("0.001", res["macro"]["operating_points"])
        self.assertIn("open_set_curve", db)
        self.assertIn("dir_at_fpir_05", db)
        self.assertIn("dir_at_fpir_01", db)
        self.assertEqual(len(db["open_set_curve"]["fpir"]), len(db["open_set_curve"]["dir"]))
        self.assertEqual(db["open_set_curve"]["fpir"][0], 0.0)
        self.assertEqual(db["open_set_curve"]["fpir"][-1], 1.0)


if __name__ == "__main__":
    unittest.main()
