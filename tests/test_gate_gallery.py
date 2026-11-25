"""Parameter matching and calibrated-gallery context guards."""
from pathlib import Path
import tempfile
import unittest

import torch

from src.benchmark import parameter_gate
from src.config import PROJECT_ROOT, load_config
from src.evaluation import write_result
from src.inference import enroll, match
from src.models import build_model
from src.training import train


class GateAndGalleryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_measured_gate_and_scratch_control(self):
        config = load_config(PROJECT_ROOT / "configs/experiments/shvit_s1.yaml", {"model": {"initialization": "scratch"}})
        model = build_model(config["model"])
        rng = torch.get_rng_state()
        report = parameter_gate(config, model)
        torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
        self.assertTrue(report["canonical_architectures"]["requires_scratch_control"])
        self.assertTrue(report["canonical_architectures"]["control_within_target"])
        self.assertEqual(report["canonical_architectures"]["counts"]["configs/controls/convnext_matched.yaml"], 5767420)
        control = load_config(PROJECT_ROOT / "configs/controls/convnext_matched.yaml")
        backbone = build_model(control["model"])
        with torch.no_grad():
            z = backbone.eval().encode(torch.randn(2,3,224,224))
        torch.testing.assert_close(z.norm(dim=1), torch.ones(2))
        with self.assertRaisesRegex(ValueError, "scratch-only"):
            build_model({**control["model"], "initialization": "imagenet"})

    def test_gate_separates_overridden_model_from_canonical_architecture(self):
        config = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml", {
            "model": {"initialization": "scratch", "kwargs": {"depth": 1}}})
        model = build_model(config["model"])
        report = parameter_gate(config, model)
        current = report["current_model"]
        self.assertEqual(current["model_config_including_overrides"]["kwargs"]["depth"], 1)
        self.assertEqual(current["deployed"], model.parameter_counts()["deployed"])
        self.assertLess(current["deployed"], report["canonical_architectures"]["counts"]["configs/experiments/deit_tiny.yaml"])

    def test_wrong_database_calibration_is_rejected(self):
        config = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml", {
            "model": {"initialization": "scratch", "num_classes": 2, "embedding_dim": 8, "kwargs": {"depth": 1}},
            "training": {"max_epochs": 1, "warmup_epochs": 0, "triplet_warmup_epochs": 0},
        })
        images = torch.randn(4,3,224,224)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train(config, [(images, torch.tensor([0,0,1,1]))], root, synthetic=True)
            checkpoint = root/"latest.pt"
            gallery = enroll(checkpoint, [(images[:2],["a","b"])], root/"gallery.pt", database="fv_usm")
            artifact = {"version":1,"split":"val","score_convention":"cosine_accept_ge",
                        "checkpoint_sha256":gallery["checkpoint_sha256"], "protocol_id":"fixture",
                        "preprocessing_id":gallery["preprocessing_id"],
                        "databases":{"fv_usm":{"threshold":.5},"mmcbnu":{"threshold":.5}}}
            write_result(root/"calibration.json",artifact)
            with self.assertRaisesRegex(ValueError,"database"):
                match(checkpoint, images[:1],root/"gallery.pt",database="mmcbnu",
                      calibration_path=root/"calibration.json",preprocessing_id=gallery["preprocessing_id"])
            result = match(checkpoint,images[:1],root/"gallery.pt",database="fv_usm",
                           calibration_path=root/"calibration.json",preprocessing_id=gallery["preprocessing_id"])
            self.assertEqual(len(result),1)


if __name__ == "__main__":
    unittest.main()
