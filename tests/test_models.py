"""Integration tests for YAML -> backbone -> embeddings."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import timm
import torch
from torch.nn import functional as F

from src.config import PROJECT_ROOT, load_config
from src.model_pipeline import inspect_model
from src.models import build_model
from src.preprocessing import prepare_image

CONFIGS = PROJECT_ROOT / "configs/experiments"


class ModelPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_yaml_selects_backbone_independently_of_label(self):
        config = load_config(CONFIGS / "shvit_s1.yaml", {"model": {"name": "custom-label", "initialization": "scratch"}})
        self.assertEqual(config["model"]["embedding_dim"], 256)
        self.assertEqual(config["runtime"]["device"], "cpu")
        model = build_model(config["model"])
        self.assertEqual(model.feature_dim, config["model"]["feature_dim"])
        self.assertEqual(model.backbone.pretrained_cfg["architecture"], "shvit_s1")

    def test_combined_yaml_overrides_preserve_nested_defaults(self):
        config = load_config(CONFIGS / "deit_tiny.yaml", overlays=[
            PROJECT_ROOT / "configs/data/quarter.yaml",
            PROJECT_ROOT / "configs/data/fv_usm.yaml",
            PROJECT_ROOT / "configs/occlusion/block.yaml",
            PROJECT_ROOT / "configs/ablations/deit_patch8.yaml",
        ])
        self.assertEqual(config["data"]["subset_fraction"], 0.25)
        self.assertEqual(config["data"]["sources"], ["fv_usm"])
        self.assertEqual(config["data"]["splits"]["validation"], "val")
        self.assertTrue(config["occlusion"]["enabled"])
        self.assertEqual(config["occlusion"]["types"], ["block"])
        self.assertEqual(config["model"]["kwargs"]["patch_size"], 8)
        self.assertEqual(config["model"]["kwargs"]["depth"], 12)
        self.assertTrue(config["model"]["kwargs"]["dynamic_img_size"])

    def test_patch_count_and_architecture_options_reach_backbone(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(CONFIGS / "deit_tiny.yaml", {
                "runtime": {"output_dir": tmp},
                "model": {"kwargs": {"depth": 2, "num_heads": 6}},
            }, overlays=[PROJECT_ROOT / "configs/ablations/deit_patch8.yaml"])
            model = build_model(config["model"])
            self.assertEqual(len(model.backbone.blocks), 2)
            self.assertEqual(model.backbone.blocks[0].attn.num_heads, 6)
            report, output = inspect_model(config)
            self.assertEqual(report["patches"]["count"], 784)
            self.assertEqual(report["patches"]["grid"], [28, 28])
            self.assertFalse(report["occlusion_applied"])
            self.assertEqual(report["output_shapes"]["z"], [2, 256])
            self.assertEqual(load_config(output / "resolved-config.yaml"), config)

    def test_invalid_config_values(self):
        for overrides in ({"model": {"embedding_dim": 0}}, {"model": {"initialization": "typo"}},
                          {"model": {"num_classes": True}}, {"runtime": {"seed": -1}},
                          {"data": {"subset_fraction": 0}},
                          {"data": {"split_policy": "resplit"}},
                          {"occlusion": {"enabled": "yes"}},
                          {"occlusion": {"fractions": [1.2]}},
                          {"model": {"kwargs": {"patch_size": 15}}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                load_config(CONFIGS / "deit_tiny.yaml", overrides)

    def test_all_models_both_resolutions_forward_and_gradients(self):
        for path in sorted(CONFIGS.glob("*.yaml")):
            for size in (224, 288):
                with self.subTest(config=path.name, size=size):
                    config = load_config(path, {"model": {"initialization": "scratch", "input_size": size,
                                                          "embedding_dim": 128, "num_classes": 3}})
                    with patch("src.models.hf_hub_download", side_effect=AssertionError("Offline test")):
                        model = build_model(config["model"]).eval()
                    images = torch.randn(2, 3, size, size)
                    result = model(images)
                    self.assertEqual(result["u"].shape, (2, 128))
                    self.assertEqual(result["logits"].shape, (2, 3))
                    torch.testing.assert_close(result["z"].norm(dim=-1), torch.ones(2))
                    with torch.no_grad():
                        torch.testing.assert_close(model.encode(images), result["z"])
                    (F.cross_entropy(result["logits"], torch.tensor([0, 1])) + result["u"].square().mean()).backward()
                    for module in (model.backbone, model.projection, model.classifier):
                        grads = [p.grad for p in module.parameters() if p.grad is not None]
                        self.assertTrue(grads)
                        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                        self.assertTrue(any(g.abs().sum() > 0 for g in grads))
                    self.assertEqual(model.parameter_counts()["training_only"], 3 * 129)

    def test_pretrained_loading_rejects_missing_backbone_weights(self):
        config = load_config(CONFIGS / "deit_tiny.yaml")["model"]
        state = timm.create_model(config["timm_name"], pretrained=False).state_dict()
        del state["patch_embed.proj.weight"]
        with patch("src.models.hf_hub_download", return_value="/cache/snapshots/commit/config.json"), \
             patch("timm.models._builder.load_state_dict_from_hf", return_value=state):
            with self.assertRaisesRegex(RuntimeError, "patch_embed.proj.weight"):
                build_model(config)

    def test_image_preparation_and_pipeline_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = load_config(CONFIGS / "convnext_femto.yaml",
                                 {"model": {"initialization": "scratch"},
                                  "runtime": {"output_dir": str(tmp / "runs")}})
            model = build_model(config["model"])
            image = Image.new("L", (100, 50), 128)
            tensor, mask, geometry = prepare_image(image, model.preprocessing)
            self.assertEqual(int(mask.sum()), 224 * 112)
            self.assertEqual(geometry["padding_ltrb"], [0, 56, 0, 56])
            self.assertTrue((tensor[:, :56] == 0).all())
            image_path = tmp / "fixture.png"
            image.save(image_path)
            report, output = inspect_model(config, image_path)
            self.assertEqual(report["input_shape"], [1, 3, 224, 224])
            self.assertIsNone(report["output_shapes"]["logits"])
            self.assertEqual(report, json.loads((output / "report.json").read_text()))
            self.assertEqual(load_config(output / "resolved-config.yaml"), config)


if __name__ == "__main__":
    unittest.main()
