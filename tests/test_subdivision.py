"""Synthetic mechanics of optional DeiT token subdivision, not recognition evidence."""
import copy
import json
import unittest

import torch
from PIL import Image
from torch.nn import functional as F

from src.caching import artifact_identity
from src.config import load_config
from src.explain import _selector_artifact, attention_maps
from src.models import build_model


class SubdivisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config = load_config("configs/experiments/deit_tiny.yaml", {"model": {
            "initialization": "scratch", "feature_dim": 32, "embedding_dim": 32,
            "num_classes": 4,
            "kwargs": {"patch_size": 16, "embed_dim": 32, "depth": 2,
                       "num_heads": 4, "mlp_ratio": 2.0, "dynamic_img_size": True},
        }})

    def model(self, mode="random", draws=2):
        torch.manual_seed(7)
        self.active_config = copy.deepcopy(self.config)
        self.active_config["selector"] = {"mode": mode, "inference_draws": draws, "fraction": 0.1}
        return build_model(self.active_config["model"], preprocessing=self.active_config["preprocessing"],
                           selector=self.active_config["selector"])

    def test_random_seeded_draws_budgets_and_aggregation(self):
        model = self.model().eval()
        images = torch.rand(3, 3, 224, 224)
        keys = ["a/source.png", "b/source.png", "a/source.png"]
        result = model.encode(images, keys=keys)
        self.assertEqual(result.shape, (3, 32))
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result.norm(dim=-1), torch.ones(3))
        self.assertEqual(len(model.last_selector_draws), 2)
        self.assertEqual([d["base_token_count"] for d in model.last_selector_draws], [197, 197])
        self.assertEqual([d["added_token_count"] for d in model.last_selector_draws], [[80] * 3] * 2)
        self.assertNotEqual(model.last_selector_draws[0]["selection_id"],
                            model.last_selector_draws[1]["selection_id"])
        # The same image key has the same selected subpatches even in a different row.
        for draw in model.last_selector_draws:
            comparable = lambda group: [{key: value for key, value in item.items() if key not in {"sample", "padded_slots"}}
                                       for item in group]
            self.assertEqual(comparable(draw["spatial"][0]), comparable(draw["spatial"][2]))
            self.assertIsNone(model.selector_trace[draw["draw"]].get("guide_scores"))
        first_records = copy.deepcopy(model.selector_trace)
        self.assertTrue(torch.equal(model.encode(images, keys=keys), result))
        # Aggregation is mean(normalized draw embeddings), followed by final L2.
        self.assertEqual(model.selector_trace, first_records)
        with torch.no_grad():
            model.backbone.set_selector_context(keys, None, 0)
            z0 = F.normalize(model._project(images), p=2, dim=-1)
            model.backbone.set_selector_context(keys, None, 1)
            z1 = F.normalize(model._project(images), p=2, dim=-1)
            expected = F.normalize(torch.stack([z0, z1]).mean(0), p=2, dim=-1)
        torch.testing.assert_close(result, expected)

    def test_masks_eligibility_and_padding_do_not_change_valid_outputs(self):
        model = self.model(draws=1).eval()
        images = torch.rand(2, 3, 224, 224)
        # The left patch column has no content in only the second image; sample 1
        # gets fewer selected patches and therefore more padded subtoken slots.
        masks = torch.ones(2, 224, 224)
        masks[1, :, :16] = False
        baseline = model.encode(images, keys=["larger", "smaller"], content_masks=masks)
        trace = model.last_selector_draws[0]
        self.assertEqual(trace["added_token_count"], [80, 76])
        self.assertEqual(trace["padded_token_count"], 80)
        seen_masks = []
        def poison(module, args, kwargs):
            tokens = args[0].clone()
            mask = kwargs["attn_mask"][:, 0, 0, :]
            self.assertEqual(mask.shape, (2, 277))
            self.assertEqual((~mask[0]).sum().item(), 0)
            self.assertEqual((~mask[1]).sum().item(), 4)
            self.assertFalse(mask[1, 273:277].any())
            self.assertTrue(mask[1, 197:273].all())
            tokens.masked_fill_(~mask[:, :, None], 1e8)
            seen_masks.append(mask.clone())
            return (tokens,), kwargs
        handle = model.backbone.blocks[0].register_forward_pre_hook(poison, with_kwargs=True)
        try:
            poisoned = model.encode(images, keys=["larger", "smaller"], content_masks=masks)
        finally:
            handle.remove()
        self.assertEqual(len(seen_masks), 1)
        torch.testing.assert_close(poisoned, baseline, atol=2e-6, rtol=2e-5)
        self.assertTrue(all(item["column"] > 0 for item in trace["spatial"][1]))

        # Eligibility only prevents selection of a patch. It does not erase the
        # original base token, which remains in the backbone by construction.

    def test_guided_and_random_share_topology_and_token_budget(self):
        random_model = self.model("random", draws=1).eval()
        guided = self.model("guided", draws=1).eval()
        guided.load_state_dict(random_model.state_dict())
        self.assertEqual(random_model.parameter_counts(), guided.parameter_counts())
        self.assertEqual(guided.backbone.cls_token.shape, (1, 1, 32))
        self.assertIsNone(guided.backbone.reg_token)
        for mode, model in (("random", random_model), ("guided", guided)):
            output = model.encode(torch.rand(2, 3, 224, 224), keys=["a", "b"])
            self.assertEqual(output.shape, (2, 32))
            trace = model.last_selector_draws[0]
            self.assertEqual(trace["mode"], mode)
            self.assertEqual(trace["added_token_count"], [80, 80])
            self.assertEqual(trace["base_token_count"], 197)
        self.assertIsNotNone(guided.selector_trace[0]["guide_scores"])

    def test_training_gradient_reaches_original_projection_cls_and_blocks(self):
        model = self.model("guided").train()
        images = torch.rand(2, 3, 224, 224, requires_grad=True)
        output = model(images)
        self.assertEqual(output["logits"].shape, (2, 4))
        (F.cross_entropy(output["logits"], torch.tensor([0, 1])) + output["u"].square().mean()).backward()
        self.assertEqual(model.backbone.last_selector["mode"], "guided")
        for name in ("patch_embed.proj.weight", "cls_token", "pos_embed", "blocks.0.attn.qkv.weight"):
            parameter = dict(model.named_parameters())[f"backbone.{name}"]
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertIsNotNone(images.grad)

    def test_no_content_and_key_contract(self):
        model = self.model(draws=1).eval()
        blank = model.encode(torch.rand(1, 3, 224, 224), keys=["blank"],
                             content_masks=torch.zeros(1, 224, 224))
        self.assertEqual(blank.shape, (1, 32))
        self.assertTrue(torch.isfinite(blank).all())
        self.assertEqual(model.last_selector_draws[0]["padded_token_count"], 0)
        with self.assertRaisesRegex(ValueError, "keys"):
            self.model().encode(torch.rand(2, 3, 224, 224), keys=["one"])
        model.backbone.selector_config["subdivision_factor"] = 3
        with self.assertRaisesRegex(ValueError, "factor"):
            model.encode(torch.rand(1, 3, 224, 224), keys=["unsupported"], content_masks=torch.ones(1, 224, 224))
        with self.assertRaisesRegex(ValueError, "finite"):
            self.model().encode(torch.rand(1, 3, 224, 224), keys=["invalid-mask"],
                                content_masks=torch.rand(1, 224, 224) * 2)

    def test_selector_and_patch_transfer_change_artifact_identity(self):
        model = self.model("random", draws=1)
        guided = self.model("guided", draws=1)
        self.assertNotEqual(artifact_identity(model), artifact_identity(guided))
    def test_adapter_shares_original_projection_without_copy(self):
        import timm
        from src.subdivision import SubdividedVisionTransformer, selector_settings
        original = timm.create_model("vit_tiny_patch16_224", pretrained=False,
                                     embed_dim=32, depth=1, num_heads=4, dynamic_img_size=True)
        adapted = SubdividedVisionTransformer.adapt(original, selector_settings({"selector": {"mode": "random"}}))
        self.assertIs(adapted.patch_embed.proj, original.patch_embed.proj)
        self.assertIs(adapted.blocks[0], original.blocks[0])
        self.assertIs(adapted.cls_token, original.cls_token)
        self.assertEqual(sum(p.numel() for p in original.parameters()), sum(p.numel() for p in adapted.parameters()))

    def test_explicit_pretrained_patch_transfer_at_both_resolutions(self):
        import timm
        from src.caching import sha256_tensor
        source = timm.create_model("deit_tiny_patch16_224", pretrained=True, pretrained_strict=True)
        for size in (224, 288):
            with self.subTest(size=size):
                config = load_config("configs/experiments/deit_tiny.yaml", {"model": {
                    "input_size": size, "patch_transfer": {"source_patch_size": 16, "method": "bilinear"},
                    "kwargs": {"patch_size": 8},
                }})
                model = build_model(config["model"], preprocessing=config["preprocessing"])
                report = model.patch_adaptation
                self.assertEqual(report["source_grid"], [14, 14])
                self.assertEqual(report["target_grid"], [size // 8, size // 8])
                self.assertEqual(model.backbone.pos_embed.shape[1], 1 + (size // 8) ** 2)
                self.assertEqual(report["source_projection_sha256"], sha256_tensor(source.patch_embed.proj.weight)["sha256"])
                self.assertNotEqual(report["source_projection_sha256"], report["adapted_projection_sha256"])
                self.assertEqual(report["source_initialization"], "imagenet")
                self.assertIsNotNone(report["source_checkpoint_revision"])
                self.assertEqual(sha256_tensor(source.blocks[0].attn.qkv.weight),
                                 sha256_tensor(model.backbone.blocks[0].attn.qkv.weight))
                self.assertIn(report, [model.backbone.patch_adaptation])

    def test_base_explanations_and_separate_selector_maps_at_288(self):
        config = copy.deepcopy(self.config)
        config["model"]["input_size"] = 288
        config["selector"] = {**self.config["selector"], "mode": "guided", "inference_draws": 1}
        model = build_model(config["model"], preprocessing=config["preprocessing"], selector=config["selector"]).eval()
        images = torch.rand(2, 3, 288, 288)
        masks = torch.ones(2, 288, 288)
        masks[1, :32] = False
        _, ranking, grids = attention_maps(model, images, keys=["left", "right"], content_masks=masks)
        self.assertEqual(tuple(ranking.shape), (2, 18, 18))
        self.assertEqual(tuple(grids["cls_last"].shape), (2, 18, 18))
        # Base-only maps must not leak a selector trace from an earlier pass.
        self.assertEqual(model.last_selector_draws, [])
        embedding = model.encode(images, keys=["left", "right"], content_masks=masks)
        self.assertEqual(embedding.shape, (2, 32))
        artifact = _selector_artifact(model)
        self.assertEqual(len(artifact["draws"]), 1)
        self.assertEqual(len(artifact["draws"][0]["selection_maps"]), 2)
        for sample in artifact["draws"][0]["selection_maps"]:
            self.assertEqual(tuple(sample.shape), (36, 36))
            trace = model.last_selector_draws[0]
            self.assertEqual(trace["fine_grid"], [36, 36])
            self.assertEqual(trace["base_token_indices"], list(range(325)))
            self.assertTrue(torch.isfinite(trace["guide_scores"][trace["eligible_masks"]]).all())
            self.assertTrue(torch.isneginf(trace["guide_scores"][~trace["eligible_masks"]]).all())
        json.dumps(model.selector_trace, allow_nan=False)
        self.assertIsNotNone(model.selector_trace[0]["guide_scores"])

    def test_file_extraction_aggregates_serializable_traces(self):
        import tempfile
        from pathlib import Path
        from src.extraction import extract

        model = self.model("guided", draws=2).eval()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = []
            for index in range(3):
                path = root / f"{index}.png"
                Image.frombytes("RGB", (32, 48), bytes([40 + index, 100, 140]) * 32 * 48).save(path)
                paths.append(path)
            result = extract(model, paths, batch_size=2)
        self.assertEqual(result["embeddings"].shape, (3, 32))
        self.assertEqual(len(result["selector"]["trace"]), 4)
        self.assertEqual([len(draw["keys"]) for draw in result["selector"]["trace"]], [2, 2, 1, 1])
        self.assertEqual([sum(len(draw["keys"]) for draw in result["selector"]["trace"]
                              if draw["draw"] == index) for index in (0, 1)], [3, 3])
        json.dumps(result["selector"], allow_nan=False)
        for trace in model.last_selector_draws:
            self.assertTrue(torch.isfinite(trace["guide_scores"][trace["eligible_masks"]]).all())

    def test_explanation_export_uses_prepared_mask_contract(self):
        import tempfile
        from pathlib import Path
        from src.artifacts import sha256
        from src.explain import export_explanations

        model = self.model("guided", draws=1).eval()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "source.png"
            Image.frombytes("RGB", (32, 48), bytes([70, 100, 140]) * 32 * 48).save(path)
            checkpoint = root / "fixture.pt"
            torch.save(model.state_dict(), checkpoint)
            rows = export_explanations(model, [path], root / "explanation",
                                       checkpoint_sha256=sha256(checkpoint))
            artifact = torch.load(rows[0]["data"], weights_only=False)
        self.assertEqual(tuple(artifact["native_grids"]["cls_last"].shape), (14, 14))
        self.assertEqual(tuple(artifact["content_mask"].shape), (1, 224, 224))
        self.assertEqual(tuple(artifact["selector_maps"]["draws"][0]["selection_maps"][0].shape), (28, 28))

    def test_checkpoint_round_trip_preserves_subdivision(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from src.checkpoints import load_model, save_checkpoint

        model = self.model("random", draws=2).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        loader = SimpleNamespace(dataset=SimpleNamespace(class_mapping={"a": 0}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, scheduler,
                            torch.amp.GradScaler("cpu", enabled=False), self.active_config, 1, [], {"epoch": 0}, loader)
            loaded, checkpoint = load_model(path)
            self.assertEqual(loaded.selector, model.selector)
            self.assertEqual(loaded.selector_identity, model.selector_identity)
            self.assertIs(type(loaded.backbone), type(model.backbone))
            images = torch.rand(2, 3, 224, 224)
            torch.testing.assert_close(loaded.encode(images, keys=["left", "right"]),
                                       model.encode(images, keys=["left", "right"]))


if __name__ == "__main__":
    unittest.main()
