"""Offline loss, resume, and enrollment/matching integration tests."""
from contextlib import nullcontext
import copy
import math
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.checkpoints import load_model
from src.config import PROJECT_ROOT, load_config
from src.inference import encode, enroll, match
from src.losses import batch_hard_triplet
from src.training import _step_optimizer, _training_precision, train


def config():
    return load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml", {
        "model": {"initialization": "scratch", "num_classes": 2, "embedding_dim": 8,
                  "kwargs": {"depth": 1, "drop_rate": 0.1}},
        "training": {"max_epochs": 3, "warmup_epochs": 1, "triplet_warmup_epochs": 0, "mixed_precision": False},
    })


def loader():
    generator = torch.Generator().manual_seed(77)
    images = torch.randn(8, 3, 224, 224, generator=generator)
    labels = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    return DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=True,
                      generator=torch.Generator().manual_seed(19))


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_convnext_amp_uses_bfloat16_with_float32_fallback(self):
        cuda = torch.device("cuda:1")
        with patch("torch.cuda.device", return_value=nullcontext()) as device_context, \
             patch("torch.cuda.is_bf16_supported", return_value=True) as supported:
            for path in ("experiments/convnext_femto.yaml", "controls/convnext_matched.yaml"):
                settings = load_config(PROJECT_ROOT / "configs" / path)["training"]
                supported.return_value = True
                self.assertEqual(_training_precision(settings, cuda), "bfloat16")
                device_context.assert_called_with(cuda)
                supported.assert_called_with(including_emulation=False)
                supported.return_value = False
                self.assertEqual(_training_precision(settings, cuda), "float32")
                self.assertEqual(_training_precision(settings, torch.device("cpu")), "float32")
                self.assertEqual(_training_precision({**settings, "mixed_precision": False}, cuda), "float32")
            deit = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml")["training"]
            self.assertEqual(_training_precision(deit, cuda), "float16")

    def test_amp_overflow_skips_update_and_reduces_scale(self):
        model = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cpu", init_scale=16)
        original = model.weight.detach().clone()

        scaler.scale(model.weight.sum()).backward()
        model.weight.grad.fill_(float("inf"))
        self.assertFalse(_step_optimizer(model, optimizer, scaler, max_grad_norm=1))
        torch.testing.assert_close(model.weight, original)
        self.assertEqual(scaler.get_scale(), 8)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(model.weight.sum()).backward()
        self.assertTrue(_step_optimizer(model, optimizer, scaler, max_grad_norm=1))
        torch.testing.assert_close(model.weight, original - 0.1)

    def test_amp_rejects_nonfinite_norm_even_if_individual_gradients_are_finite(self):
        model = torch.nn.Linear(2, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cpu", init_scale=16)
        original = model.weight.detach().clone()
        scaler.scale(model.weight.sum()).backward()
        model.weight.grad.fill_(1e30)

        with self.assertRaisesRegex(RuntimeError, "without an AMP overflow"):
            _step_optimizer(model, optimizer, scaler, max_grad_norm=1)
        torch.testing.assert_close(model.weight, original)

    def test_triplet_hardest_pairs_and_invalid_anchors(self):
        z = torch.tensor([[1., 0.], [-1., 0.], [0., 1.]], requires_grad=True)
        loss = batch_hard_triplet(z, torch.tensor([0, 0, 1]), margin=0.2)
        self.assertAlmostEqual(loss.item(), 2 - math.sqrt(2) + 0.2, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        for labels in (torch.tensor([0, 1, 2]), torch.tensor([0, 0, 0])):
            z = torch.randn(3, 2, requires_grad=True)
            zero = batch_hard_triplet(z, labels)
            self.assertEqual(zero.item(), 0)
            zero.backward()
            self.assertTrue(torch.isfinite(z.grad).all())
        z = torch.randn(1, 2, requires_grad=True)
        self.assertEqual(batch_hard_triplet(z, torch.tensor([0])).item(), 0)

    def test_resume_reproduces_uninterrupted_training_and_loads_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = config()
            full, history = train(cfg, loader(), tmp / "full", synthetic=True)
            train(cfg, loader(), tmp / "resumed", stop_after=1, synthetic=True)
            with patch("src.models.hf_hub_download", side_effect=AssertionError("Must load offline")):
                resumed, resumed_history = train(cfg, loader(), tmp / "resumed", resume=tmp / "resumed/latest.pt", synthetic=True)
                restored, _ = load_model(tmp / "resumed/latest.pt")
            for key, value in full.state_dict().items():
                torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)
                torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
            self.assertEqual([row["loss"] for row in history], [row["loss"] for row in resumed_history])
            self.assertEqual(sum(row["updates"] for row in history), 6)
            self.assertFalse((tmp / "full/best.pt").exists())
            with self.assertRaises(FileExistsError):
                train(cfg, loader(), tmp / "full", synthetic=True)
            changed = copy.deepcopy(cfg)
            changed["training"]["triplet_margin"] = 0.9
            with self.assertRaisesRegex(ValueError, "settings"):
                train(changed, loader(), tmp / "resumed", resume=tmp / "resumed/latest.pt", synthetic=True)

    def test_recovers_pending_validation_without_repeating_an_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            validate = lambda model: {"fnmr": .2, "rank1": .7}
            reference, reference_history = train(config(), loader(), root / "full", validate=validate, synthetic=True)
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                train(config(), loader(), root / "resumed", synthetic=True,
                      validate=lambda model: (_ for _ in ()).throw(RuntimeError("simulated validation failure")))
            interrupted = torch.load(root / "resumed/latest.pt", weights_only=True)
            self.assertEqual(interrupted["epoch"], 0)
            self.assertEqual(interrupted["validation_pending"], {"epoch": 0})
            self.assertNotIn("validation", interrupted["history"][-1])
            resumed, history = train(config(), loader(), root / "resumed", validate=validate,
                                    resume=root / "resumed/latest.pt", synthetic=True)
            self.assertEqual(len(history), len(reference_history))
            for left, right in zip(reference_history, history):
                self.assertEqual({key: value for key, value in left.items() if not key.endswith("seconds")},
                                 {key: value for key, value in right.items() if not key.endswith("seconds")})
            for key, value in reference.state_dict().items():
                torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)
            self.assertIsNone(torch.load(root / "resumed/latest.pt", weights_only=True)["validation_pending"])

    def test_wall_deadline_finishes_validation_and_checkpoint_before_stopping(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("src.training.time", side_effect=(0, 10)):
                _, history = train(config(), loader(), root, wall_deadline=5, synthetic=True,
                                   validate=lambda model: {"fnmr": .2, "rank1": .7})
            self.assertEqual(len(history), 1)
            self.assertIn("validation", history[0])
            stopped = json.loads((root / "stopping.json").read_text())
            self.assertEqual(stopped["reason"], "wall_deadline")
            self.assertEqual(stopped["best_validation_epoch"], 0)
            self.assertIsNone(stopped["validation_pending"])
            self.assertTrue((root / "best.pt").is_file())
            self.assertIsNone(torch.load(root / "latest.pt", weights_only=True)["validation_pending"])

    def test_interrupted_best_publication_keeps_validation_pending(self):
        from src.checkpoints import save_checkpoint

        def interrupted(path, *args, **kwargs):
            if path.name == "best.pt":
                raise OSError("failed best checkpoint write")
            save_checkpoint(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = config()
            cfg["training"]["max_epochs"] = 1
            validate = lambda model: {"fnmr": .2, "rank1": .7}
            with patch("src.training.save_checkpoint", side_effect=interrupted):
                with self.assertRaisesRegex(OSError, "best checkpoint"):
                    train(cfg, loader(), root, validate=validate, synthetic=True)
            self.assertEqual(torch.load(root / "latest.pt", weights_only=True)["validation_pending"], {"epoch": 0})
            _, history = train(cfg, loader(), root, validate=validate, synthetic=True, resume=root / "latest.pt")
            self.assertEqual(len(history), 1)
            self.assertTrue((root / "best.pt").is_file())
            changed = copy.deepcopy(cfg)
            changed["selector"]["mode"] = "random"
            with self.assertRaisesRegex(ValueError, "selector settings"):
                train(changed, loader(), root, validate=validate, synthetic=True, resume=root / "latest.pt")

    def test_validation_selects_best_and_matching_uses_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            metrics = iter([{"fnmr": 0.1, "rank1": 0.5}, {"fnmr": 0.1, "rank1": 0.8},
                            {"fnmr": 0.2, "rank1": 0.9}])
            model, _ = train(config(), loader(), tmp, validate=lambda model: next(metrics), synthetic=True)
            _, saved = load_model(tmp / "best.pt")
            self.assertEqual(saved["epoch"], 1)
            images = loader().dataset.tensors[0][:2]
            self.assertEqual(encode(model, images).shape, (2, 8))
            gallery_path = tmp / "gallery.pt"
            enroll(tmp / "best.pt", [(images, ["finger-b", "finger-a"])], gallery_path, database="fixture")
            results = match(tmp / "best.pt", images, gallery_path, database="fixture")
            self.assertEqual([r["identity"] for r in results], ["finger-b", "finger-a"])
            with self.assertRaisesRegex(ValueError, "different"):
                match(tmp / "latest.pt", images, gallery_path, database="fixture")
            # Hand-computable cosine ties and threshold equality; identities sorted a,b.
            gallery = torch.load(gallery_path, weights_only=True)
            gallery["embeddings"] = torch.eye(8)[:2]
            torch.save(gallery, gallery_path)
            probes = torch.tensor([[0.6, 0., 0.8, 0., 0., 0., 0., 0.],
                                   [0., 0., 1., 0., 0., 0., 0., 0.]])
            with patch("src.inference.encode", return_value=probes):
                results = match(tmp / "best.pt", images, gallery_path, threshold=0.6)
            self.assertEqual(results[0]["identity"], "finger-a")
            self.assertIsNone(results[1]["identity"])
            self.assertEqual(results[1]["nearest_identity"], "finger-a")

    def test_training_fixes_no_decay_cosine_floor_plateau_resume_triplet_warmup_and_bn_freeze(self):
        from src.data import PKBatchSampler
        from src.models import build_model
        from src.training import _build_optimizer_groups

        # 1. no_weight_decay_1d puts 1D/bias/pos_embed/cls_token into 0.0 decay groups.
        cfg = config()
        model = build_model(cfg["model"], preprocessing=cfg["preprocessing"])
        groups = _build_optimizer_groups(model, cfg["training"], transfer=False)
        decay_groups = [g for g in groups if g["weight_decay"] > 0]
        nodecay_groups = [g for g in groups if g["weight_decay"] == 0]
        self.assertTrue(decay_groups and nodecay_groups)
        nodecay_ids = {id(p) for g in nodecay_groups for p in g["params"]}
        self.assertIn(id(model.backbone.pos_embed), nodecay_ids)
        self.assertIn(id(model.backbone.cls_token), nodecay_ids)
        for p in model.parameters():
            if p.ndim <= 1:
                self.assertIn(id(p), nodecay_ids)

        # 2. Cosine floor keeps final LR >= min_lr_ratio * base_lr & triplet_warmup zeros epoch 0 triplet contribution.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cos_cfg = copy.deepcopy(cfg)
            cos_cfg["training"].update(max_epochs=4, warmup_epochs=1, min_lr_ratio=0.1, triplet_warmup_epochs=2)
            _, hist = train(cos_cfg, loader(), tmp / "cos", synthetic=True)
            base_lr = cos_cfg["training"]["scratch_lr"]
            expected_last = base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 2 / 3)))
            self.assertAlmostEqual(hist[-1]["learning_rates"][0], expected_last, places=7)
            self.assertGreaterEqual(hist[-1]["learning_rates"][0], base_lr * 0.1)
            # Epoch 0 has triplet weight 0 -> total loss equals cross_entropy.
            self.assertAlmostEqual(hist[0]["loss"], hist[0]["cross_entropy"], places=5)
            # Epoch 2 has full triplet weight -> total loss = CE + triplet.
            self.assertAlmostEqual(hist[2]["loss"], hist[2]["cross_entropy"] + hist[2]["triplet"], places=5)

        # 3. Plateau dynamic LR decays after patience on flat validation FNMR and reproduces on resume.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            plat_cfg = copy.deepcopy(cfg)
            plat_cfg["training"].update(
                max_epochs=5, warmup_epochs=1, lr_scheduler="plateau",
                plateau_factor=0.5, plateau_patience=1, min_lr_ratio=0.01,
            )
            flat_val = lambda m: {"fnmr": 0.25, "rank1": 0.5}
            full_m, full_h = train(plat_cfg, loader(), tmp / "full", validate=flat_val, synthetic=True)
            # Should drop LR after plateau patience expires (ep1 sets best, ep2 bad=1, ep3 bad=2 -> decays for ep4).
            self.assertLess(full_h[-1]["learning_rates"][0], full_h[1]["learning_rates"][0])
            train(plat_cfg, loader(), tmp / "res", validate=flat_val, stop_after=3, synthetic=True)
            res_m, res_h = train(plat_cfg, loader(), tmp / "res", validate=flat_val,
                                 resume=tmp / "res/latest.pt", synthetic=True)
            self.assertEqual([r["learning_rates"] for r in full_h], [r["learning_rates"] for r in res_h])
            for k, v in full_m.state_dict().items():
                torch.testing.assert_close(v, res_m.state_dict()[k], rtol=0, atol=0)

        # 4. freeze_backbone_bn keeps SHViT BatchNorm2d running stats untouched during training.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shvit_cfg = load_config(PROJECT_ROOT / "configs/experiments/shvit_s1.yaml", {
                "model": {"initialization": "scratch", "num_classes": 2, "embedding_dim": 8},
                "training": {"max_epochs": 1, "warmup_epochs": 0, "triplet_warmup_epochs": 0, "mixed_precision": False, "freeze_backbone_bn": True},
            })
            trained_shvit, _ = train(shvit_cfg, loader(), tmp / "shvit_bn", synthetic=True)
            bns = [m for m in trained_shvit.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
            self.assertTrue(bns)
            self.assertTrue(all(int(m.num_batches_tracked) == 0 for m in bns))

        # 5. Mixed-database PKBatchSampler mixes all databases in each batch and preserves resume contract.
        fake_rows = []
        for db in ("db_a", "db_b"):
            for i in range(4):
                for a in range(3):
                    fake_rows.append({
                        "split": "train", "database": db, "identity": f"{db}_{i}",
                        "archive": db, "member": f"{i}_{a}", "path": f"{db}/{i}_{a}.png",
                        "pixel_sha256": f"{db}_{i}_{a}",
                    })
        sampler = PKBatchSampler(fake_rows, p=4, k=2, seed=42, batch_mixing="mixed_databases")
        batches = list(sampler)
        self.assertEqual(sampler.metadata["policy"], "mixed_database_stratified")
        self.assertEqual(len(batches), 2)
        for batch in batches:
            dbs = {fake_rows[idx]["database"] for idx in batch}
            self.assertEqual(dbs, {"db_a", "db_b"})
        self.assertEqual(sampler.last_usage["batches"], 2)

        # 6. ArcFace loss variants train with finite loss/gradients and scratch_drop_path_rate applies to DeiT only on scratch.
        with tempfile.TemporaryDirectory() as tmp:
            arc_cfg = copy.deepcopy(cfg)
            arc_cfg["model"]["kwargs"]["depth"] = 2
            arc_cfg["training"].update(loss="arcface_batch_hard_triplet", arcface_scale=16.0, arcface_margin=0.2,
                                       max_epochs=2, warmup_epochs=0, triplet_warmup_epochs=0)
            arc_m, arc_h = train(arc_cfg, loader(), Path(tmp) / "arc", synthetic=True)
            self.assertEqual(len(arc_h), 2)
            self.assertTrue(all(math.isfinite(row["loss"]) for row in arc_h))
            # scratch_drop_path_rate applied to scratch DeiT blocks (default 0.1 from base.yaml).
            drop_probs = [m.drop_prob for m in arc_m.backbone.modules() if hasattr(m, "drop_prob")]
            self.assertTrue(drop_probs)
            self.assertAlmostEqual(max(drop_probs), arc_cfg["model"]["scratch_drop_path_rate"], places=6)


if __name__ == "__main__":
    unittest.main()
