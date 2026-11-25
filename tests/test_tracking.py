"""Tracking is optional, preserves run IDs, and closes on training failure."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

from src.config import PROJECT_ROOT, load_config
from src.tracking import tracking_run
from src.training import train


class TrackingTests(unittest.TestCase):
    def test_disabled_tracking_does_not_start_sdk(self):
        with tempfile.TemporaryDirectory() as tmp, patch("wandb.init") as init:
            with tracking_run({"tracking": {"enabled": False}}, Path(tmp)) as run:
                self.assertIsNone(run)
            init.assert_not_called()

    def test_training_logs_metrics_reuses_run_id_and_closes_on_error(self):
        config = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml", {
            "model": {"initialization": "scratch", "num_classes": 2, "kwargs": {"depth": 1}},
            "training": {"max_epochs": 2, "warmup_epochs": 0, "triplet_warmup_epochs": 0},
            "tracking": {"enabled": True},
        })
        batches = [(torch.randn(4, 3, 224, 224), torch.tensor([0, 0, 1, 1]))]
        run = MagicMock()
        run.id, run.project, run.entity, run.url = "saved-id", "fixture", "fixture-user", "https://wandb.ai/fixture"
        with tempfile.TemporaryDirectory() as tmp, patch("wandb.init") as init:
            init.return_value.__enter__.return_value = run
            train(config, batches, tmp, stop_after=1, synthetic=True)
            metrics = run.log.call_args.args[0]
            self.assertIn("train/loss", metrics)
            self.assertIn("lr/backbone", metrics)
            self.assertEqual(metrics["epoch"], 0)
            metadata = json.loads((Path(tmp) / "wandb-run.json").read_text())
            self.assertEqual(metadata["id"], "saved-id")
            self.assertNotIn("data", init.call_args.kwargs["config"])
            init.reset_mock()
            train(config, batches, tmp, resume=Path(tmp) / "latest.pt", synthetic=True)
            self.assertEqual(init.call_args.kwargs["id"], "saved-id")
            self.assertEqual(init.call_args.kwargs["resume"], "allow")
            init.return_value.__exit__.assert_called()
        with tempfile.TemporaryDirectory() as tmp, patch("wandb.init") as init:
            init.return_value.__enter__.return_value = run
            with self.assertRaisesRegex(ValueError, "no samples"):
                train(config, [], tmp, synthetic=True)
            self.assertIs(init.return_value.__exit__.call_args.args[0], ValueError)


if __name__ == "__main__":
    unittest.main()
