"""Latency statistics, CUDA measurement boundaries, and the CPU entry point."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from scripts.benchmark import main
from src.benchmark import _measure_latency
from src.config import PROJECT_ROOT, load_config
from src.models import build_model


class BenchmarkTests(unittest.TestCase):
    def test_synchronizes_on_both_sides_and_excludes_warmup(self):
        events = []
        timestamps = iter((0, 8_000_000, 10_000_000, 12_000_000, 20_000_000, 24_000_000))

        def clock():
            events.append("clock")
            return next(timestamps)

        with patch("src.benchmark.perf_counter_ns", side_effect=clock):
            result = _measure_latency(lambda: events.append("encode"), 2, 3,
                                      synchronize=lambda: events.append("synchronize"))

        self.assertEqual(events, ["encode"] * 2 + ["synchronize", "clock", "encode", "synchronize", "clock"] * 3)
        self.assertEqual(result, {"median_ms": 4.0, "p95_ms": 8.0})

    def test_cpu_cli_reports_checkpoint_image_and_separate_preparation(self):
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)
        config = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml", {
            "model": {"initialization": "scratch", "embedding_dim": 8, "kwargs": {"depth": 1}},
        })
        model = build_model(config["model"], preprocessing=config["preprocessing"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint, image, output = (root / name for name in ("model.pt", "probe.png", "latency.json"))
            torch.save({"config": config, "model": model.state_dict()}, checkpoint)
            Image.new("L", (64, 24), 127).save(image)
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                main(["--checkpoint", str(checkpoint), "--image", str(image), "--output", str(output),
                      "--device", "cpu", "--num-threads", "1", "--warmup", "1", "--iterations", "3"])
            result = json.loads(output.read_text())
            self.assertEqual(result, json.loads(stdout.getvalue()))
            self.assertEqual(result["input_shape"], [1, 3, 224, 224])
            self.assertEqual(result["embedding_dim"], 8)
            self.assertEqual(result["torch_num_threads"], 1)
            self.assertEqual(result["iterations"], 3)
            self.assertEqual(result["device"], "cpu")
            self.assertTrue(result["hardware"]["cpu"])
            for phase in ("embedding", "preprocessing"):
                self.assertGreater(result[phase]["median_ms"], 0)
                self.assertGreaterEqual(result[phase]["p95_ms"], result[phase]["median_ms"])

    def test_shvit_benchmark_reports_fused_conv_bn_latency(self):
        from src.benchmark import benchmark_extraction

        config = load_config(PROJECT_ROOT / "configs/experiments/shvit_s1.yaml", {
            "model": {"initialization": "scratch", "embedding_dim": 8},
        })
        model = build_model(config["model"], preprocessing=config["preprocessing"])
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "probe.png"
            Image.new("L", (64, 24), 127).save(image)
            report = benchmark_extraction(model, image, warmup=0, iterations=2)
        self.assertIn("fused_bn", report)
        self.assertEqual(report["fused_bn"]["fused_layers"], 73)
        self.assertLess(report["fused_bn"]["max_abs_diff"], 1e-4)
        self.assertGreater(report["fused_bn"]["embedding"]["median_ms"], 0)


if __name__ == "__main__":
    unittest.main()
