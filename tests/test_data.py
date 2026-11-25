"""Manifest leakage, nested people, actual batch sampling, and training resume."""
from collections import Counter
import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from src.config import PROJECT_ROOT, load_config
from src.data import (ManifestDataset, PKBatchSampler, make_training_loader, person_subsets, read_manifest)
from src.training import train


def write_manifest(root, rows):
    with (root / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture(root):
    rows = []
    for database, view in (("fv_usm", "extractedvein"), ("mmcbnu", "ROIs")):
        for person in range(12):
            split = "train" if person < 8 else "val" if person < 10 else "test"
            for finger in range(2):
                for acquisition in range(3):
                    index = len(rows)
                    relative = f"{split}/{database}/{person}-{finger}-{acquisition}.png"
                    path = root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    image = Image.new("RGB", (24, 8), (index // 256, index % 256, 60))
                    image.save(path)
                    rows.append({"archive": "fixture.zip", "member": relative, "database": database,
                        "subject": str(person), "finger": str(finger), "view": view,
                        "session": str(acquisition // 2 + 1), "identity": f"{database}/{person}/{finger}",
                        "group": f"{database}/{person}", "split": split, "path": relative,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                        "width": "24", "height": "8", "mode": "RGB"})
    write_manifest(root, rows)
    cfg = load_config(PROJECT_ROOT / "configs/experiments/deit_tiny.yaml", {
        "data": {"root": str(root), "manifest": str(root / "manifest.csv"),
                 "artifact_dir": str(root / "artifacts"), "sources": ["fv_usm", "mmcbnu"]},
        "model": {"initialization": "scratch", "embedding_dim": 8, "kwargs": {"depth": 1, "drop_rate": .1}},
        "training": {"identities_per_batch": 2, "acquisitions_per_identity": 4,
                     "batches_per_epoch": 2, "max_epochs": 2, "warmup_epochs": 0, "triplet_warmup_epochs": 0},
    })
    return rows, cfg


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_augmentation_repeats_with_a_fresh_persistent_loader(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, config = fixture(Path(temporary))
            config["runtime"].update(num_workers=2, persistent_workers=True)
            config["preprocessing"]["augmentation"].update(enabled=True, brightness=.2, contrast=.2)
            _, full, _ = make_training_loader(config)
            full.batch_sampler.set_epoch(0)
            first = list(full)
            full.batch_sampler.set_epoch(1)
            expected = list(full)
            _, resumed, _ = make_training_loader(config)
            resumed.batch_sampler.set_epoch(1)
            actual = list(resumed)
            self.assertEqual(len(expected), len(actual))
            self.assertFalse(torch.equal(first[0][0], expected[0][0]))
            for (images, labels), (resumed_images, resumed_labels) in zip(expected, actual):
                torch.testing.assert_close(images, resumed_images, atol=0, rtol=0)
                torch.testing.assert_close(labels, resumed_labels, atol=0, rtol=0)

    def test_leakage_is_rejected_before_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, cfg = fixture(root)
            cfg["data"]["sources"] = ["fv_usm"]
            train_row = next(r for r in rows if r["split"] == "train" and r["database"] == "mmcbnu")
            index = next(i for i, r in enumerate(rows) if r["split"] == "val" and r["database"] == "mmcbnu")
            for key in ("group", "identity", "pixel_sha256"):
                changed = copy.deepcopy(rows)
                changed[index][key] = train_row[key]
                write_manifest(root, changed)
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"Cross-split {key}"):
                    read_manifest(cfg["data"])

    def test_missing_files_and_path_escape_and_summary_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, cfg = fixture(root)
            original = rows[0]["path"]
            rows[0]["path"] = "../escape.png"
            write_manifest(root, rows)
            with self.assertRaisesRegex(ValueError, "escapes"):
                read_manifest(cfg["data"])
            rows[0]["path"] = original
            write_manifest(root, rows)
            (root / "summary.json").write_text(json.dumps({"seed": 42, "splits": {s: {"images": 0} for s in ("train", "val", "test")}}))
            with self.assertRaisesRegex(ValueError, "summary"):
                read_manifest(cfg["data"])
            (root / "summary.json").unlink()
            (root / original).unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Missing prepared image"):
                read_manifest(cfg["data"])

    def test_common_views_exclude_alternates_and_nupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, cfg = fixture(root)
            # Metadata-only changes reuse existing fixture files, retaining split disjointness.
            for index, view in enumerate(("FV1", "FV2")):
                rows[index]["database"] = "thu"
                rows[index]["group"] = f"thu/person{index}"
                rows[index]["identity"] = f"thu/finger{index}"
                rows[index]["view"] = view
            rows[2].update(database="nupt", group="nupt/person", identity="nupt/finger")
            rows[3]["view"] = "raw_data"
            rows[4]["database"] = "mmcbnu"
            rows[4]["group"], rows[4]["identity"] = "mmcbnu/extra", "mmcbnu/extra/finger"
            rows[4]["view"] = "Captured images"
            write_manifest(root, rows)
            cfg["data"]["sources"] = ["fv_usm", "mmcbnu", "thu"]
            filtered, audit = read_manifest(cfg["data"])
            self.assertEqual(sum(r["database"] == "thu" for r in filtered), 1)
            self.assertTrue(all(r["view"] == "FV2" for r in filtered if r["database"] == "thu"))
            self.assertFalse(any(r["database"] == "nupt" for r in filtered))
            self.assertEqual(audit["exclusions"]["alternative_view"], 3)
            self.assertEqual(audit["exclusions"]["source_filter"], 1)

    def test_nested_subsets_shared_across_models_seeds_and_row_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, cfg = fixture(Path(tmp))
            subsets = person_subsets(rows, cfg["data"])
            self.assertEqual(subsets, person_subsets(list(reversed(rows)), cfg["data"]))
            for db in ("fv_usm", "mmcbnu"):
                self.assertEqual([len(subsets[str(f)][db]) for f in (.25, .5, 1.)], [2, 4, 8])
                self.assertTrue(set(subsets["0.25"][db]) < set(subsets["0.5"][db]) < set(subsets["1.0"][db]))
            cfg["data"]["subset_fraction"] = .25
            first, loader, audit = make_training_loader(cfg)
            cfg["runtime"]["seed"] = 69
            cfg["model"].update(name="shvit_s1", timm_name="shvit_s1.in1k", feature_dim=320)
            second, other, _ = make_training_loader(cfg)
            self.assertEqual(first["data_provenance"]["subset_id"], second["data_provenance"]["subset_id"])
            self.assertEqual(loader.dataset.class_mapping, other.dataset.class_mapping)
            self.assertEqual(len(loader.dataset), 2 * 2 * 2 * 3)
            self.assertEqual(sorted(loader.dataset.class_mapping.values()), list(range(8)))
            self.assertEqual(audit["training_classes"], 8)
            sample = loader.dataset.sample(0)
            self.assertEqual(sample["image"].shape, (3, 224, 224))
            self.assertEqual(sample["content_mask"].shape, (1, 224, 224))
            val_rows = [r for r in rows if r["split"] == "val"]
            val = ManifestDataset(val_rows, cfg["data"]["root"], loader.dataset.preprocessing)
            self.assertNotIn(val.sample(0)["identity"], loader.dataset.class_mapping)
            with self.assertRaisesRegex(ValueError, "Only training"):
                val[0]

    def test_integer_and_float_fractions_build_identical_full_loaders(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, config = fixture(root)
            full_people, full_mapping = None, None
            cases = ((1, [.25, .5, 1.0], {"0.25", "0.5", "1.0"}),
                     (1.0, [.25, .5, 1], {"0.25", "0.5", "1.0"}),
                     (1, [1], {"1.0"}), (1.0, [1], {"1.0"}),
                     (.4, [.2, .6], {"0.2", "0.4", "0.6"}))
            for index, (active, grid, expected_keys) in enumerate(cases):
                with self.subTest(active=active, grid=grid):
                    candidate = copy.deepcopy(config)
                    candidate["data"].update(subset_fraction=active, subset_fractions=grid,
                                             artifact_dir=str(root/f"artifacts-{index}"))
                    resolved, loader, audit = make_training_loader(candidate)
                    self.assertEqual(loader.runtime_observations["dataloader"]["num_workers"], 0)
                    self.assertIsNone(loader.runtime_observations["dataloader"]["prefetch_factor"])
                    self.assertIn("training_loader_setup", loader.runtime_observations["timings_seconds"])
                    usage = audit["sampler_epoch_zero"]["databases"]["fv_usm"]
                    self.assertEqual(usage["batches"], 2)  # both mixed-database batches include fv_usm
                    self.assertEqual(usage["identities_sampled"], resolved["training"]["identities_per_batch"])
                    self.assertLessEqual(usage["identities_sampled"], usage["eligible_identities"])
                    people = {r["group"] for r in loader.dataset.rows}
                    artifacts = list(Path(resolved["data"]["artifact_dir"]).glob("*/subsets.json"))
                    self.assertEqual(len(artifacts), 1)
                    subsets = json.loads(artifacts[0].read_text())
                    self.assertEqual(set(subsets), expected_keys)
                    if active == 1:
                        if full_people is None:
                            full_people, full_mapping = people, loader.dataset.class_mapping
                        self.assertEqual(people, full_people)
                        self.assertEqual(loader.dataset.class_mapping, full_mapping)
                    self.assertTrue(all(r["split"] == "train" for r in loader.dataset.rows))
                    images, labels = next(iter(loader))
                    self.assertEqual(len(images), len(labels))

    def test_sampler_batches_distinct_acquisitions_round_robin_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, _ = fixture(Path(tmp))
            rows = [r for r in rows if r["split"] == "train"]
            sampler = PKBatchSampler(rows, p=5, k=4, seed=42)
            batches = list(sampler)
            self.assertEqual(len(batches), len(sampler))
            self.assertEqual([rows[b[0]]["database"] for b in batches[:4]], ["fv_usm", "mmcbnu"] * 2)
            seen = set()
            for batch in batches:
                selected = [rows[i] for i in batch]
                seen.update(r["identity"] for r in selected)
                self.assertEqual(len({r["database"] for r in selected}), 1)
                identities = Counter(r["identity"] for r in selected)
                self.assertEqual(len(identities), 5)
                self.assertEqual(set(identities.values()), {3})  # adapts K=4 to three real acquisitions
                self.assertEqual(len({r["pixel_sha256"] for r in selected}), len(batch))
                self.assertEqual(len({(r["archive"], r["member"]) for r in selected}), len(batch))
            self.assertEqual(seen, {r["identity"] for r in rows})
            self.assertEqual(sampler.last_usage, sampler.planned_usage(0))
            for database, usage in sampler.last_usage["databases"].items():
                self.assertEqual(usage["identities_sampled"], sampler.metadata["databases"][database]["eligible_identities"])
            self.assertEqual(sampler.metadata["train_identities"], len({row["identity"] for row in rows}))
            self.assertIn("Classifier retains", sampler.metadata["class_usage_policy"])
            sampler.set_epoch(3)
            state = sampler.state_dict()
            other = PKBatchSampler(rows, p=5, k=4, seed=42)
            other.load_state_dict(state)
            self.assertEqual(list(sampler), list(other))
            self.assertNotEqual(list(sampler), batches)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                PKBatchSampler(rows, p=5, k=4, seed=43).load_state_dict(state)
            with self.assertRaisesRegex(ValueError, "Each training database"):
                PKBatchSampler(rows[:1])

    def test_sampler_does_not_manufacture_distinct_acquisitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, _ = fixture(Path(tmp))
            rows = [r for r in rows if r["split"] == "train"]
            # Keep only two decoded acquisitions for a finger, with a third duplicate.
            rows[2]["pixel_sha256"] = rows[1]["pixel_sha256"]
            sampler = PKBatchSampler(rows, p=16, k=4)
            self.assertEqual(sampler.metadata["databases"]["fv_usm"]["excluded_duplicate_acquisitions"], 1)
            for batch in sampler:
                pixels = [rows[i]["pixel_sha256"] for i in batch]
                self.assertEqual(len(set(pixels)), len(batch))
            preprocessing = {"mean": [.485,.456,.406], "std": [.229,.224,.225], "interpolation": "bicubic", "input_size": 224}
            dataset = ManifestDataset(rows, tmp, preprocessing, {r["identity"]: i for i,r in enumerate(rows)})
            (Path(tmp) / rows[0]["path"]).write_bytes(b"changed file")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                dataset[0]

    def test_actual_batch_sampler_checkpoint_and_exact_training_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, raw = fixture(root)
            cfg, full_loader, _ = make_training_loader(raw)
            full, _ = train(cfg, full_loader, root / "full")
            cfg, partial_loader, _ = make_training_loader(raw)
            train(cfg, partial_loader, root / "partial", stop_after=1)
            checkpoint = root / "partial/latest.pt"
            saved = torch.load(checkpoint, weights_only=True)
            self.assertEqual(saved["class_mapping"], partial_loader.dataset.class_mapping)
            self.assertEqual(saved["sampler"]["settings"]["policy"], "mixed_database_stratified")
            cfg, resumed_loader, _ = make_training_loader(raw)
            resumed, _ = train(cfg, resumed_loader, root / "partial", resume=checkpoint)
            for key, value in full.state_dict().items():
                torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)
            changed_seed = copy.deepcopy(cfg)
            changed_seed["runtime"]["seed"] += 1
            with self.assertRaisesRegex(ValueError, "seed"):
                train(changed_seed, resumed_loader, root / "partial", resume=checkpoint)
            cfg["data_provenance"]["subset_id"] = "changed"
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                train(cfg, resumed_loader, root / "partial", resume=checkpoint)
            cfg["data_provenance"] = saved["config"]["data_provenance"]
            resumed_loader.dataset.class_mapping = {"changed": 0}
            with self.assertRaisesRegex(ValueError, "mapping"):
                train(cfg, resumed_loader, root / "partial", resume=checkpoint)


if __name__ == "__main__":
    unittest.main()
