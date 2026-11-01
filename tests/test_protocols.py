"""Frozen protocol identity, session, person split, and pair selection rules."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from src.data import fingerprint
from src.protocols import build_protocol, load_protocol, prepare_protocols
from test_data import fixture, write_manifest


class ProtocolTests(unittest.TestCase):
    def test_closed_open_sessions_pairs_and_model_independence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows, config = fixture(root)
            config["protocol"].update(output_dir=str(root/"protocols"),
                                      gallery_sessions={"fv_usm": "1"}, probe_sessions={"fv_usm": "2"})
            paths = prepare_protocols(config)
            self.assertEqual(set(paths), {"val-closed", "val-open", "test-closed", "test-open"})
            closed = load_protocol(paths["val-closed"], config)
            opened = load_protocol(paths["val-open"], config)
            for db, protocol in closed["databases"].items():
                gallery, probes = protocol["gallery"], protocol["probes"]
                self.assertTrue(set(probes["identities"]) <= set(gallery["identities"]))
                self.assertFalse(set(gallery["pixel_sha256"]) & set(probes["pixel_sha256"]))
                pairs = protocol["pairs"].tolist()
                self.assertTrue(any(probes["people"][p] == gallery["people"][g]
                                    and probes["identities"][p] != gallery["identities"][g] for p,g in pairs))
                if db == "fv_usm":
                    self.assertEqual({r["session"] for r in gallery["rows"]}, {"1"})
                    self.assertEqual({r["session"] for r in probes["rows"]}, {"2"})
                open_db = opened["databases"][db]
                enrolled = set(open_db["gallery"]["people"])
                unknown = {p for i,p in zip(open_db["probes"]["identities"], open_db["probes"]["people"])
                           if i not in open_db["gallery"]["identities"]}
                self.assertTrue(unknown)
                self.assertFalse(unknown & enrolled)
                self.assertLess(len(open_db["gallery"]["identities"]), len(gallery["identities"]))
            changed = copy.deepcopy(config)
            changed["runtime"]["seed"] = 69
            changed["model"].update(name="shvit_s1", timm_name="shvit_s1.in1k", feature_dim=320)
            self.assertEqual(prepare_protocols(changed), paths)
            shuffled = build_protocol(list(reversed(rows)), "val", "closed", config["protocol"], 42)
            normal = build_protocol(rows, "val", "closed", config["protocol"], 42)
            self.assertEqual(shuffled, normal)
            saved = json.loads(Path(paths["val-closed"]).read_text())
            saved["databases"]["fv_usm"]["pairs"].pop()
            Path(paths["val-closed"]).write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "content changed"):
                load_protocol(paths["val-closed"], config)

    def test_duplicate_pixels_across_sessions_keep_a_valid_cross_session_pair(self):
        with tempfile.TemporaryDirectory() as temporary:
            rows, config = fixture(Path(temporary))
            rows = [r for r in rows if r["split"] == "val" and r["database"] == "fv_usm"]
            identity = rows[0]["identity"]
            # Session 2 duplicates one session-1 image; the OTHER session-1
            # acquisition still provides a valid gallery/probe pair.
            rows[2]["pixel_sha256"] = rows[0]["pixel_sha256"]
            config["protocol"].update(gallery_sessions={"fv_usm":"1"}, probe_sessions={"fv_usm":"2"})
            result = build_protocol(rows,"val","closed",config["protocol"],42)
            data = result["databases"]["fv_usm"]
            self.assertIn(identity,data["gallery"]["identities"])
            self.assertFalse(set(data["gallery"]["pixel_sha256"]) & set(data["probes"]["pixel_sha256"]))
            with self.assertRaisesRegex(ValueError,"protocol_seed"):
                build_protocol(rows,"val","closed",config["protocol"],-1)

    def test_separate_validation_people_and_singleton_exclusion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows, config = fixture(root)
            for row in rows:
                if row["split"] == "test":
                    row["split"] = "val"
            write_manifest(root, rows)
            config["protocol"].update(output_dir=str(root/"protocols"), validation_calibration_fraction=.5,
                                      gallery_sessions={"fv_usm": "1"}, probe_sessions={"fv_usm": "2"})
            paths = prepare_protocols(config, ("val",))
            selection = load_protocol(paths["val-selection-closed"], config)
            calibration = load_protocol(paths["val-calibration-closed"], config)
            for db in selection["databases"]:
                a = set(selection["databases"][db]["gallery"]["people"])
                b = set(calibration["databases"][db]["gallery"]["people"])
                self.assertFalse(a & b)
            small = [r for r in rows if r["split"] == "val" and r["database"] == "mmcbnu"]
            identity = small[0]["identity"]
            small = [r for r in small if r["identity"] != identity] + [small[0]]
            result = build_protocol(small, "val", "closed", config["protocol"], 42)
            self.assertNotIn(identity, result["databases"]["mmcbnu"]["gallery"]["identities"])
            self.assertEqual(result["databases"]["mmcbnu"]["summary"]["exclusions"]["finger_fewer_than_two_acquisitions"], 1)


if __name__ == "__main__":
    unittest.main()
