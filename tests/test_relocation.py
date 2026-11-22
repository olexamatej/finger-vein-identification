"""Path moves preserve scientific identity and never rewrite trained artifacts."""
from pathlib import Path
import tempfile
import unittest

from src.experiments import _case
from src.protocols import load_protocol, prepare_protocols
from src.relocation import relocate_data
from test_data import fixture


class RelocationTests(unittest.TestCase):
    def test_moved_data_keeps_run_protocol_and_sample_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            original = parent / "original"
            _, config = fixture(original)
            config["protocol"].update(gallery_sessions={"fv_usm": "1"}, probe_sessions={"fv_usm": "2"})
            entry = _case("movement", config, "test")
            frozen = prepare_protocols(config, ("val",))["val-closed"]
            before = load_protocol(frozen, config)
            checkpoint = parent / "opaque-checkpoint.pt"
            checkpoint.write_bytes(b"scientific artifact bytes are never migrated")
            digest = checkpoint.read_bytes()
            moved = parent / "scratch"
            original.rename(moved)
            relocated = relocate_data(config, moved)
            self.assertNotEqual(config["data"]["root"], relocated["data"]["root"])
            self.assertEqual(entry["id"], _case("movement", relocated, "test")["id"])
            after = load_protocol(frozen, relocated)
            self.assertEqual(before["protocol_id"], after["protocol_id"])
            self.assertNotEqual(before["data_root"], after["data_root"])
            for database in before["databases"]:
                for part in ("gallery", "probes"):
                    self.assertEqual(before["databases"][database][part]["rows"],
                                     after["databases"][database][part]["rows"])
                    first = after["databases"][database][part]["rows"][0]
                    from src.data import ManifestDataset
                    sample = ManifestDataset(after["databases"][database][part]["rows"], relocated["data"]["root"],
                                             relocated["preprocessing"]).sample(0)
                    self.assertEqual(sample["sample_key"], after["databases"][database][part]["sample_keys"][0])
                    self.assertEqual(sample["pixel_sha256"], first["pixel_sha256"])
            self.assertEqual(checkpoint.read_bytes(), digest)


if __name__ == "__main__":
    unittest.main()
