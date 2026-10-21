"""Integration checks for leakage prevention and archive handling."""
import csv
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

from PIL import Image

SPEC = importlib.util.spec_from_file_location("prepare_dataset", Path(__file__).resolve().parents[1] / "scripts/prepare_dataset.py")
prep = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prep
SPEC.loader.exec_module(prep)


class PreparationTests(unittest.TestCase):
    def bundle(self, path, *, conflict=False):
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, "w") as z:
            for subject in range(1, 11):
                for hand in ("left", "right"):
                    data = io.BytesIO()
                    color = 1 if conflict else subject * 10 + (hand == "right")
                    Image.new("L", (8, 8), color).save(data, format="BMP")
                    member = f"Finger Vein Database/{subject:03}/{hand}/index_1.bmp"
                    z.writestr(member, data.getvalue())
            z.writestr("__MACOSX/Finger Vein Database/._sample.bmp", b"junk")
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("bundle/001/Finger Vein Database.zip", inner.getvalue())

    def test_nested_bundle_person_split_reproducibility_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "bundle.zip"
            self.bundle(source)
            for name in ("first", "second"):
                summary = prep.prepare(source, root / name, root / ".env", 42, root)
                self.assertEqual([summary["splits"][s]["people"] for s in ("train", "val", "test")], [6, 2, 2])
                with (root / name / "manifest.csv").open() as f:
                    rows = list(csv.DictReader(f))
                people, pixels = {}, {}
                for row in rows:
                    self.assertEqual(people.setdefault(row["group"], row["split"]), row["split"])
                    self.assertEqual(pixels.setdefault(row["pixel_sha256"], row["split"]), row["split"])
                    self.assertTrue((root / name / row["path"]).is_file())
                self.assertEqual(len(rows), 20)
            self.assertEqual((root / "first/manifest.csv").read_bytes(), (root / "second/manifest.csv").read_bytes())
            with self.assertRaisesRegex(ValueError, "already exists"):
                prep.prepare(source, root / "first", root / ".env", 42, root)

    def test_conflicting_identical_images_leave_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.bundle(root / "bundle.zip", conflict=True)
            with self.assertRaisesRegex(ValueError, "conflicting identities"):
                prep.prepare(root / "bundle.zip", root / "output", root / ".env", 42, root)
            self.assertFalse((root / "output").exists())

    def test_archive_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / "bundle.zip", "w") as z:
                z.writestr("../escape.zip", b"bad")
            with self.assertRaisesRegex(ValueError, "Unsafe archive member"):
                prep.prepare(root / "bundle.zip", root / "output", root / ".env", 42, root)
            self.assertFalse((root / "escape.zip").exists())


if __name__ == "__main__":
    unittest.main()
