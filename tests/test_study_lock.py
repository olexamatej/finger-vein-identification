"""Exercise cross-process locking on the filesystem used for studies."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.reproduce_results import _lock
from src.experiments import read_json, store_once


class StudyLockTests(unittest.TestCase):
    def test_targeted_runs_share_study_but_exclude_same_run_and_whole_study(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = """
import sys
from pathlib import Path
from scripts.reproduce_results import _lock
from src.experiments import store_once

root = Path(sys.argv[1])
with _lock(root / ".lock", shared=True), _lock(root / "runs" / "one" / ".lock"):
    print("locked", flush=True)
    sys.stdin.readline()
    store_once(root / "inputs.json", {"version": 1})
"""
            with subprocess.Popen(
                [sys.executable, "-c", worker, str(root)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            ) as peer:
                try:
                    self.assertEqual(peer.stdout.readline().strip(), "locked")
                    with _lock(root / ".lock", shared=True), _lock(root / "runs" / "two" / ".lock"):
                        with self.assertRaisesRegex(SystemExit, "Another process holds"):
                            with _lock(root / "runs" / "one" / ".lock"):
                                self.fail("The same run lock was acquired twice")
                        peer.stdin.write("\n")
                        peer.stdin.flush()
                        store_once(root / "inputs.json", {"version": 1})
                        self.assertEqual(read_json(root / "inputs.json"), {"version": 1})
                    with self.assertRaisesRegex(SystemExit, "Another process holds"):
                        # Hold a reader while a whole-study writer attempts entry.
                        with _lock(root / ".lock", shared=True), _lock(root / ".lock"):
                            self.fail("An exclusive study lock bypassed a shared lock")
                    self.assertEqual(peer.wait(timeout=20), 0)
                finally:
                    if peer.poll() is None:
                        peer.kill()
            with _lock(root / ".lock"), _lock(root / "runs" / "one" / ".lock"):
                self.assertEqual(read_json(root / "inputs.json"), {"version": 1})
