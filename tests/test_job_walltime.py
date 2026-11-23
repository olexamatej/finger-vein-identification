"""MetaCentrum PBS limits include scheduler headroom."""
from pathlib import Path
import re
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


class JobWalltimeTests(unittest.TestCase):
    def test_all_pbs_defaults_are_strictly_below_24_hours(self):
        for path in (ROOT / "jobs").glob("*.pbs"):
            with self.subTest(script=path.name):
                match = re.search(r"^#PBS -l walltime=(\d+):(\d\d):(\d\d)$", path.read_text(), re.MULTILINE)
                self.assertIsNotNone(match)
                hours, minutes, seconds = map(int, match.groups())
                self.assertLess(hours * 3600 + minutes * 60 + seconds, 86400)

    def test_reserve_rounding_rejects_exactly_24_hours_and_more(self):
        for duration, expected in (("18:00:00", "22:30:00"), ("19:11:59", "23:59:59"),
                                   ("19:12:00", None), ("24:00:00", None)):
            with self.subTest(duration=duration):
                result = subprocess.run(["bash", "jobs/walltime.sh", duration], cwd=ROOT,
                                        capture_output=True, text=True)
                if expected is None:
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("strictly below 24 hours", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)

    def test_training_wrapper_rejects_an_unschedulable_budget(self):
        def budget(value):
            return subprocess.run(["bash", "-c", 'source jobs/common.sh; JOB_MAX_WALL_HOURS=$1 job_training_hours',
                                   "test", value], cwd=ROOT, capture_output=True, text=True)

        self.assertEqual(budget("").stdout.strip(), "18")
        self.assertEqual(budget("2.5").stdout.strip(), "2.5")
        self.assertEqual(budget("19.2").returncode, 2)
        self.assertEqual(budget("nan").returncode, 2)
