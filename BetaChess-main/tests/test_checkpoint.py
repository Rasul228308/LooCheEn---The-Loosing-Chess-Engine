"""Checkpoint lifecycle tests.

Covers the 2026-08-29 incident: _cleanup_old_checkpoints(keep_last=3) wiped
the pinned SPRT baseline and benchmark anchor checkpoints mid-block (gate
crash at iter35; iter23 anchor + iter28 reference files destroyed). The fix:
keep_last=10 + a protected set that is never deleted.
"""

import os
import shutil
import tempfile
import unittest

from beta_chess.checkpoint import _cleanup_old_checkpoints


class CleanupOldCheckpointsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self._old_cwd = os.getcwd()
        os.makedirs(os.path.join(self._tmp, "model_data"), exist_ok=True)
        os.chdir(self._tmp)
        for n in range(8, 14):
            open(os.path.join(self._tmp, "model_data", f"current_net_b8c128_iter{n}.pth.tar"), "w").close()

    def tearDown(self):
        os.chdir(self._old_cwd)
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _names(self):
        return sorted(os.listdir(os.path.join(self._tmp, "model_data")))

    def test_keeps_newest_without_protected(self):
        _cleanup_old_checkpoints(keep_last=3)
        names = self._names()
        self.assertEqual(
            names,
            [
                "current_net_b8c128_iter11.pth.tar",
                "current_net_b8c128_iter12.pth.tar",
                "current_net_b8c128_iter13.pth.tar",
            ],
        )

    def test_protected_never_deleted(self):
        baseline = os.path.join(self._tmp, "model_data", "current_net_b8c128_iter9.pth.tar")
        _cleanup_old_checkpoints(keep_last=3, protected=[baseline])
        names = self._names()
        self.assertIn("current_net_b8c128_iter9.pth.tar", names)
        # Still cleaned the unprotected tail below the kept window.
        self.assertNotIn("current_net_b8c128_iter8.pth.tar", names)

    def test_protected_all_newest(self):
        all_paths = [os.path.join(self._tmp, "model_data", f"current_net_b8c128_iter{n}.pth.tar") for n in range(8, 14)]
        _cleanup_old_checkpoints(keep_last=2, protected=all_paths)
        self.assertEqual(len(self._names()), 6)

    def test_dry_run_does_not_delete(self):
        doomed = _cleanup_old_checkpoints(keep_last=3, dry_run=True)
        # No file removed
        names = self._names()
        self.assertEqual(len(names), 6)
        # Reports would-delete entries (oldest 3) 
        self.assertEqual(len(doomed), 3)
        self.assertIn("current_net_b8c128_iter8.pth.tar", [os.path.basename(p) for p in doomed])

    def test_protected_in_doomed_raises(self):
        # Defensive guard: even in dry-run, a protected path must never appear
        # in the would-delete list (protected paths are excluded from candidates,
        # so this is belt-and-suspenders; the meaningful check is below).
        baseline = os.path.join(self._tmp, "model_data", "current_net_b8c128_iter10.pth.tar")
        doomed = _cleanup_old_checkpoints(keep_last=2, protected=[baseline], dry_run=True)
        for p in doomed:
            self.assertNotIn(os.path.abspath(p), {os.path.abspath(baseline)})
        # And the protected file still exists after a real (non-dry) run.
        _cleanup_old_checkpoints(keep_last=2, protected=[baseline])
        self.assertTrue(os.path.exists(baseline))


if __name__ == "__main__":
    unittest.main()
