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
import unittest.mock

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


class AnchorManifestCleanupIntegrationTests(unittest.TestCase):
    """End-to-end manifest/cleanup integration (2026-08-29 hardening review).

    Covers the failure mode the review flagged: correct individual functions
    but a missed cleanup/path edge case. Verifies manifest<->file hash
    agreement, write-once semantics under name reuse, and that an anchor
    inside the cleanup glob scope survives a low-retention purge.
    """

    def setUp(self):
        import torch

        from beta_chess import checkpoint as cp
        from beta_chess.model import ChessNet

        self.torch = torch
        self.cp = cp
        self._tmp = tempfile.mkdtemp()
        self._old_cwd = os.getcwd()
        os.makedirs(os.path.join(self._tmp, "model_data"), exist_ok=True)
        os.chdir(self._tmp)
        # Isolate the manifest/anchors dir inside the temp model_data.
        self._patches = [
            unittest.mock.patch.object(cp, "ANCHORS_DIR", os.path.join(self._tmp, "model_data", "anchors")),
            unittest.mock.patch.object(
                cp, "ANCHORS_MANIFEST",
                os.path.join(self._tmp, "model_data", "anchors", "anchors.json"),
            ),
        ]
        for p in self._patches:
            p.start()
        self.net = ChessNet()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        os.chdir(self._old_cwd)
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _scramble(self, net):
        with self.torch.no_grad():
            for p in net.parameters():
                p.add_(1.0)

    def test_manifest_hash_writeonce_and_cleanup_survival(self):
        cp = self.cp
        name = "current_net_b8c128_iter9"  # collides with the cleanup glob
        # 1. Save anchor A; manifest sha must equal the file's actual sha256.
        entry_a = cp.save_anchor_checkpoint(self.net, name, role="test")
        self.assertTrue(os.path.exists(entry_a["path"]))
        self.assertEqual(cp._sha256_file(entry_a["path"]), entry_a["sha256"])
        manifest = cp._load_anchor_manifest()["anchors"][name]
        self.assertEqual(manifest["sha256"], entry_a["sha256"])

        # 2. Re-save the SAME name with DIFFERENT weights: write-once — the
        #    old file is untouched, a new hash-suffixed file appears, and the
        #    manifest now resolves the new content.
        old_path, old_sha = entry_a["path"], entry_a["sha256"]
        self._scramble(self.net)
        entry_b = cp.save_anchor_checkpoint(self.net, name, role="test2")
        self.assertTrue(os.path.exists(old_path), "old anchor file must remain untouched")
        self.assertEqual(cp._sha256_file(old_path), old_sha)
        self.assertNotEqual(entry_b["sha256"], old_sha)
        self.assertNotEqual(entry_b["path"], old_path)
        self.assertEqual(cp._load_anchor_manifest()["anchors"][name]["sha256"], entry_b["sha256"])

        # 3. Candidate checkpoints for cleanup scope: iter8..iter12 + the
        #    anchor file (iter9-named) inside the glob.
        for n in range(8, 13):
            open(os.path.join("model_data", f"current_net_b8c128_iter{n}.pth.tar"), "w").close()

        # 4. Cleanup with keep_last=1: everything old is doomed — including
        #    anchor A's file, which is old enough — but the anchor-protected
        #    union must keep it. Both anchor files + newest candidate survive.
        _cleanup_old_checkpoints(keep_last=1)
        self.assertTrue(os.path.exists(old_path), "manifest-pinned anchor deleted by cleanup")
        self.assertTrue(os.path.exists(entry_b["path"]), "manifest-pinned anchor deleted by cleanup")
        remaining = [f for f in os.listdir("model_data") if f.startswith("current_net_b8c128_iter")]
        self.assertIn("current_net_b8c128_iter12.pth.tar", remaining)  # newest candidate kept
        # All older top-level candidates purged; the anchors survive but live
        # in the anchors/ subdirectory, outside this listing.
        self.assertEqual(remaining, ["current_net_b8c128_iter12.pth.tar"])
        self.assertTrue(os.path.exists(os.path.join("model_data", "anchors", os.path.basename(old_path))))
        self.assertTrue(os.path.exists(os.path.join("model_data", "anchors", os.path.basename(entry_b["path"]))))

        # 5. Hash resolution still agrees after cleanup (manifest <-> file).
        self.assertEqual(cp._sha256_file(entry_b["path"]), entry_b["sha256"])

        # 6. load_anchor_checkpoint verifies the hash before loading.
        net2 = self.cp.ChessNet() if hasattr(self.cp, "ChessNet") else None
        if net2 is None:
            from beta_chess.model import ChessNet
            net2 = ChessNet()
        ok = cp.load_anchor_checkpoint(net2, name)
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()

