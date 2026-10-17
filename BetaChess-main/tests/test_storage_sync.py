"""Focused tests for storage path resolution and non-destructive sync."""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from storage_paths import require_asset, resolve_asset_path, storage_config_active  # noqa: E402
from tools import sync_assets  # noqa: E402

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
C_PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
ITER235 = "model_data/current_net_b8c128_iter235.pth.tar"
ITER236 = "model_data/current_net_b8c128_iter236.pth.tar"
SUITE = "search_quality_suite.json"


def _asset_root() -> str:
    """Honor ASSET_ROOT when set (e.g. F: during recovery), else the checkout root."""
    return os.environ.get("ASSET_ROOT") or C_PROJECT_ROOT


def test_wd_independence(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_ROOT", _asset_root())
    first = require_asset(SUITE)
    monkeypatch.chdir(tmp_path)
    second = require_asset(SUITE)
    assert first == second
    assert os.path.exists(first)


def test_missing_root_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_ROOT", str(tmp_path / "NONEXIST"))
    with pytest.raises(FileNotFoundError):
        require_asset("x.dat")


def test_missing_asset_fails_without_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        require_asset(ITER235)


def test_hash_verified_asset(monkeypatch):
    monkeypatch.setenv("ASSET_ROOT", _asset_root())
    path = require_asset(SUITE)
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    assert digest.upper() == "C2AFF2943620BE4E4F9F1E66B881DA61F1E8453944B34C4B47B7C85D751A6A2D"


def test_sync_dry_run_default(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "x.dat").write_text("x")
    status = sync_assets.sync_file(str(src / "x.dat"), str(tmp_path / "dst"), {"x.dat"}, dry_run=True)
    assert status == "would-copy"
    assert not (tmp_path / "dst").exists()


def test_sync_conflict_is_refused(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "y.dat").write_text("A")
    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "y.dat").write_text("B")
    status = sync_assets.sync_file(str(src / "y.dat"), str(dst), {"y.dat"}, dry_run=False)
    assert status == "conflict-different-hash"
    assert (dst / "y.dat").read_text() == "B"


def test_sync_idempotent(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "z.dat").write_text("C")
    dst = tmp_path / "dst"
    first = sync_assets.sync_file(str(src / "z.dat"), str(dst), {"z.dat"}, dry_run=False)
    assert first == "copied"
    second = sync_assets.sync_file(str(src / "z.dat"), str(dst), {"z.dat"}, dry_run=False)
    assert second == "already-identical"


def test_sync_not_in_allowlist_skips(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "w.dat").write_text("W")
    status = sync_assets.sync_file(str(src / "w.dat"), str(tmp_path / "dst"), {"other.dat"}, dry_run=False)
    assert status == "skip-not-in-allowlist"


def test_sync_missing_destination_is_bounded(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "d.dat").write_text("D")
    status = sync_assets.sync_file(str(src / "d.dat"), str(tmp_path / "Z:/NONEXIST"), {"d.dat"}, dry_run=False)
    assert status.startswith("destination-unavailable")


def test_sync_never_deletes(tmp_path):
    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "keep.txt").write_text("k")
    sync_assets.sync_file(str(dst / "missing.dat"), str(dst), {"missing.dat"}, dry_run=False)
    assert (dst / "keep.txt").exists()


def test_checkpoint_and_suite_compatibility(monkeypatch):
    monkeypatch.setenv("ASSET_ROOT", _asset_root())
    from beta_chess import ChessNet, load_model_checkpoint

    for iteration in (235, 236):
        net = ChessNet()
        path = require_asset(f"model_data/current_net_b8c128_iter{iteration}.pth.tar")
        assert load_model_checkpoint(net, path, strict=True)
    with open(require_asset(SUITE)) as handle:
        suite = json.load(handle)
    assert len(suite["positions"]) == 120


def test_resolve_asset_path_default_unchanged(monkeypatch):
    monkeypatch.delenv("ASSET_ROOT", raising=False)
    assert storage_config_active() is False
    assert resolve_asset_path("model_data/x.pth.tar") == "model_data/x.pth.tar"


def test_resolve_asset_path_with_config(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "model_data").mkdir(parents=True)
    target = root / "model_data" / "x.pth.tar"
    target.write_bytes(b"x")
    monkeypatch.setenv("ASSET_ROOT", str(root))
    assert storage_config_active() is True
    assert os.path.abspath(resolve_asset_path("model_data/x.pth.tar")) == os.path.abspath(str(target))


def test_sync_excludes_deny_dirs_and_suffixes(tmp_path):
    src = tmp_path / "src" / ".git"
    src.mkdir(parents=True)
    (src / "config").write_text("vcs")
    assert (
        sync_assets.sync_file(str(src / "config"), str(tmp_path / "dst"), {"config"}, dry_run=False) == "skip-excluded"
    )

    cache = tmp_path / "src2" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "m.pyc").write_text("c")
    assert (
        sync_assets.sync_file(str(cache / "m.pyc"), str(tmp_path / "dst2"), {"m.pyc"}, dry_run=False) == "skip-excluded"
    )

    tmp = tmp_path / "src3"
    tmp.mkdir()
    (tmp / "x.part").write_text("p")
    assert (
        sync_assets.sync_file(str(tmp / "x.part"), str(tmp_path / "dst3"), {"x.part"}, dry_run=False) == "skip-excluded"
    )


def test_run_sync_record_and_pending(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.dat").write_text("A")
    dst = tmp_path / "dst"
    record = sync_assets.run_sync([("a.dat", str(src / "a.dat"))], str(dst), dry_run=True)
    assert record["dry_run"] is True
    assert record["counts"].get("would-copy") == 1
    assert record["pending"] == ["a.dat"]
    assert record["entries"][0]["sha256"]
    # Apply: now present and no longer pending.
    applied = sync_assets.run_sync([("a.dat", str(src / "a.dat"))], str(dst), dry_run=False)
    assert applied["counts"].get("copied") == 1
    assert applied["pending"] == []
    assert (dst / "a.dat").read_text() == "A"


def test_write_record_single_bounded_file(tmp_path):
    record = sync_assets.run_sync([], str(tmp_path / "dst"), dry_run=True)
    path = tmp_path / "rec" / "sync_record.json"
    sync_assets.write_record(record, path)
    assert path.exists()
    first = path.read_text()
    sync_assets.write_record(record, path)
    assert path.read_text() == first  # overwritten in place, not appended
