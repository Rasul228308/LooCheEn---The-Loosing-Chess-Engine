"""Integration tests: real entry points resolve tiny fixtures from a configured root.

These exercise actual engine entry points (checkpoint path helper, dataset
holdout loader, evaluation-suite accessor) from a different working directory,
with assets placed in a separate configured root. Missing assets must fail
clearly without creating replacement directories or falling back elsewhere.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import storage_paths  # noqa: E402


def _configured_root(tmp_path, monkeypatch) -> str:
    root = tmp_path / "configured_assets"
    root.mkdir()
    monkeypatch.setenv("ASSET_ROOT", str(root))
    return str(root)


def test_checkpoint_path_resolves_from_configured_root(tmp_path, monkeypatch):
    """Real entry point: tools.checkpoint_util.checkpoint_path()."""
    importlib.import_module("storage_paths")
    checkpoint_util = pytest.importorskip("tools.checkpoint_util")
    root = _configured_root(tmp_path, monkeypatch)

    name = f"{checkpoint_util.checkpoint_prefix()}_iter235.pth.tar"
    fixture = os.path.join(root, "model_data", name)
    os.makedirs(os.path.dirname(fixture))
    with open(fixture, "wb") as handle:
        handle.write(b"tiny-fixture")

    monkeypatch.chdir(tmp_path)  # different working directory
    resolved = checkpoint_util.checkpoint_path(235)
    assert os.path.abspath(resolved) == os.path.abspath(fixture)
    assert os.path.exists(resolved)


def test_checkpoint_path_missing_falls_back_to_local_write_location(tmp_path, monkeypatch):
    checkpoint_util = pytest.importorskip("tools.checkpoint_util")
    root = _configured_root(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    resolved = checkpoint_util.checkpoint_path(9001)
    # No local or supplied asset exists: read path is the local write location.
    assert os.path.dirname(os.path.abspath(resolved)) == os.path.abspath(tmp_path / "model_data")
    assert not os.path.exists(resolved)
    # No replacement directory is created under the configured root.
    assert not os.path.exists(os.path.join(root, "model_data"))


def test_checkpoint_path_default_behavior_unchanged(tmp_path, monkeypatch):
    """Without an explicit ASSET_ROOT the legacy relative path is preserved."""
    checkpoint_util = pytest.importorskip("tools.checkpoint_util")
    monkeypatch.delenv("ASSET_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    name = f"{checkpoint_util.checkpoint_prefix()}_iter235.pth.tar"
    assert checkpoint_util.checkpoint_path(235) == os.path.join("./model_data/", name)


def test_holdout_loader_resolves_from_configured_root(tmp_path, monkeypatch):
    """Real entry point: evaluation.metrics.load_holdout_rows()."""
    metrics = pytest.importorskip("evaluation.metrics")
    root = _configured_root(tmp_path, monkeypatch)
    holdout = os.path.join(root, "datasets", "holdout")
    os.makedirs(holdout)  # empty dir: loader returns None, no rows
    monkeypatch.chdir(tmp_path)
    # Resolves the configured directory (does not fall back to cwd) and returns
    # None for an empty holdout rather than raising.
    assert metrics.load_holdout_rows("datasets/holdout") is None


def test_holdout_loader_missing_fails_without_creating_dir(tmp_path, monkeypatch):
    metrics = pytest.importorskip("evaluation.metrics")
    root = _configured_root(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        metrics.load_holdout_rows("datasets/holdout")
    assert not os.path.exists(os.path.join(root, "datasets"))


def test_checkpoint_read_and_write_have_separate_destinations(tmp_path, monkeypatch):
    """A configured ASSET_ROOT supplies existing weights for reads, but writes
    must never target it (so immutable backup/anchor assets cannot be overwritten)."""
    checkpoint_util = pytest.importorskip("tools.checkpoint_util")
    root = _configured_root(tmp_path, monkeypatch)
    name = f"{checkpoint_util.checkpoint_prefix()}_iter235.pth.tar"
    supplied = os.path.join(root, "model_data", name)
    os.makedirs(os.path.dirname(supplied))
    with open(supplied, "wb") as handle:
        handle.write(b"immutable-supplied-weight")
    before = Path(supplied).read_bytes()

    monkeypatch.chdir(tmp_path)
    # Read resolves to the supplied F:-style weight.
    read_path = checkpoint_util.checkpoint_path(235)
    assert os.path.abspath(read_path) == os.path.abspath(supplied)
    # Write path is the local working dir, never under the asset root.
    write_path = checkpoint_util.checkpoint_output_path(235)
    assert os.path.abspath(write_path) == os.path.abspath(tmp_path / "model_data" / name)
    assert not storage_paths.asset_root_contains(os.path.abspath(write_path))
    # Simulate a run writing its iteration: the supplied asset is untouched.
    os.makedirs(os.path.dirname(write_path), exist_ok=True)
    with open(write_path, "wb") as handle:
        handle.write(b"new-run-checkpoint")
    assert Path(supplied).read_bytes() == before


def test_save_model_checkpoint_refuses_asset_root(tmp_path, monkeypatch):
    """Direct writes into a configured ASSET_ROOT are refused, not overwritten."""
    beta_chess = pytest.importorskip("beta_chess")
    root = _configured_root(tmp_path, monkeypatch)
    target = os.path.join(root, "model_data", "current_net_b8c128_iter1.pth.tar")
    os.makedirs(os.path.dirname(target))
    with open(target, "wb") as handle:
        handle.write(b"immutable")
    before = Path(target).read_bytes()
    net = beta_chess.ChessNet()
    with pytest.raises(PermissionError):
        beta_chess.save_model_checkpoint(net, target)
    assert Path(target).read_bytes() == before


def test_real_f_asset_root_reads_but_never_writes(tmp_path, monkeypatch):
    """Explicit check against the real F: backup root when it is present."""
    f_root = r"F:\backup\workdir-required\BetaChess-main"
    if not os.path.isdir(f_root):
        pytest.skip("F: backup asset root not present")
    checkpoint_util = pytest.importorskip("tools.checkpoint_util")
    monkeypatch.setenv("ASSET_ROOT", f_root)
    monkeypatch.chdir(tmp_path)
    name = f"{checkpoint_util.checkpoint_prefix()}_iter235.pth.tar"
    read_path = checkpoint_util.checkpoint_path(235)
    if not os.path.exists(os.path.join(f_root, "model_data", name)):
        pytest.skip("iter235 not present under F: asset root")
    assert read_path.startswith(f_root)
    write_path = checkpoint_util.checkpoint_output_path(235)
    assert not storage_paths.asset_root_contains(os.path.abspath(write_path))
    assert not os.path.abspath(write_path).startswith(os.path.abspath(f_root))
