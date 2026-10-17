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

import pytest

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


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


def test_checkpoint_path_missing_resolves_under_root_without_creating_dir(tmp_path, monkeypatch):
    checkpoint_util = pytest.importorskip("tools.checkpoint_util")
    root = _configured_root(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    resolved = checkpoint_util.checkpoint_path(9001)
    assert os.path.dirname(os.path.abspath(resolved)) == os.path.abspath(os.path.join(root, "model_data"))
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
