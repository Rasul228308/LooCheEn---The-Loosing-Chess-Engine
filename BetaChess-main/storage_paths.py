"""Centralized storage path configuration.

Resolves the conceptual storage roles (PROJECT_ROOT, ASSET_ROOT, RUN_ROOT,
SCRATCH_ROOT, RESEARCH_ROOT) from environment variables, with conservative
defaults that preserve prior behavior. Asset lookups are relative to
ASSET_ROOT and resolve independently of the current working directory.

Precedence per role: explicit environment variable, then documented default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StorageRoots:
    """Resolved storage roots for a run."""

    project_root: Path
    asset_root: Path
    run_root: Path
    scratch_root: Path
    research_root: Path


def _env_path(name: str, default: str | os.PathLike[str]) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else Path(default)


def get_storage_roots() -> StorageRoots:
    """Resolve storage roots from the environment (see module docstring)."""
    project_root = _env_path("PROJECT_ROOT", os.getcwd())
    asset_root = _env_path("ASSET_ROOT", "F:/BetaChess-assets")
    run_root = _env_path("RUN_ROOT", project_root / "runs")
    scratch_root = _env_path("SCRATCH_ROOT", project_root / "scratch")
    research_root = _env_path("RESEARCH_ROOT", asset_root / "research")
    return StorageRoots(project_root, asset_root, run_root, scratch_root, research_root)


def require_asset(path_rel: str | os.PathLike[str]) -> str:
    """Return the absolute path for an asset relative to ASSET_ROOT.

    Raises FileNotFoundError when the asset (or the asset root) is absent.
    Never falls back to another root or checkpoint.
    """
    roots = get_storage_roots()
    full = Path(roots.asset_root) / Path(path_rel)
    if not full.exists():
        raise FileNotFoundError(f"Required asset missing: {full}")
    return str(full)
