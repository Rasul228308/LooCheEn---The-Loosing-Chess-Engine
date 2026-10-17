"""Centralized storage path configuration.

Resolves the conceptual storage roles (PROJECT_ROOT, ASSET_ROOT, RUN_ROOT,
SCRATCH_ROOT, RESEARCH_ROOT) from environment variables, with conservative
defaults that preserve prior behavior. Asset lookups are relative to
ASSET_ROOT and resolve independently of the current working directory.

Precedence per role: explicit environment variable, then documented default.

Long-term storage convention
----------------------------
F: is the default long-term location for bulky, session-spanning material:
selected model checkpoints, datasets/corpora, proof corpora, finalized research
records, and historical reports/plots. C: holds the lean working checkout plus
bounded scratch. New agents should write long-lived assets under ASSET_ROOT /
RESEARCH_ROOT (F:) rather than accumulating them in the C: checkout.

Two modes:

* **Default (no explicit config).** ``resolve_asset_path`` returns the given
  relative path unchanged, so existing callers keep their prior cwd-relative
  behavior exactly.
* **Explicit storage config** (``ASSET_ROOT`` / ``RUN_ROOT`` / ``RESEARCH_ROOT``
  set in the environment). ``resolve_asset_path`` resolves the path under the
  configured root, independent of the working directory, and fails loudly when
  the asset is absent. It never substitutes another asset and never creates a
  replacement directory.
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


def _explicit(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())


def storage_config_active() -> bool:
    """True when an explicit asset root has been selected by the environment.

    Only ``ASSET_ROOT`` selects asset resolution; without it callers keep their
    historical cwd-relative behavior.
    """
    return _explicit("ASSET_ROOT")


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
    Never falls back to another root or checkpoint, and never creates anything.
    """
    roots = get_storage_roots()
    full = Path(roots.asset_root) / Path(path_rel)
    if not full.exists():
        raise FileNotFoundError(f"Required asset missing: {full}")
    return str(full)


def resolve_asset_path(path_rel: str | os.PathLike[str]) -> str:
    """Resolve an asset path, honoring an explicit ASSET_ROOT when configured.

    Without an explicit ASSET_ROOT this returns ``str(path_rel)`` unchanged, so
    existing callers keep their prior behavior. With an explicit ASSET_ROOT it
    resolves under that root (cwd-independent) and raises FileNotFoundError when
    the asset is missing.
    """
    if not storage_config_active():
        return str(path_rel)
    return require_asset(path_rel)


def asset_path(path_rel: str | os.PathLike[str]) -> str:
    """Resolve an asset path under ASSET_ROOT without requiring it to exist.

    Intended for paths that may be written (e.g. checkpoint targets). Readers
    should use :func:`resolve_asset_path`. Returns ``str(path_rel)`` unchanged
    when no explicit ASSET_ROOT is configured, and never creates directories.
    """
    if not storage_config_active():
        return str(path_rel)
    return str(Path(get_storage_roots().asset_root) / Path(path_rel))


def is_within(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> bool:
    """True when ``path`` is inside ``root`` (or equals it). Purely lexical."""
    try:
        child = Path(path).resolve()
        parent = Path(root).resolve()
    except OSError:
        child = Path(os.path.abspath(str(path)))
        parent = Path(os.path.abspath(str(root)))
    return child == parent or parent in child.parents


def asset_root_contains(path: str | os.PathLike[str]) -> bool:
    """True when ``path`` is inside the configured ASSET_ROOT.

    The asset root is a read-only supply of existing weights and immutable
    backup/anchor assets; new run checkpoints must never be written there.
    Always False when no explicit ASSET_ROOT is configured.
    """
    return storage_config_active() and is_within(path, get_storage_roots().asset_root)


def resolve_run_path(path_rel: str | os.PathLike[str]) -> str:
    """Resolve a run-output path, honoring an explicit RUN_ROOT when configured."""
    if not _explicit("RUN_ROOT"):
        return str(path_rel)
    return str(Path(get_storage_roots().run_root) / Path(path_rel))


def resolve_research_path(path_rel: str | os.PathLike[str]) -> str:
    """Resolve a research-record path, honoring an explicit RESEARCH_ROOT."""
    if not _explicit("RESEARCH_ROOT"):
        return str(path_rel)
    return str(Path(get_storage_roots().research_root) / Path(path_rel))
