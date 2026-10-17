"""Explicit, non-destructive asset synchronization.

Copies an allowlisted set of source files into an asset root, verifying each
copy by SHA-256 and publishing via a same-filesystem rename. The default is a
dry run. Deletions are never propagated, and an existing destination with a
different hash is reported as a conflict rather than overwritten.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import shutil
import sys


def sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_asset_id(src: str | os.PathLike[str], allowlist: set[str]) -> str | None:
    norm = os.path.normpath(str(src))
    for entry in allowlist:
        entry_norm = os.path.normpath(entry)
        if norm == entry_norm or norm.endswith(os.sep + entry_norm):
            return entry_norm
    return None


def sync_file(
    src: str | os.PathLike[str],
    dst_root: str | os.PathLike[str],
    allowlist: set[str],
    dry_run: bool = True,
    force: bool = False,
) -> str:
    """Synchronize a single file, returning a short status string."""
    rel = _relative_asset_id(src, allowlist)
    if rel is None:
        return "skip-not-in-allowlist"
    full_src = os.path.abspath(str(src))
    full_dst = os.path.join(str(dst_root), rel)
    if not os.path.exists(full_src):
        return "missing-source"
    src_hash = sha256(full_src)
    if os.path.exists(full_dst):
        dst_hash = sha256(full_dst)
        if src_hash == dst_hash:
            return "already-identical"
        if not force:
            return "conflict-different-hash"
    if dry_run:
        return "would-copy"
    try:
        os.makedirs(os.path.dirname(full_dst), exist_ok=True)
    except OSError as exc:
        return f"destination-unavailable:{exc}"
    tmp = full_dst + ".tmp"
    try:
        shutil.copy2(full_src, tmp)
    except OSError as exc:
        return f"copy-failed:{exc}"
    if sha256(tmp) != src_hash:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        return "hash-mismatch-abort"
    try:
        os.replace(tmp, full_dst)  # same-filesystem publish
    except OSError as exc:
        return f"replace-failed:{exc}"
    return "copied"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explicit non-destructive asset sync.")
    parser.add_argument("--assets", default=os.environ.get("ASSET_ROOT", "F:/BetaChess-assets"))
    parser.add_argument("--apply", action="store_true", help="Perform the copy (default is dry run).")
    parser.add_argument(
        "items",
        nargs="+",
        help="ASSET_ID=SOURCE_PATH, or SOURCE_PATH (the basename becomes the asset ID).",
    )
    args = parser.parse_args(argv)
    results = []
    for item in args.items:
        if "=" in item:
            asset_id, src = item.split("=", 1)
        else:
            src = item
            asset_id = os.path.basename(item)
        status = sync_file(src, args.assets, {asset_id}, dry_run=not args.apply, force=False)
        results.append((asset_id, status))
    for asset_id, status in results:
        print(f"{asset_id} {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
