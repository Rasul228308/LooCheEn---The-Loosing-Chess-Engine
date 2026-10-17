"""Explicit, non-destructive asset synchronization.

Copies an allowlisted set of source files into an asset root, verifying each
copy by SHA-256 and publishing via a same-filesystem rename. The default is a
dry run. Deletions are never propagated, and an existing destination with a
different hash is reported as a conflict rather than overwritten.

Guarantees:
- Explicit allowlist only; anything else is ``skip-not-in-allowlist``.
- Deny-list excludes VCS/venv/build caches, temporary logs, incomplete files,
  and junction targets (``skip-excluded``).
- Conflict refusal: same path, different hash is never silently overwritten.
- Idempotent: a re-run reports ``already-identical``.
- No deletion propagation; the source is never removed on failure.
- One bounded JSON synchronization record per run; a pending-assets list.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
import time

DENY_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "node_modules",
    }
)
DENY_SUFFIXES = (".tmp", ".temp", ".part", ".incomplete", ".crdownload")
PENDING_STATUSES = frozenset({"would-copy", "missing-source", "conflict-different-hash"})


def sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_junction(path: str) -> bool:
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


def _excluded_reason(path: str) -> str | None:
    """Return a deny-list reason when the path must not be synchronized."""
    norm = os.path.abspath(path)
    for part in norm.replace("\\", "/").split("/"):
        if part in DENY_DIRS:
            return f"excluded-dir:{part}"
    if norm.lower().endswith(DENY_SUFFIXES):
        return "excluded-suffix"
    if _is_junction(path):
        return "excluded-junction"
    return None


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
    excluded = _excluded_reason(str(src))
    if excluded is not None:
        return "skip-excluded"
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


def _entry_detail(src: str, dst_root: str, rel: str, status: str) -> dict:
    detail: dict = {"asset_id": rel, "status": status}
    full_src = os.path.abspath(src)
    if os.path.exists(full_src):
        detail["size"] = os.path.getsize(full_src)
        detail["sha256"] = sha256(full_src)
    return detail


def run_sync(
    items: list[tuple[str, str]],
    dst_root: str,
    dry_run: bool = True,
    force: bool = False,
) -> dict:
    """Run an explicit sync for ``(asset_id, source_path)`` items.

    Returns a bounded record dict. Never deletes anything at the destination.
    """
    allowlist = {asset_id for asset_id, _ in items}
    entries = []
    for asset_id, src in items:
        status = sync_file(src, dst_root, {asset_id}, dry_run=dry_run, force=force)
        entries.append(_entry_detail(src, dst_root, asset_id, status))
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    pending = sorted(e["asset_id"] for e in entries if e["status"] in PENDING_STATUSES)
    return {
        "tool": "sync_assets",
        "version": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dry_run": dry_run,
        "destination_root": str(dst_root),
        "allowlist": sorted(allowlist),
        "counts": counts,
        "pending": pending,
        "entries": entries,
    }


def write_record(record: dict, path: str | os.PathLike[str]) -> None:
    """Write/overwrite the single bounded synchronization record."""
    parent = os.path.dirname(os.path.abspath(str(path)))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explicit non-destructive asset sync.")
    parser.add_argument("--assets", default=os.environ.get("ASSET_ROOT", "F:/BetaChess-assets"))
    parser.add_argument("--apply", action="store_true", help="Perform the copy (default is dry run).")
    parser.add_argument("--record", default=None, help="Single sync record path (default <assets>/sync_record.json).")
    parser.add_argument("--no-record", action="store_true", help="Do not write a sync record.")
    parser.add_argument(
        "items",
        nargs="+",
        help="ASSET_ID=SOURCE_PATH, or SOURCE_PATH (the basename becomes the asset ID).",
    )
    args = parser.parse_args(argv)
    items = []
    for item in args.items:
        if "=" in item:
            asset_id, src = item.split("=", 1)
        else:
            src = item
            asset_id = os.path.basename(item)
        items.append((asset_id, src))
    record = run_sync(items, args.assets, dry_run=not args.apply, force=False)
    for entry in record["entries"]:
        print(f"{entry['asset_id']} {entry['status']}")
    if record["pending"]:
        print(f"pending: {', '.join(record['pending'])}")
    if not args.no_record:
        record_path = args.record or os.path.join(str(args.assets), "sync_record.json")
        write_record(record, record_path)
        print(f"record: {record_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
