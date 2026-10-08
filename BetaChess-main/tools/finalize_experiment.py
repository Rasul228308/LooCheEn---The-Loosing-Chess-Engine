"""Experiment-output lifecycle: junction- and hardlink-aware scan, verify, finalize, cleanup.

Policy (see ``protocols/experiment_output_lifecycle.md``):

* Detailed per-iteration/per-batch logs live only under the experiment's isolated
  temporary run directory during execution.
* At each declared checkpoint, durable summaries (charts + compact aggregate
  table) must be generated *before* cleanup.
* ``FINALIZED.json`` is written ONLY after every declared durable artifact
  exists and every regeneration check reproduces its source of truth.
* Cleanup deletes temporary logs, raw traces, duplicate charts, caches, and
  disposable shards per an exact manifest - and only when a ``FINALIZED.json``
  marker is present. It fails closed otherwise.

Safety invariants (non-negotiable):

* **Junctions are never traversed.** NTFS junctions point back into production
  (``datasets/iter*``, ``beta_chess``, ...); following one double-counts bytes
  and a recursive delete would destroy production.
* **Hardlink-aware reclamation.** Deleting one name of an N-link file frees
  nothing; only the last link releases clusters.
* **Dry-run by default.** Nothing is deleted or marked final without ``--apply``.
* **Idempotent.** Re-running re-derives the same plan and skips missing files.

Usage::

    python -m tools.finalize_experiment scan     --run <path> --out <dir>
    python -m tools.finalize_experiment finalize --run <path> --verify [--apply]
    python -m tools.finalize_experiment finalize --run <path> --verify --cleanup --apply

``finalize`` is the default action when no subcommand is given.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

FINALIZED_NAME = "FINALIZED.json"
DISCARD_MANIFEST_NAME = "DISCARDED_FILES.csv"
SPEC_NAME = "lifecycle.json"

EXIT_OK = 0
EXIT_VERIFY_FAILED = 2
EXIT_REFUSED = 3


# --------------------------------------------------------------------------- #
# Windows NTFS primitives: reparse points, allocated size, hardlink count.
# --------------------------------------------------------------------------- #
_WIN = sys.platform == "win32"

if _WIN:
    import ctypes
    import ctypes.wintypes as wt

    _INVALID_HANDLE = wt.HANDLE(-1).value
    _FILE_READ_ATTRIBUTES = 0x0080
    _FILE_SHARE = 0x1 | 0x2 | 0x4
    _OPEN_EXISTING = 3
    _FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    _FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
    _FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400

    class _ByHandleFileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wt.DWORD),
            ("ftCreationTime", wt.FILETIME),
            ("ftLastAccessTime", wt.FILETIME),
            ("ftLastWriteTime", wt.FILETIME),
            ("dwVolumeSerialNumber", wt.DWORD),
            ("nFileSizeHigh", wt.DWORD),
            ("nFileSizeLow", wt.DWORD),
            ("nNumberOfLinks", wt.DWORD),
            ("nFileIndexHigh", wt.DWORD),
            ("nFileIndexLow", wt.DWORD),
        ]

    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE]
    _KERNEL32.CreateFileW.restype = wt.HANDLE
    _KERNEL32.GetFileInformationByHandle.argtypes = [wt.HANDLE, ctypes.POINTER(_ByHandleFileInformation)]
    _KERNEL32.GetFileInformationByHandle.restype = wt.BOOL
    _KERNEL32.GetCompressedFileSizeW.argtypes = [wt.LPCWSTR, ctypes.POINTER(wt.DWORD)]
    _KERNEL32.GetCompressedFileSizeW.restype = wt.DWORD
    _KERNEL32.CloseHandle.argtypes = [wt.HANDLE]
    _KERNEL32.CloseHandle.restype = wt.BOOL


def is_reparse_point(path: str) -> bool:
    """True if ``path`` is a directory/file reparse point (junction/symlink)."""
    if not _WIN:
        return os.path.islink(path)
    handle = _KERNEL32.CreateFileW(
        path,
        _FILE_READ_ATTRIBUTES,
        _FILE_SHARE,
        None,
        _OPEN_EXISTING,
        _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    if handle == _INVALID_HANDLE or handle is None:
        return False
    try:
        info = _ByHandleFileInformation()
        if not _KERNEL32.GetFileInformationByHandle(handle, ctypes.byref(info)):
            return False
        return bool(info.dwFileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT)
    finally:
        _KERNEL32.CloseHandle(handle)


def allocated_size(path: str) -> int | None:
    """Real on-disk (cluster-rounded) bytes, or None if unavailable."""
    if not _WIN:
        try:
            st = os.stat(path)
        except OSError:
            return None
        return st.st_blocks * 512 if getattr(st, "st_blocks", None) is not None else st.st_size
    high = wt.DWORD(0)
    ctypes.set_last_error(0)
    low = _KERNEL32.GetCompressedFileSizeW(path, ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error() != 0:
        return None
    return (high.value << 32) | low


def link_info(path: str) -> tuple[int | None, str | None]:
    """Return ``(nNumberOfLinks, file_id)``; ``(None, None)`` when unavailable."""
    if not _WIN:
        try:
            st = os.stat(path)
        except OSError:
            return None, None
        return int(st.st_nlink), f"{st.st_dev}:{st.st_ino}"
    handle = _KERNEL32.CreateFileW(
        path, _FILE_READ_ATTRIBUTES, _FILE_SHARE, None, _OPEN_EXISTING, _FILE_FLAG_BACKUP_SEMANTICS, None
    )
    if handle == _INVALID_HANDLE or handle is None:
        return None, None
    try:
        info = _ByHandleFileInformation()
        if not _KERNEL32.GetFileInformationByHandle(handle, ctypes.byref(info)):
            return None, None
        fid = f"{info.dwVolumeSerialNumber}:{info.nFileIndexHigh}:{info.nFileIndexLow}"
        return int(info.nNumberOfLinks), fid
    finally:
        _KERNEL32.CloseHandle(handle)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Scan (pure data model)
# --------------------------------------------------------------------------- #
@dataclass
class FileEntry:
    path: str
    rel: str
    apparent: int
    allocated: int
    n_links: int | None
    file_id: str | None


@dataclass
class ScanResult:
    root: str
    entries: list[FileEntry] = field(default_factory=list)
    junctions: list[str] = field(default_factory=list)

    @property
    def n_files(self) -> int:
        return len(self.entries)

    @property
    def total_apparent(self) -> int:
        return sum(e.apparent for e in self.entries)

    @property
    def total_allocated(self) -> int:
        return sum(e.allocated for e in self.entries)

    @property
    def reclaimable_bytes(self) -> int:
        return hardlink_reclaim(self.entries)


def hardlink_reclaim(entries: list[FileEntry]) -> int:
    """Bytes actually released if the WHOLE scanned set is deleted.

    A file's clusters are reclaimable only if every hardlink to it lives inside
    the scanned set (``n_links <= number of names found here``). Otherwise the
    clusters stay behind for the outside link.
    """
    groups = collections.defaultdict(list)
    for entry in entries:
        groups[entry.file_id or entry.path].append(entry)
    total = 0
    for members in groups.values():
        alloc = members[0].allocated
        links = members[0].n_links
        if links is None or links <= len(members):
            total += alloc
    return total


def scan_run(root: str) -> ScanResult:
    """Walk ``root``, pruning (never traversing) reparse points."""
    root = os.path.abspath(root)
    result = ScanResult(root=root)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        keep = []
        for name in dirnames:
            full = os.path.join(dirpath, name)
            if is_reparse_point(full):
                result.junctions.append(os.path.abspath(full))
            else:
                keep.append(name)
        dirnames[:] = keep
        for name in filenames:
            full = os.path.join(dirpath, name)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if st.st_mode & 0o170000 != 0o100000:  # never follow a file link
                result.junctions.append(os.path.abspath(full))
                continue
            alloc = allocated_size(full)
            links, fid = link_info(full)
            result.entries.append(
                FileEntry(
                    path=os.path.abspath(full),
                    rel=os.path.relpath(full, root).replace("\\", "/"),
                    apparent=int(st.st_size),
                    allocated=int(alloc if alloc is not None else st.st_size),
                    n_links=links,
                    file_id=fid,
                )
            )
    result.entries.sort(key=lambda e: e.allocated, reverse=True)
    result.junctions.sort()
    return result


# --------------------------------------------------------------------------- #
# Retention plan
# --------------------------------------------------------------------------- #
def select_deletions(scan: ScanResult, keep_paths: set[str]) -> tuple[list[FileEntry], list[FileEntry]]:
    """Split entries into (to_delete, to_retain) given absolute keep paths."""
    keep = {os.path.normcase(os.path.abspath(p)) for p in keep_paths}
    delete: list[FileEntry] = []
    retain: list[FileEntry] = []
    for entry in scan.entries:
        (retain if os.path.normcase(entry.path) in keep else delete).append(entry)
    return delete, retain


# --------------------------------------------------------------------------- #
# Spec + verification
# --------------------------------------------------------------------------- #
DEFAULT_DURABLE = [
    "REPORT.md",
    "manifest.json",
]
DEFAULT_REQUIRED_GLOBS = ["reports/**/*.md"]

# Mandatory cleanup prerequisites: the compact aggregate table, the summary JSON,
# and the human report must exist before anything may be discarded.
MANDATORY_FILES = {
    "metrics_table": "metrics.csv",
    "summary_json": "summary.json",
    "report": "REPORT.md",
}

# One multi-line comparison chart per metric family (never one PNG per epoch).
CHART_FAMILIES = {
    "policy_ce": ["plots/**/*policy*ce*.png", "plots/**/*policy_cross_entropy*.png"],
    "value": ["plots/**/*value*.png"],
    "topk_overlap": ["plots/**/*top*k*.png", "plots/**/*top1*.png", "plots/**/*top5*.png"],
    "entropy_support": ["plots/**/*entropy*.png", "plots/**/*support*.png"],
    "replay_composition": ["plots/**/*replay*.png", "plots/**/*source*composition*.png"],
    "search_mcts": ["plots/**/*mcts*.png", "plots/**/*reads*.png", "plots/**/*nn_evals*.png"],
    "train_val": ["plots/**/*train*val*.png", "plots/**/*loss*.png", "plots/**/*val*.png"],
}

SELECTED_WEIGHT_GLOBS = ["checkpoints/**/*.pth*", "**/current_net_*iter*.pth.tar"]


def load_spec(run: str) -> dict:
    spec_path = os.path.join(run, SPEC_NAME)
    if os.path.isfile(spec_path):
        with open(spec_path, encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def _glob_to_regex(pattern: str) -> re.Pattern:
    """Translate a forward-slash glob (``*``, ``?``, ``**``) to a regex.

    ``**/`` matches zero or more path segments; ``**`` matches anything.
    """
    out: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "*":
            if i + 1 < len(pattern) and pattern[i + 1] == "*":
                i += 2
                if i < len(pattern) and pattern[i] == "/":
                    i += 1
                    out.append("(?:.*/)?")
                else:
                    out.append(".*")
            else:
                out.append("[^/]*")
                i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(char))
            i += 1
    return re.compile("^" + "".join(out) + "$")


def glob_match(rel: str, pattern: str) -> bool:
    return bool(_glob_to_regex(pattern).match(rel))


def _glob_any(root: str, pattern: str) -> bool:
    for dirpath, dirnames, files in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if not is_reparse_point(os.path.join(dirpath, d))]
        for name in files:
            rel = os.path.relpath(os.path.join(dirpath, name), root).replace("\\", "/")
            if glob_match(rel, pattern):
                return True
    return False


def list_rel_files(root: str) -> list[str]:
    """All regular-file relative paths under ``root``, pruning reparse points."""
    out: list[str] = []
    for dirpath, dirnames, files in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if not is_reparse_point(os.path.join(dirpath, d))]
        for name in files:
            out.append(os.path.relpath(os.path.join(dirpath, name), root).replace("\\", "/"))
    return out


def _any_pattern(rel_files: list[str], patterns: list[str]) -> bool:
    return any(glob_match(rel, pattern) for rel in rel_files for pattern in patterns)


@dataclass
class VerifyResult:
    ok: bool
    checked: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def verify(run: str, spec: dict, *, run_checks: bool = True) -> VerifyResult:
    """Fail-closed verification of every cleanup prerequisite.

    Mandatory: durable report/manifest, compact ``metrics.csv``, ``summary.json``,
    one chart per metric family, selected weights with matching hashes, an exact
    discarded-file manifest, and regeneration checks that reproduce the source.
    """
    run = os.path.abspath(run)
    res = VerifyResult(ok=True)
    rel_files = list_rel_files(run)

    for rel in spec.get("durable_artifacts", DEFAULT_DURABLE):
        res.checked.append(rel)
        if rel not in rel_files:
            res.failures.append(f"missing durable artifact: {rel}")

    for name, rel in spec.get("mandatory_files", MANDATORY_FILES).items():
        res.checked.append(f"mandatory:{name}={rel}")
        if rel not in rel_files:
            res.failures.append(f"missing mandatory {name}: {rel}")

    for family, patterns in spec.get("chart_families", CHART_FAMILIES).items():
        res.checked.append(f"chart_family:{family}")
        if not _any_pattern(rel_files, patterns):
            res.failures.append(f"missing chart family: {family} (expected one of {patterns})")

    for pattern in spec.get("required_globs", DEFAULT_REQUIRED_GLOBS):
        if not _any_pattern(rel_files, [pattern]):
            res.failures.append(f"no file matches required glob: {pattern}")

    # Selected weights: declared in spec and/or the final verification record.
    selected = list(spec.get("selected_checkpoints", []))
    record_path = os.path.join(run, "final_verification_record.json")
    record = {}
    if os.path.isfile(record_path):
        with open(record_path, encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("final_checkpoint_file"):
            selected.append(record["final_checkpoint_file"])
    if not selected:
        res.failures.append(
            "no selected weights declared (spec.selected_checkpoints or final_verification_record.json)"
        )
    for ckpt in selected:
        path = ckpt if os.path.isabs(ckpt) else os.path.join(run, ckpt)
        res.checked.append(f"selected_weight:{path}")
        if not os.path.isfile(path):
            res.failures.append(f"selected weight missing: {ckpt}")
            continue
        declared = record.get("final_checkpoint_sha256")
        same_path = os.path.normcase(path) == os.path.normcase(record.get("final_checkpoint_file", ""))
        if declared and same_path and sha256_file(path) != declared:
            res.failures.append(f"checkpoint hash mismatch: {os.path.basename(path)}")
    if not record and not spec.get("selected_checkpoints"):
        res.failures.append("no weight hashes declared (final_verification_record.json absent)")

    discard = os.path.join(run, DISCARD_MANIFEST_NAME)
    res.checked.append(DISCARD_MANIFEST_NAME)
    if not os.path.isfile(discard):
        res.failures.append(f"missing discarded-file manifest ({DISCARD_MANIFEST_NAME})")

    checks = spec.get("regeneration_checks", [])
    if run_checks:
        if not checks:
            res.failures.append("no regeneration checks declared in lifecycle.json (fail closed)")
        for check in checks:
            res.checked.append(f"regenerate {check.get('artifact')}")
            if not _run_regeneration_check(run, check):
                res.failures.append(f"regeneration check failed: {check.get('artifact')}")

    res.ok = not res.failures
    return res


def _run_regeneration_check(run: str, check: dict) -> bool:
    """Run a declared generator into a temp dir and compare its artifact hash."""
    artifact = check.get("artifact")
    generator = check.get("generator")
    if not artifact or not generator:
        return False
    src = os.path.join(run, artifact)
    if not os.path.isfile(src):
        return False
    expected = check.get("sha256") or sha256_file(src)
    with tempfile.TemporaryDirectory(prefix="finalize_regen_") as tmp:
        env = dict(os.environ, REGEN_RUN_ROOT=run, REGEN_OUT_ROOT=tmp)
        try:
            proc = subprocess.run(
                generator, cwd=tmp, env=env, capture_output=True, text=True, timeout=check.get("timeout", 600)
            )
        except (OSError, subprocess.SubprocessError):
            return False
        if proc.returncode != 0:
            return False
        produced = os.path.join(tmp, os.path.basename(artifact))
        if not os.path.isfile(produced):
            produced = src if check.get("in_place") else ""
        return bool(produced) and os.path.isfile(produced) and sha256_file(produced) == expected


# --------------------------------------------------------------------------- #
# Junction-safe deletion (never follows reparse points)
# --------------------------------------------------------------------------- #
def junction_safe_delete(root: str, targets: list[FileEntry], *, apply: bool) -> int:
    """Delete only regular files inside ``root``; returns count deleted.

    Directories are removed bottom-up only when empty. Reparse points are never
    touched here (they are not in ``targets`` because scan prunes them).
    """
    deleted = 0
    norm_root = os.path.normcase(os.path.abspath(root))
    for entry in targets:
        if not os.path.normcase(os.path.abspath(entry.path)).startswith(norm_root + os.sep):
            raise RuntimeError(f"refusing to delete outside run root: {entry.path}")
        if apply:
            try:
                os.remove(entry.path)
                deleted += 1
            except FileNotFoundError:
                continue
        else:
            deleted += 1
    if apply:
        for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
            if not dirnames and not filenames:
                with contextlib.suppress(OSError):
                    os.rmdir(dirpath)
    return deleted


# --------------------------------------------------------------------------- #
# Manifest writing
# --------------------------------------------------------------------------- #
def _human(n: int) -> str:
    return f"{n} B ({n / 1048576:.1f} MiB)"


def write_scan_artifacts(scan: ScanResult, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "files.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rel_path", "apparent_bytes", "allocated_bytes", "n_links", "file_id"])
        for entry in scan.entries:
            writer.writerow([entry.rel, entry.apparent, entry.allocated, entry.n_links, entry.file_id])
    junctions_path = os.path.join(out_dir, "junctions.txt")
    with open(junctions_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(scan.junctions) + "\n")
    return {"files_csv": csv_path, "junctions": junctions_path}


def categorize_discard(rel: str) -> str:
    lower = rel.lower()
    if lower.endswith((".pth.tar", ".pth", ".pt", ".ckpt", ".safetensors", ".bin")):
        return "model_weights"
    if lower.endswith(".png"):
        return "redundant_charts"
    if "__pycache__" in lower or ".cache" in lower:
        return "caches"
    if lower.endswith((".log", ".err")) or "/logs/" in lower:
        return "temporary_logs"
    if "trace" in lower or "debug" in lower:
        return "raw_traces"
    if lower.endswith(".jsonl"):
        return "raw_records"
    if lower.endswith((".npz", ".tar", ".pgn")):
        return "disposable_shards"
    return "other"


def summarize_discarded(entries: list[FileEntry]) -> dict:
    summary: dict[str, dict] = {}
    for entry in entries:
        category = categorize_discard(entry.rel)
        bucket = summary.setdefault(category, {"count": 0, "bytes": 0, "examples": []})
        bucket["count"] += 1
        bucket["bytes"] += entry.allocated
        if len(bucket["examples"]) < 3:
            bucket["examples"].append(entry.rel)
    return summary


def no_longer_recomputable(entries: list[FileEntry]) -> list[str]:
    summary = summarize_discarded(entries)
    statements: list[str] = []
    if "model_weights" in summary:
        s = summary["model_weights"]
        statements.append(
            f"{s['count']} model weight file(s) ({_human(s['bytes'])}) would be removed: undeclared checkpoints are "
            "not recomputable; declare selected weights before cleanup."
        )
    if "raw_records" in summary:
        s = summary["raw_records"]
        statements.append(
            f"{s['count']} raw per-iteration/per-batch record file(s) ({_human(s['bytes'])}) removed: "
            "step-level signals are no longer exactly recoverable; only aggregate metrics.csv and the report remain."
        )
    if "raw_traces" in summary:
        s = summary["raw_traces"]
        statements.append(
            f"{s['count']} debug trace(s) ({_human(s['bytes'])}) removed: detailed debugging evidence is gone."
        )
    if "temporary_logs" in summary:
        s = summary["temporary_logs"]
        statements.append(
            f"{s['count']} temporary log(s) ({_human(s['bytes'])}) removed: verbose console provenance is gone."
        )
    if "redundant_charts" in summary:
        s = summary["redundant_charts"]
        statements.append(
            f"{s['count']} redundant chart(s) ({_human(s['bytes'])}) removed: "
            "regenerate from retained reproducible inputs."
        )
    return statements


def write_discard_manifest(run: str, entries: list[FileEntry]) -> str:
    run = os.path.abspath(run)
    csv_path = os.path.join(run, DISCARD_MANIFEST_NAME)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rel_path", "category", "allocated_bytes"])
        for entry in entries:
            writer.writerow([entry.rel, categorize_discard(entry.rel), entry.allocated])
    statements = no_longer_recomputable(entries)
    with open(os.path.join(run, "NO_LONGER_RECOMPUTABLE.md"), "w", encoding="utf-8") as handle:
        handle.write("# No longer recomputable after cleanup\n\n")
        for statement in statements or ["Nothing claim-relevant was removed."]:
            handle.write(f"- {statement}\n")
    return csv_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def protected_paths(run: str, spec: dict) -> set[str]:
    """Artifacts that cleanup must NEVER delete, regardless of keep_globs."""
    run = os.path.abspath(run)
    protected: set[str] = set()
    for rel in spec.get("durable_artifacts", DEFAULT_DURABLE):
        protected.add(os.path.join(run, rel))
    for rel in spec.get("mandatory_files", MANDATORY_FILES).values():
        protected.add(os.path.join(run, rel))
    for ckpt in spec.get("selected_checkpoints", []):
        protected.add(ckpt if os.path.isabs(ckpt) else os.path.join(run, ckpt))
    record_path = os.path.join(run, "final_verification_record.json")
    if os.path.isfile(record_path):
        with open(record_path, encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("final_checkpoint_file"):
            ckpt = record["final_checkpoint_file"]
            protected.add(ckpt if os.path.isabs(ckpt) else os.path.join(run, ckpt))
    for name in (SPEC_NAME, DISCARD_MANIFEST_NAME, "NO_LONGER_RECOMPUTABLE.md", FINALIZED_NAME):
        protected.add(os.path.join(run, name))
    protected.add(os.path.join(run, "final_verification_record.json"))
    return protected


def _cmd_scan(args: argparse.Namespace) -> int:
    scan = scan_run(args.run)
    out_dir = args.out or os.path.join(args.run, "finalize_scan")
    written = write_scan_artifacts(scan, out_dir)
    summary = {
        "run": scan.root,
        "n_files": scan.n_files,
        "n_junctions_pruned": len(scan.junctions),
        "total_apparent_bytes": scan.total_apparent,
        "total_allocated_bytes": scan.total_allocated,
        "reclaimable_bytes": scan.reclaimable_bytes,
        **written,
    }
    print(json.dumps(summary, indent=2))
    return EXIT_OK


def _cmd_finalize(args: argparse.Namespace) -> int:
    run = os.path.abspath(args.run)
    scan = scan_run(run)
    spec = load_spec(run)
    out_dir = args.out or os.path.join(run, "finalize_report")
    os.makedirs(out_dir, exist_ok=True)

    keep_paths: set[str] = set()
    for pattern in spec.get("keep_globs", []):
        for entry in scan.entries:
            if glob_match(entry.rel, pattern):
                keep_paths.add(entry.path)
    for pattern in spec.get("required_globs", DEFAULT_REQUIRED_GLOBS):
        for entry in scan.entries:
            if glob_match(entry.rel, pattern):
                keep_paths.add(entry.path)
    keep_paths |= protected_paths(run, spec)
    delete, retain = select_deletions(scan, keep_paths)
    discard_summary = summarize_discarded(delete)
    no_recompute = no_longer_recomputable(delete)

    if args.apply and not args.cleanup:
        write_discard_manifest(run, delete)

    verify_res = verify(run, spec, run_checks=args.verify) if args.verify else None
    plan = {
        "run": run,
        "dry_run": not args.apply,
        "n_files": scan.n_files,
        "n_junctions_pruned": len(scan.junctions),
        "total_apparent_bytes": scan.total_apparent,
        "total_allocated_bytes": scan.total_allocated,
        "reclaimable_bytes": scan.reclaimable_bytes,
        "delete_candidates": len(delete),
        "retain": len(retain),
        "discarded": discard_summary,
        "no_longer_recomputable": no_recompute,
        "verify": None if verify_res is None else {"ok": verify_res.ok, "failures": verify_res.failures},
    }
    with open(os.path.join(out_dir, "finalize_plan.json"), "w", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
    print(json.dumps(plan, indent=2))

    if args.verify and verify_res is not None and not verify_res.ok:
        return EXIT_VERIFY_FAILED

    marker = os.path.join(run, FINALIZED_NAME)
    if args.verify and verify_res is not None and verify_res.ok and args.apply and not args.cleanup:
        payload = {
            "finalized_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "run": run,
            "n_files": scan.n_files,
            "reclaimable_bytes": scan.reclaimable_bytes,
            "verified": verify_res.checked,
        }
        with open(marker, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    if args.cleanup:
        if not os.path.isfile(marker):
            print(f"REFUSED: {FINALIZED_NAME} not present; run finalize --verify --apply first", file=sys.stderr)
            return EXIT_REFUSED
        if not os.path.isfile(os.path.join(run, DISCARD_MANIFEST_NAME)):
            print("REFUSED: discarded-file manifest missing", file=sys.stderr)
            return EXIT_REFUSED
        deleted = junction_safe_delete(run, delete, apply=args.apply)
        plan["deleted"] = deleted
        print(json.dumps({"deleted": deleted, "dry_run": not args.apply}, indent=2))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="finalize_experiment", description=__doc__)
    sub = parser.add_subparsers(dest="command")

    scan = sub.add_parser("scan", help="read-only junction/hardlink-aware inventory")
    scan.add_argument("--run", required=True)
    scan.add_argument("--out", default=None)
    scan.set_defaults(func=_cmd_scan)

    fin = sub.add_parser("finalize", help="verify then finalize/cleanup (dry-run default)")
    fin.add_argument("--run", required=True)
    fin.add_argument("--out", default=None)
    fin.add_argument("--verify", action="store_true")
    fin.add_argument("--cleanup", action="store_true")
    fin.add_argument("--apply", action="store_true", help="actually write marker / delete (default: dry-run)")
    fin.set_defaults(func=_cmd_finalize)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in {"scan", "finalize"}:
        argv = ["finalize", *argv]
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
