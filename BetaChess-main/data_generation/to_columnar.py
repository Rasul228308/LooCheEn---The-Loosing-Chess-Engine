"""Convert legacy per-row training shards to the columnar NPZ schema.

Legacy shards (.pkl / .pickle / "rows"-key .npz) hold per-row Python
objects; the columnar schema (states / policies|moves / values / q_values /
moves_left / sources / weights) loads straight into typed arrays via
``_load_training_shard`` (the columnar data path). Run once per legacy
directory so every future load skips the per-row object tax:

    python -m data_generation.to_columnar --dir datasets/legacy_model
    python -m data_generation.to_columnar --dir datasets/iter0 --dry-run
    python -m data_generation.to_columnar --dir datasets/iter0 --delete-originals

Safety: output files are written as new .npz files next to the originals.
Originals are only removed with the explicit ``--delete-originals`` flag
(never by default). ``--dry-run`` lists what would be converted.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from beta_chess import SOURCE_CODE_TO_LABEL, _iter_shard_files, _load_training_shard
from beta_chess.data_loader import _rows_from_npz_columnar


def is_legacy_shard(path):
    """True when the file uses the legacy per-row representation.

    .pkl/.pickle are always legacy; .npz is legacy only when it is not in
    the columnar schema (i.e. it has a ``rows`` key).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".pkl", ".pickle"):
        return True
    if ext == ".npz":
        return _rows_from_npz_columnar(path, "selfplay") is None
    return False


def _write_columnar(path, cd):
    """Write a ColumnarData as a columnar NPZ shard (labels, not codes)."""
    sources = np.array(
        [SOURCE_CODE_TO_LABEL.get(int(c), "unknown") for c in cd.sources.tolist()], dtype=object
    )
    np.savez(
        path,
        states=np.ascontiguousarray(cd.states),
        policy_indices=np.ascontiguousarray(cd.policy_indices),
        policy_probs=np.ascontiguousarray(cd.policy_probs),
        policy_row_ptr=np.ascontiguousarray(cd.policy_row_ptr),
        values=np.ascontiguousarray(cd.values),
        q_values=np.ascontiguousarray(cd.q_values),
        moves_left=np.ascontiguousarray(cd.moves_left),
        sources=sources,
        policy_weights=np.ascontiguousarray(cd.policy_weights),
        value_weights=np.ascontiguousarray(cd.value_weights),
    )


def _out_path_for(path):
    """Columnar output path: ``foo.pkl`` -> ``foo.npz``; when that already
    exists (or the source is a rows-key ``.npz``) -> ``foo.columnar.npz`` so
    an already-columnar name never clobbers its legacy source."""
    base, ext = os.path.splitext(path)
    candidate = f"{base}.npz"
    if ext.lower() == ".npz" or os.path.exists(candidate):
        return f"{base}.columnar.npz"
    return candidate


def convert_dir(data_dir, dry_run=False, delete_originals=False):
    """Convert every legacy shard under ``data_dir`` to the columnar schema.

    Returns the list of (source, output) pairs written (or planned under
    --dry-run).
    """
    results = []
    for path in _iter_shard_files(data_dir):
        if not is_legacy_shard(path):
            continue
        cd = _load_training_shard(path, "selfplay")
        if cd is None or len(cd) == 0:
            print(f"[to-columnar] skip {path}: no compatible rows")
            continue
        out = _out_path_for(path)
        if os.path.abspath(out) == os.path.abspath(path):
            print(f"[to-columnar] skip {path}: already columnar")
            continue
        if dry_run:
            print(f"[to-columnar] would convert {path} -> {out} ({len(cd)} rows)")
        else:
            _write_columnar(out, cd)
            print(f"[to-columnar] converted {path} -> {out} ({len(cd)} rows)")
            if delete_originals:
                os.remove(path)
                print(f"[to-columnar] deleted original {path}")
        results.append((path, out))
    if not results:
        print(f"[to-columnar] no legacy shards found under {data_dir}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Convert legacy per-row shards to columnar NPZ")
    parser.add_argument("--dir", required=True, help="directory tree to convert")
    parser.add_argument("--dry-run", action="store_true", help="list conversions without writing")
    parser.add_argument(
        "--delete-originals",
        action="store_true",
        help="remove the legacy source files after a successful conversion (default: keep)",
    )
    args = parser.parse_args()
    convert_dir(args.dir, dry_run=args.dry_run, delete_originals=args.delete_originals)


if __name__ == "__main__":
    main()
