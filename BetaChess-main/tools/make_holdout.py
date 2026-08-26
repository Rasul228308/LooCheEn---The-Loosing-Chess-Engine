"""Make the frozen holdout dataset — move rows physically out of the pool.

Whole shard files are MOVED from the lichess dir and one past self-play
iteration into ``datasets/holdout/``. Because the files leave the loader's
scanning directories, training can never touch them (no loader changes).
The lichess shard-state is reset so the loader reinitializes against the
reduced pool.

Run once per dataset pool. Refuse to overwrite an existing holdout unless
``--force``.
"""

import argparse
import json
import os
import random
import shutil
import sys
from datetime import datetime

import numpy as np

LICHESS_DIR = "datasets/human_antichess_strict"
SHARD_STATE = os.path.join(LICHESS_DIR, "_shard_state.json")


def _row_count(path):
    with np.load(path, allow_pickle=True, encoding="latin1") as shard:
        if "states" in shard:
            states = shard["states"]
            return states.shape[0] if states.ndim >= 2 else states.shape[0] // (8 * 8 * 16)
        if "rows" in shard:
            return len(shard["rows"])
    return 0


def _pick_shards(directory, target_rows, rng, source):
    files = sorted(
        [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".npz")]
    )
    rng.shuffle(files)
    picked, rows = [], 0
    for path in files:
        if rows >= target_rows:
            break
        n = _row_count(path)
        picked.append((path, n))
        rows += n
    if not picked:
        print(f"[holdout] no .npz shards found in {directory}")
        return []
    print(
        f"[holdout] picked {len(picked)} {source} shard(s) = {rows} rows "
        f"(target {target_rows}, from {directory})"
    )
    return picked


def make_holdout(holdout_dir, lichess_rows, selfplay_rows, selfplay_iter=None, force=False, seed=1234):
    if os.path.isdir(holdout_dir) and not force:
        print(f"[holdout] {holdout_dir} already exists; use --force to rebuild")
        return False

    rng = random.Random(seed)
    moved = {"lichess": [], "selfplay": []}

    lichess_picked = _pick_shards(LICHESS_DIR, lichess_rows, rng, "lichess")
    if not lichess_picked:
        print("[holdout] aborting: no lichess shards")
        return False

    if selfplay_iter is None:
        iters = sorted(
            int(d[4:]) for d in os.listdir("datasets") if d.startswith("iter") and d[4:].isdigit()
        )
        selfplay_iter = iters[-3] if len(iters) >= 3 else (iters[-1] if iters else None)
    if selfplay_iter is None:
        print("[holdout] aborting: no self-play iteration dirs")
        return False
    selfplay_dir = f"datasets/iter{selfplay_iter}"
    selfplay_picked = _pick_shards(selfplay_dir, selfplay_rows, rng, "selfplay")
    if not selfplay_picked:
        print(f"[holdout] aborting: no shards in {selfplay_dir}")
        return False

    if os.path.isdir(holdout_dir) and force:
        shutil.rmtree(holdout_dir)
    os.makedirs(holdout_dir, exist_ok=True)

    for source, picked in (("lichess", lichess_picked), ("selfplay", selfplay_picked)):
        for src_path, n in picked:
            dest = os.path.join(holdout_dir, f"{source}_{os.path.basename(src_path)}")
            shutil.move(src_path, dest)
            moved[source].append({"file": os.path.basename(dest), "rows": n})
            print(f"[holdout] moved {os.path.basename(src_path)} -> {dest} ({n} rows)")

    if os.path.exists(SHARD_STATE):
        os.remove(SHARD_STATE)
        print("[holdout] reset lichess _shard_state.json (pool changed)")

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sources": {
            "lichess": {"files": moved["lichess"], "rows": sum(m["rows"] for m in moved["lichess"])},
            "selfplay": {
                "files": moved["selfplay"],
                "rows": sum(m["rows"] for m in moved["selfplay"]),
                "iteration": selfplay_iter,
            },
        },
        "note": "Frozen holdout — physically removed from the training pool. Do not move back.",
    }
    with open(os.path.join(holdout_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[holdout] wrote {os.path.join(holdout_dir, 'meta.json')}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Build the frozen holdout dataset (moves shards out of the pool).")
    parser.add_argument("--holdout-dir", default="datasets/holdout")
    parser.add_argument("--lichess-rows", type=int, default=10000)
    parser.add_argument("--selfplay-rows", type=int, default=5000)
    parser.add_argument("--selfplay-iter", type=int, default=None, help="past iteration slice (default: 3rd-newest)")
    parser.add_argument("--force", action="store_true", help="rebuild even if holdout exists")
    parser.add_argument("--dry-run", action="store_true", help="print what would be moved, do nothing")
    args = parser.parse_args()

    selfplay_iter = args.selfplay_iter
    if selfplay_iter is None:
        iters = sorted(
            int(d[4:]) for d in os.listdir("datasets") if d.startswith("iter") and d[4:].isdigit()
        )
        selfplay_iter = iters[-3] if len(iters) >= 3 else (iters[-1] if iters else None)

    if args.dry_run:
        rng = random.Random(1234)
        for source, rows in (("lichess", args.lichess_rows), ("selfplay", args.selfplay_rows)):
            _pick_shards(
                LICHESS_DIR if source == "lichess" else f"datasets/iter{selfplay_iter}",
                rows,
                rng,
                source,
            )
        return

    ok = make_holdout(args.holdout_dir, args.lichess_rows, args.selfplay_rows, selfplay_iter, args.force)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
