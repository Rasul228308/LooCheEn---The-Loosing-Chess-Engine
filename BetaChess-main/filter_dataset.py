#!/usr/bin/env python
"""
Single-pass strict filter pipeline for Lichess Antichess PGN.zst files.

Perf strategy:
  1. Header-only pre-filter (~5us per game) — variant, result, rated,
     abnormal term, both-player ratings, time control base seconds.
  2. Ply count from movetext (~20us, regex) — no board replay needed.
  3. Full parse + board replay + board encode ONLY for the ~1-3 % that
     survive both stages.  >> 5-20x speedup vs parsing every game.

  4. Multiprocessing: one item per file, each writes to its own
     temp_worker_{idx}/ subdir.  Merged + renumbered at the end.
  5. Workers default to os.cpu_count() for maximum throughput.

Output NPZ format (identical to human_import.write_npz_shard):
  states, moves, values, sources, policy_weights, value_weights

Raw PGN.zst files are NEVER deleted.
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from io import StringIO

import chess
import chess.pgn
import chess.variant

from human_import import game_to_rows, open_pgn_text, parse_int, write_npz_shard

# ── file discovery ──

DATASETS_DIR = "datasets"

SKIP_DIRS = {
    os.path.normpath(os.path.join(DATASETS_DIR, d))
    for d in (
        "human_antichess",
        "human_antichess_strict",
        "book_starts",
        "human_antichess_loose",
        "human_antichess_medium",
    )
}


def discover_files():
    pattern = os.path.join(DATASETS_DIR, "lichess_db_antichess_rated_*.pgn.zst")
    files = sorted(glob.glob(pattern))
    out = []
    for f in files:
        d = os.path.normpath(os.path.dirname(f))
        if d not in SKIP_DIRS and "iter" not in os.path.basename(d):
            out.append(f)
    return out


# ── header / movetext helpers ──

_HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]$')
_MOVE_NUM_RE = re.compile(r"(?:^|\s)(\d+)(?:\.\.\.)?\.\s")


def parse_headers_from_text(text):
    d = {}
    for line in text.split("\n"):
        if line.strip() == "":
            break
        m = _HEADER_RE.match(line.strip())
        if m:
            d[m.group(1)] = m.group(2)
    return d


def count_ply_from_text(text):
    numbers = _MOVE_NUM_RE.findall(text)
    if not numbers:
        return 0
    last = max(int(n) for n in numbers)
    return last * 2


def read_game_text_blocks(handle):
    lines = []
    started = False
    for line in handle:
        if not started:
            if line.startswith("[Event "):
                started = True
                lines.append(line)
            continue

        if line.startswith("[Event "):
            yield "".join(lines)
            lines = [line]
        else:
            lines.append(line)
    if lines and started:
        yield "".join(lines)


# ── filters ──


def _base_seconds(tc):
    if not tc or tc == "-":
        return None
    return parse_int(tc.split("+")[0], None)


def strict_header_filter(headers, args, counts):
    if headers.get("Variant", "").lower() != "antichess":
        counts["not_antichess"] += 1
        return False

    result = headers.get("Result", "*")
    if result not in {"1-0", "0-1", "1/2-1/2"}:
        counts["bad_result"] += 1
        return False

    if args.require_rated and "rated" not in headers.get("Event", "").lower():
        counts["unrated"] += 1
        return False

    if args.reject_abnormal:
        term = headers.get("Termination", "").lower()
        if term in {"abandoned", "rules infraction", "unterminated"}:
            counts["abnormal_term"] += 1
            return False

    w_elo = parse_int(headers.get("WhiteElo"), 0)
    b_elo = parse_int(headers.get("BlackElo"), 0)
    if min(w_elo, b_elo) < args.min_rating:
        counts["low_min_rating"] += 1
        return False
    if (w_elo + b_elo) / 2.0 < args.min_avg_rating:
        counts["low_avg_rating"] += 1
        return False

    tc = headers.get("TimeControl", "-")
    bs = _base_seconds(tc)
    if bs is None or bs < args.min_base_seconds:
        counts["too_fast_tc"] += 1
        return False

    return True


# ── per-file worker ──


def _process_one_file(args_packed):
    fpath, out_dir, filter_args_ns, file_idx = args_packed
    args = filter_args_ns
    fname = os.path.basename(fpath)

    # Per-file temp dir → zero write collisions across workers
    temp_dir = os.path.join(out_dir, f"temp_worker_{file_idx}")
    os.makedirs(temp_dir, exist_ok=True)

    counts = {
        "scanned": 0,
        "not_antichess": 0,
        "bad_result": 0,
        "unrated": 0,
        "abnormal_term": 0,
        "low_min_rating": 0,
        "low_avg_rating": 0,
        "too_fast_tc": 0,
        "too_short": 0,
        "accepted_games": 0,
        "total_positions_saved": 0,
    }

    shard_rows = []
    shard_idx = 0
    written = []
    t0 = time.time()

    try:
        with open_pgn_text(fpath) as handle:
            for block in read_game_text_blocks(handle):
                counts["scanned"] += 1

                # Phase 1: header-only filter (fast, ~5us)
                headers = parse_headers_from_text(block)
                if not strict_header_filter(headers, args, counts):
                    continue

                # Phase 2: ply count from text (fast, ~20us)
                if count_ply_from_text(block) < args.min_plies:
                    counts["too_short"] += 1
                    continue

                # Phase 3: full parse + encode (expensive, only survivors)
                try:
                    game = chess.pgn.read_game(StringIO(block))
                except Exception:
                    continue
                if game is None:
                    continue

                rows = game_to_rows(game, args.policy_weight, args.value_weight)
                if not rows:
                    continue

                counts["accepted_games"] += 1
                counts["total_positions_saved"] += len(rows)
                shard_rows.extend(rows)

                while len(shard_rows) >= args.shard_size:
                    chunk = shard_rows[: args.shard_size]
                    p = write_npz_shard(chunk, temp_dir, shard_idx)
                    written.append(p)
                    shard_idx += 1
                    shard_rows = shard_rows[args.shard_size :]

    except Exception as exc:
        print(f"  ERROR in {fname}: {exc}", file=sys.stderr)

    if shard_rows:
        p = write_npz_shard(shard_rows, temp_dir, shard_idx)
        written.append(p)

    elapsed = time.time() - t0
    stats = {
        "file": fname,
        "elapsed_s": round(elapsed, 1),
        "scanned": counts["scanned"],
        "accepted": counts["accepted_games"],
        "positions": counts["total_positions_saved"],
    }
    return counts, written, stats


# ── merge helpers ──


def _merge_worker_shards(work_dir):
    temp_dirs = sorted(glob.glob(os.path.join(work_dir, "temp_worker_*")))
    all_shards = []
    for td in temp_dirs:
        for f in sorted(glob.glob(os.path.join(td, "lichess_shard_*.npz"))):
            all_shards.append(f)

    final_paths = []
    for new_idx, src in enumerate(all_shards):
        dst = os.path.join(work_dir, f"lichess_shard_{new_idx:06d}.npz")
        shutil.move(src, dst)
        final_paths.append(dst)

    for td in temp_dirs:
        try:
            shutil.rmtree(td)
        except OSError:
            pass

    return final_paths


def _merge_counts(counts_list):
    merged = {}
    for c in counts_list:
        for k, v in c.items():
            merged[k] = merged.get(k, 0) + v
    return merged


# ── pre-scan ──


def _do_pre_scan(files):
    print("\n" + "=" * 60)
    print("PRE-SCAN: counting headers (fast, one-time)")
    print("=" * 60)
    results = []
    total_size = 0
    all_games = 0
    all_antichess = 0
    for fpath in files:
        try:
            sz = os.path.getsize(fpath)
        except OSError:
            sz = 0
        size_mb = sz / 1048576.0
        total_size += size_mb
        gc = ac = 0
        with open_pgn_text(fpath) as h:
            text = h.read()
            gc = text.count("[Event ")
            ac = text.count('[Variant "Antichess"]')
        pct = (ac / gc * 100) if gc > 0 else 0.0
        all_games += gc
        all_antichess += ac
        results.append(
            {
                "filename": os.path.basename(fpath),
                "size_mb": round(size_mb, 2),
                "total_games": gc,
                "antichess_games": ac,
                "antichess_pct": round(pct, 2),
            }
        )
        print(f"  {results[-1]['filename']:55s}  {gc:>8d} games  {ac:>8d} antichess  ({pct:5.1f}%)  {size_mb:>7.1f} MB")
    summary = {
        "total_files": len(files),
        "total_size_mb": round(total_size, 2),
        "total_games_all": all_games,
        "total_antichess_games": all_antichess,
        "files": results,
    }
    os.makedirs(DATASETS_DIR, exist_ok=True)
    with open(os.path.join(DATASETS_DIR, "pre_scan.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved: datasets/pre_scan.json\n")


# ── main ──


def main():
    parser = argparse.ArgumentParser(description="Single-pass strict filter Lichess Antichess PGNs -> NPZ shards.")
    parser.add_argument("--min-base-seconds", type=int, default=120)
    parser.add_argument("--min-rating", type=int, default=2000)
    parser.add_argument("--min-avg-rating", type=int, default=2150)
    parser.add_argument("--min-plies", type=int, default=46)
    parser.add_argument("--workers", type=int, default=0, help="Worker count (default: CPU count).")
    parser.add_argument("--policy-weight", type=float, default=0.3)
    parser.add_argument("--value-weight", type=float, default=0.1)
    parser.add_argument("--shard-size", type=int, default=10000)
    args_cli = parser.parse_args()

    files = discover_files()
    if not files:
        print("No PGN.zst files found in datasets/.")
        return

    n_workers = args_cli.workers if args_cli.workers > 0 else max(1, os.cpu_count() or 4)
    n_workers = min(n_workers, len(files))

    in_mb_total = sum(os.path.getsize(f) / 1048576.0 for f in files)
    print(f"Found {len(files)} PGN.zst files ({in_mb_total:.0f} MB total)  |  Workers: {n_workers}")

    # Pre-scan (one-time)
    if not os.path.exists(os.path.join(DATASETS_DIR, "pre_scan.json")):
        _do_pre_scan(files)
    else:
        print("pre_scan.json exists, skipping re-scan.")

    # Build filter config
    ns = argparse.Namespace()
    ns.min_base_seconds = args_cli.min_base_seconds
    ns.min_rating = args_cli.min_rating
    ns.min_avg_rating = args_cli.min_avg_rating
    ns.min_plies = args_cli.min_plies
    ns.shard_size = args_cli.shard_size
    ns.policy_weight = args_cli.policy_weight
    ns.value_weight = args_cli.value_weight
    ns.require_rated = True
    ns.reject_abnormal = True

    work_dir = os.path.join(DATASETS_DIR, "human_antichess_strict")
    os.makedirs(work_dir, exist_ok=True)

    # Clean old output
    for old in glob.glob(os.path.join(work_dir, "lichess_shard_*.npz")):
        os.remove(old)

    print(f"\n{'=' * 60}")
    print("SINGLE-PASS STRICT FILTER")
    print(f"{'=' * 60}")
    print(
        f"  Filters: base_s>={ns.min_base_seconds}  "
        f"rating>={ns.min_rating}  avg>={ns.min_avg_rating}  "
        f"plies>={ns.min_plies}"
    )
    print(f"  Output: {work_dir}/")
    t0 = time.time()

    # Each file gets its own unique worker_id → zero output collisions
    items = [(f, work_dir, ns, i) for i, f in enumerate(files)]

    with mp.Pool(n_workers) as pool:
        results = pool.map(_process_one_file, items)

    # Merge temp dirs → sequentially-numbered shards
    print("\n  Merging worker shards ...")
    all_paths = _merge_worker_shards(work_dir)
    elapsed = time.time() - t0

    # Collate stats
    counts_list, all_stats = [], []
    for c, _paths, st in results:
        counts_list.append(c)
        all_stats.append(st)

    totals = _merge_counts(counts_list)
    in_mb = sum(os.path.getsize(f) / 1048576.0 for f in files if os.path.isfile(f))
    out_mb = sum(os.path.getsize(p) / 1048576.0 for p in all_paths if os.path.isfile(p))

    print(f"\n  {'-' * 50}")
    print(
        f"  Elapsed: {elapsed:.0f}s  |  scanned={totals['scanned']}  "
        f"accepted={totals['accepted_games']}  positions={totals['total_positions_saved']}"
    )
    print(
        f"  Shards: {len(all_paths)}  |  In: {in_mb:.0f} MB  Out: {out_mb:.1f} MB"
        + (f"  Shrunk: {in_mb / out_mb:.1f}x" if out_mb > 0 else "")
    )
    print(
        f"  Rejects: not_antichess={totals['not_antichess']}  "
        f"bad_result={totals['bad_result']}  unrated={totals['unrated']}  "
        f"abnormal={totals['abnormal_term']}"
    )
    print(
        f"  Rejects: low_min={totals['low_min_rating']}  "
        f"low_avg={totals['low_avg_rating']}  too_fast={totals['too_fast_tc']}  "
        f"too_short={totals['too_short']}"
    )

    # Write summary
    summary = {
        "pass": "strict_single",
        "filters": {
            "min_base_seconds": ns.min_base_seconds,
            "min_rating": ns.min_rating,
            "min_avg_rating": ns.min_avg_rating,
            "min_plies": ns.min_plies,
        },
        "input_size_mb": round(in_mb, 2),
        "output_size_mb": round(out_mb, 2),
        "size_ratio": round(in_mb / out_mb, 2) if out_mb > 0 else None,
        "elapsed_s": round(elapsed, 1),
        "counts": totals,
        "shards": len(all_paths),
        "workers": n_workers,
    }
    sp = os.path.join(work_dir, "filter_summary.json")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary -> {sp}")
    print(f"  Final output -> {work_dir}/")


if __name__ == "__main__":
    main()
