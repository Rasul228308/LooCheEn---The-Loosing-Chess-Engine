#!/usr/bin/env python
"""Autonomous reads-ramp driver (Option B, 5 blocks x 5 iterations).

Runs the aggressive self-play reads ramp fully unattended. Each block pins
``mcts.num_reads = num_reads_start = num_reads_max`` in settings.json, runs
``python pipeline.py --games 1000 --max-positions 250000 --end-iter <end>``
(which auto-resumes from the checkpoint), verifies the block completed to the
expected iteration, and logs the block's wall + book value_accuracy rows.

  block  reads  iters        end-iter   est.
  1      600    119-123      124        ~60 min
  2      900    124-128      129        ~75 min
  3      1200   129-133      134        ~90 min
  4      1600   134-138      139        ~110 min
  5      2000   139-143      144        ~130 min
                                        ~9 h total (incl. SPRT/bench/book)

Per-block logs:   logs/reads_ramp_block{N}_stdout.log
Overview log:     logs/reads_ramp_run.log

Usage:
  python tools/run_reads_ramp.py                # run all 5 blocks
  python tools/run_reads_ramp.py --start-block 3  # resume from block 3
  python tools/run_reads_ramp.py --dry-run         # print the plan only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS = os.path.join(ROOT, "settings.json")
CHECKPOINT = os.path.join(ROOT, "training_checkpoint.json")
DASHBOARD = os.path.join(ROOT, "book_validation_dashboard.jsonl")
LOG_DIR = os.path.join(ROOT, "logs")
OVERVIEW = os.path.join(LOG_DIR, "reads_ramp_run.log")

BLOCKS = [
    (600, 124),
    (900, 129),
    (1200, 134),
    (1600, 139),
    (2000, 144),
]
GAMES = 1000
MAX_POSITIONS = 250000
BLOCK_TIMEOUT_S = 8 * 3600  # 8 h safety net per block (2000-reads blocks run ~5.5 h)


def set_reads(reads: int) -> None:
    """Pin self-play reads to ``reads`` in settings.json (also lifts the
    auto-plan cap, since plan.reads_max = clamp(cap, start, max) = reads)."""
    with open(SETTINGS, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["mcts"]["num_reads"] = reads
    cfg["mcts"]["num_reads_start"] = reads
    cfg["mcts"]["num_reads_max"] = reads
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def last_completed() -> int:
    with open(CHECKPOINT, encoding="utf-8") as f:
        return int(json.load(f)["last_completed_iteration"])


def block_value_accs(start_iter: int, end_iter: int):
    """value_accuracy rows from the book dashboard for this block's OWN
    candidates (iteration start+1..end-1 -> candidates start+2..end)."""
    if not os.path.exists(DASHBOARD):
        return []
    out = []
    with open(DASHBOARD, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            name = row.get("ckpt", "")
            try:
                it = int(name.split("iter")[1].split(".")[0])
            except (IndexError, ValueError):
                continue
            if start_iter + 1 < it <= end_iter:
                out.append((it, row.get("value_accuracy"), row.get("win_move_top5")))
    return sorted(out)


def run_block(reads: int, end_iter: int, block_idx: int) -> None:
    start = last_completed()
    print(f"\n[ramp] BLOCK {block_idx}/5: reads={reads} iters=[{start + 1},{end_iter})", flush=True)
    set_reads(reads)
    os.makedirs(LOG_DIR, exist_ok=True)
    out_path = os.path.join(LOG_DIR, f"reads_ramp_block{block_idx}_stdout.log")
    with open(out_path, "w", encoding="utf-8") as out:
        t0 = time.time()
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-u",  # unbuffered stdout so the block log shows [TIME]/[BOOK] in real time
                    "pipeline.py",
                    "--games",
                    str(GAMES),
                    "--max-positions",
                    str(MAX_POSITIONS),
                    "--end-iter",
                    str(end_iter),
                ],
                cwd=ROOT,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=BLOCK_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            got = last_completed()
            msg = (
                f"[ramp] BLOCK {block_idx}: TIMED OUT after {BLOCK_TIMEOUT_S / 3600:.0f}h "
                f"(block too slow at reads={reads}); pipeline was killed. "
                f"last_completed={got} (block covers {start + 1}-{end_iter - 1}). "
                f"Resume with: python tools/run_reads_ramp.py --start-block {block_idx}"
            )
            print(msg, flush=True)
            with open(OVERVIEW, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            raise SystemExit(msg) from None
        wall_s = time.time() - t0
    expected = end_iter - 1
    got = last_completed()
    accs = block_value_accs(start, end_iter)
    ok = proc.returncode == 0 and got == expected
    summary = (
        f"[ramp] BLOCK {block_idx}: reads={reads} wall={wall_s / 60:.1f} min "
        f"exit={proc.returncode} last_completed={got} (expected {expected}) "
        f"{'OK' if ok else 'FAILED'} value_acc={[a[1] for a in accs]} win_top5={[a[2] for a in accs]}"
    )
    print(summary, flush=True)
    with open(OVERVIEW, "a", encoding="utf-8") as f:
        f.write(summary + "\n")
    if not ok:
        raise SystemExit(
            f"[ramp] block {block_idx} did not complete cleanly; fix and re-run "
            f"(--start-block {block_idx}); it resumes at iter {got + 1}. See {out_path}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start-block", type=int, default=1, help="resume from this block (1-5)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without running")
    args = ap.parse_args()

    print(f"[ramp] current last_completed = {last_completed()} (next block 1 starts at iter 119)")
    for i, (reads, end_iter) in enumerate(BLOCKS, start=1):
        if i < args.start_block:
            continue
        start = last_completed()
        print(f"[ramp]   block {i}: reads={reads} -> pipeline.py --games {GAMES} "
              f"--max-positions {MAX_POSITIONS} --end-iter {end_iter}  (iters [{start + 1},{end_iter}))")
        if not args.dry_run:
            run_block(reads, end_iter, i)
    if args.dry_run:
        print("[ramp] dry-run complete — no changes made.")
    else:
        print("\n[ramp] ramp finished. Ready for diagnostics (book value_accuracy + bench per block).")


if __name__ == "__main__":
    main()
