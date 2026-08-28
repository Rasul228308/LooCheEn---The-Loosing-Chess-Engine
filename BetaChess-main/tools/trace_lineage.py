"""Checkpoint-lineage forensic trace (read-only).

Walks model_data/ + training_lifecycle.jsonl + poc_metrics.jsonl +
promotion_history.jsonl and prints the per-iteration chain: checkpoint
hashes, parameter-delta norms, optimizer steps, gate status. Designed to
make any future carry-forward / rollback / no-op regression immediately
visible post-hoc (the iter20-23 incident: the old gate reverted every
trained candidate to the baseline; all four checkpoints became byte-
identical D1BD3E4E).

    python -m tools.trace_lineage
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re


def sha1_file(path):
    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[trace] could not read {path}: {exc}")
    return out


def main():
    print("=== Checkpoint lineage trace ===")
    ckpts = []
    for p in glob.glob("model_data/current_net_b8c128_iter*.pth.tar"):
        m = re.search(r"_iter(\d+)\.pth\.tar$", p)
        if m:
            ckpts.append((int(m.group(1)), p))
    for it, p in sorted(ckpts):
        h = sha1_file(p)
        dup = ""
        if it > 0 and ckpts and sha1_file(f"model_data/current_net_b8c128_iter{it - 1}.pth.tar") == h:
            dup = "  <-- IDENTICAL to previous iteration"
        print(f"  iter{it:3d} {h[:8]}  {os.path.basename(p)}{dup}")

    lifecycle = load_jsonl("training_lifecycle.jsonl")
    if lifecycle:
        print("\n=== training_lifecycle.jsonl ===")
        for r in lifecycle:
            print(
                f"  iter{r.get('iteration')}: in={str(r.get('input_hash'))[:8]} "
                f"out={str(r.get('output_hash'))[:8]} delta={r.get('param_delta_norm')} "
                f"steps={r.get('optimizer_steps')} epochs={r.get('epochs')}"
            )
    else:
        print("\n(no training_lifecycle.jsonl yet)")

    poc = load_jsonl("poc_metrics.jsonl")
    rejections = 0
    for r in poc:
        it = r.get("iteration")
        if r.get("promoted") is False:
            rejections += 1
        stop = r.get("stop_reason") or ""
        note = "REJECTED" if r.get("promoted") is False else ("promoted" if r.get("promoted") else "")
        if it is not None and (note or stop):
            print(f"  poc iter{it}: {note:9s} score={r.get('candidate_score_rate')} "
                  f"games={r.get('games')} bench={r.get('bench_score')} stop={stop}")
    print(f"\n  total rejection rows in poc_metrics: {rejections}")

    promo = load_jsonl("promotion_history.jsonl")
    if promo:
        print("\n=== promotion_history tail (mode/status) ===")
        for r in promo[-8:]:
            print(f"  iter{r.get('iteration')}: {r.get('mode')} {r.get('promotion_status')} "
                  f"outcome={r.get('outcome')} games={r.get('games')}")


if __name__ == "__main__":
    main()
