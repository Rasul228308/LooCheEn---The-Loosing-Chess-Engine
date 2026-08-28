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
        prev_out = None
        chain_ok = True
        for r in sorted(lifecycle, key=lambda x: x.get("iteration", -1)):
            it = r.get("iteration")
            in_h = r.get("trainer_input_hash") or r.get("input_hash")
            out_h = r.get("candidate_output_hash") or r.get("output_hash")
            chain = ""
            if prev_out is not None:
                if in_h == prev_out:
                    chain = "  chain-OK"
                else:
                    chain = f"  <-- CHAIN BREAK: input != prior output ({str(prev_out)[:8]})"
                    chain_ok = False
            prev_out = out_h
            print(
                f"  iter{it}: in={str(in_h)[:8]} out={str(out_h)[:8]} "
                f"delta={r.get('param_delta_norm')} steps={r.get('optimizer_steps')} "
                f"batches={r.get('batches_consumed')} loss={r.get('final_train_loss')} "
                f"promo={r.get('promotion_status')}{chain}"
            )
        print(f"\n  chain continuity (input(t+1)==output(t)): {'PASS' if chain_ok else 'FAIL'}")
    else:
        print("\n(no training_lifecycle.jsonl yet)")

    dash = load_jsonl("search_quality_dashboard.jsonl")
    if dash:
        print("\n=== search_quality_dashboard (per candidate, sub-suite means) ===")
        by_cand = {}
        for r in dash:
            key = str(r.get("candidate_checkpoint_hash"))[:8]
            by_cand.setdefault(key, {"n": 0, "ce": 0.0, "kl": 0.0, "top1": 0.0, "top5": 0.0,
                                     "regret": 0.0, "valerr": 0.0, "mass": 0.0})
            a = by_cand[key]
            a["n"] += 1
            for k, v in [("ce", "policy_ce"), ("kl", "policy_kl"), ("top1", "top1_overlap"),
                         ("top5", "top5_overlap"), ("regret", "action_regret"),
                         ("valerr", "value_error"), ("mass", "legal_policy_mass")]:
                val = r.get(v)
                if val is not None and val == val:
                    a[k] += val
        for key, a in sorted(by_cand.items()):
            n = max(1, a["n"])
            print(
                f"  candidate {key}: n={a['n']:3d} CE={a['ce']/n:.3f} KL={a['kl']/n:.3f} "
                f"top1={a['top1']/n:.3f} top5={a['top5']/n:.3f} regret={a['regret']/n:.3f} "
                f"valerr={a['valerr']/n:.3f} mass={a['mass']/n:.3f}"
            )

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
