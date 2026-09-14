#!/usr/bin/env python
"""Frozen-probe activation diagnostics (read-only, compact summaries).

Runs a fixed probe set through a checkpoint in eval mode and records COMPACT
per-layer activation summaries (no full tensors, no training-batch logging, no
change to production settings.json or the training hot path).

Probe sources (fixed, hashed): book (Watkins corpus), suite (frozen search-quality
suite), holdout (datasets/holdout). A stable probe-list hash is persisted so runs
are comparable; the manifest records the collection mode, probe hash, sample
counts, and wall-time overhead.

Usage:
  python tools/activation_probe.py --ckpt model_data/current_net_b8c128_iter236.pth.tar \
      --probe book suite holdout --max-positions 64 --out diagnostics/reports/activation_probe.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

NEAR_ZERO = 1e-6
SATURATION_ABS = 6.0


def probe_list_hash(ids) -> str:
    return hashlib.sha256("\n".join(str(i) for i in ids).encode("utf-8")).hexdigest()


def summarize_activation(act) -> dict:
    """Compact per-layer summary from a captured activation tensor."""
    import torch

    flat = act.detach().float().reshape(-1)
    n = flat.numel()
    if n == 0:
        return {"n": 0}
    q = torch.quantile(
        flat, torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99], device=flat.device)
    )
    # channel-wise variance for conv/bn outputs (N,C,...); else per-feature
    x = act.detach().float()
    if x.dim() >= 2:
        ch = x.reshape(x.size(0), x.size(1), -1).permute(1, 0, 2).reshape(x.size(1), -1)
        ch_std = ch.std(dim=1)
        dead_channels = int((ch_std < 1e-6).sum().item())
        channel_variance_mean = float(ch_std.square().mean().item())
    else:
        dead_channels = 0
        channel_variance_mean = float(x.var().item())
    return {
        "n": int(n),
        "shape": list(act.shape),
        "mean": round(float(flat.mean()), 8),
        "std": round(float(flat.std()), 8),
        "median": round(float(q[2]), 8),
        "p01": round(float(q[0]), 8),
        "p05": round(float(q[1]), 8),
        "p95": round(float(q[3]), 8),
        "p99": round(float(q[4]), 8),
        "near_zero_frac": round(float((flat.abs() < NEAR_ZERO).float().mean()), 8),
        "saturated_frac": round(float((flat.abs() > SATURATION_ABS).float().mean()), 8),
        "dead_channels": dead_channels,
        "channel_variance_mean": round(channel_variance_mean, 10),
        "max_abs": round(float(flat.abs().max()), 8),
    }


def _load_probe_states(probe: str, max_positions: int, selfplay_dir: str | None):
    """Return list of (probe_id, encoded_state_np) for a probe source."""
    import numpy as np

    import encoding

    if probe == "book":
        import chess.variant

        path = os.path.join(ROOT, "datasets", "watkins", "book_positions.jsonl")
        recs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    recs.append(json.loads(line))
                if len(recs) >= max_positions:
                    break
        return [
            (r["fen"], encoding.encode_board(chess.variant.AntichessBoard(r["fen"])))
            for r in recs
        ]
    if probe == "suite":
        import chess.variant

        with open(
            os.path.join(ROOT, "search_quality_suite.json"), encoding="utf-8"
        ) as f:
            suite = json.load(f)
        pos = suite["positions"][:max_positions]
        return [
            (p["fen"], encoding.encode_board(chess.variant.AntichessBoard(p["fen"])))
            for p in pos
        ]
    if probe == "holdout":
        from evaluation.metrics import load_holdout_rows

        cd = load_holdout_rows(os.path.join(ROOT, "datasets", "holdout"))
        if cd is None:
            return []
        states = cd.states[:max_positions]
        return [(f"holdout_{i}", np.asarray(s)) for i, s in enumerate(states)]
    if probe == "selfplay":
        if not selfplay_dir or not os.path.isdir(selfplay_dir):
            return []
        import glob

        from beta_chess import _load_training_shard

        out = []
        for shard in sorted(glob.glob(os.path.join(selfplay_dir, "*.npz"))):
            cd = _load_training_shard(shard, "selfplay")
            if cd is None:
                continue
            for i, s in enumerate(cd.states):
                out.append((f"{os.path.basename(shard)}_{i}", np.asarray(s)))
                if len(out) >= max_positions:
                    return out
        return out
    return []


def run_probe(ckpt, probes, max_positions, batch_size, device_str, selfplay_dir=None):
    import numpy as np
    import torch

    from beta_chess import diagnostics as diag
    from evaluation.arena import load_net_from_checkpoint

    device = torch.device(device_str)
    net = load_net_from_checkpoint(ckpt)
    net.to(device).eval()

    rows = []
    ids_all = []
    t0 = time.time()
    for probe in probes:
        pairs = _load_probe_states(probe, max_positions, selfplay_dir)
        if not pairs:
            continue
        ids_all += [p[0] for p in pairs]
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            states = np.stack([p[1] for p in chunk]).transpose(0, 3, 1, 2)
            tensor = torch.from_numpy(np.ascontiguousarray(states)).float().to(device)
            handles, store = diag.register_activation_hooks(net)
            with torch.no_grad():
                net(tensor)
            for name, act in store.items():
                s = summarize_activation(act)
                s.update(
                    {
                        "probe": probe,
                        "layer": name,
                        "ckpt": os.path.basename(ckpt),
                        "probe_id_hash": probe_list_hash([p[0] for p in chunk]),
                    }
                )
                rows.append(s)
            for h in handles:
                h.remove()
    elapsed = time.time() - t0
    return rows, ids_all, elapsed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--probe",
        nargs="+",
        default=["book", "suite", "holdout"],
        choices=["book", "suite", "holdout", "selfplay"],
    )
    ap.add_argument("--max-positions", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if _cuda() else "cpu")
    ap.add_argument("--selfplay-dir", default=None)
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "diagnostics", "reports", "activation_probe.jsonl"),
    )
    ap.add_argument("--manifest-out", default=None)
    args = ap.parse_args(argv)

    rows, ids, elapsed = run_probe(
        args.ckpt,
        args.probe,
        args.max_positions,
        args.batch_size,
        args.device,
        args.selfplay_dir,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    manifest = {
        "schema": "activation_probe_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "checkpoint": os.path.abspath(args.ckpt).replace("\\", "/"),
        "checkpoint_sha256": _sha256(args.ckpt),
        "probes": args.probe,
        "max_positions_per_probe": args.max_positions,
        "batch_size": args.batch_size,
        "device": args.device,
        "probe_list_hash": probe_list_hash(ids),
        "n_probe_positions": len(ids),
        "n_layer_rows": len(rows),
        "activation_collection_mode": "frozen_probe_set_compact_summaries",
        "activation_logging_overhead_s": round(elapsed, 3),
        "notes": "Compact summaries only; no full tensors. Production settings.json "
        "diagnostics.log_activations remains false; this is an explicit read-only probe.",
    }
    mpath = args.manifest_out or (os.path.splitext(args.out)[0] + "_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(
        f"[activation_probe] {len(rows)} layer rows over {len(ids)} positions in {elapsed:.1f}s -> {args.out}"
    )
    return 0


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
