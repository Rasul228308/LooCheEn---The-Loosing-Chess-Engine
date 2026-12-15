#!/usr/bin/env python3
"""Full5-lite supervisor/worker (APPROVE TRAIN full5-lite B).

Pool: 9,726,887 top-stratum v2 rows + 3,242,296 seeded replay rows =
12,969,183 rows. One seed-235 permutation of the 25,330 full 512-row chunks is
cut into the first 25,000 chunks -> 10 segments x 2,500 chunks x 512 rows /
batch 256 = 5,000 steps per segment, 50,000 global steps. Block shuffle is
restarted inside each segment only (seeds below). Base: full4 + sidecar.

Boundaries are atomic: model checkpoint (atomic replace), resume sidecar
(atomic replace), then a manifest with sha256s. A segment is only "complete"
when its manifest verifies; a killed worker therefore resumes at the last
verified boundary. PAUSE file is checked between segments. Exit codes: 0 ok /
paused, 1 failed, 2 precondition, 6 gate, 7 probe abort, 10 tripwire.

All numbers: docs/NUMERICAL_DECISIONS.md (full5-lite). No promotion.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PREP = REPO / "datasets/human_antichess_preflight/prepared"
TOP_MONTHS = ("2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06")
TOP_SHARDS = tuple(
    str(PREP / f"top_stratum_v2_{m}_casefold/train_shards_u8") for m in TOP_MONTHS
)
REPLAY_SHARDS = tuple(
    str(PREP / f"monthly_p1_{m}_optionB/train_shards_u8") for m in TOP_MONTHS
)
TOP_ROWS = 9_726_887
REPLAY_ROWS = 3_242_296
POOL_ROWS = TOP_ROWS + REPLAY_ROWS
CHUNK_ROWS = 512
SEGMENTS = 10
CHUNKS_PER_SEGMENT = 2_500
STEPS_PER_SEGMENT = 5_000
TOTAL_STEPS = SEGMENTS * STEPS_PER_SEGMENT
PLAN_SEED = 235
REPLAY_SEED = 235
LR_START_STEP = 35_000
LR_END_STEP = 50_000
LR_MIN_FACTOR = 0.1

RUN_DIR = REPO / "diagnostics/human_only_run/full_run5"
STATUS = RUN_DIR / "full5_status.txt"
PAUSE = RUN_DIR / "PAUSE"
SPEC = RUN_DIR / "full5_run_spec.json"
REPLAY_INDEX = RUN_DIR / "full5_replay_index.npy"
KING_INDEX = RUN_DIR / "full5_king_indices.npy"
PROBES = RUN_DIR / "full5_probes.jsonl"
ENTRY_PROBE = RUN_DIR / "full5_entry_probe.json"
ETA = RUN_DIR / "full5_eta.json"
RATE_1K = RUN_DIR / "full5_rate_1k.json"

DEFAULT_ARCH = {
    "num_residual_blocks": 8,
    "conv_channels": 128,
    "se_channels": 16,
    "policy_channels": 32,
    "value_fc_size": 64,
    "moves_left_fc_size": 64,
}
BASE = REPO / "model_data/full4_iter1.pth.tar"
# Defaults are derived at _prepare time when omitted; never pin a stale sha
# or an entry-CE constant from a previous base model here.
BASE_SHA = None
SIDECAR = REPO / "model_data/full4_iter1.pth.tar.resume.pt"
SIDECAR_SHA = None
SIDECAR_STEPS = None
PROBE_SHARDS = str(PREP / "monthly_p1_2026-10_optionB/validation_shards_u8")
EXPECTED_ENTRY_CE = None
PROBE_ROWS = 20_000
PROBE_SEED = 235
KING_ROWS = 3_553
REPLAY_TOTAL = 31_088_162
# Throughput gate is measured on local optimizer steps 1,000..5,000 of segment 1
# (= global 6,000..10,000).
SPEED_GATE_SEGMENT = 1
SPEED_MIN_STEPS_S = 8.0
SPEED_WINDOW_START = 1_000
SPEED_WINDOW_END = 5_000


def _apply_overrides() -> None:
    """Smoke-only constant overrides (env JSON path). Production leaves it unset."""
    raw = os.environ.get("FULL5_OVERRIDES")
    if not raw:
        return
    data = json.loads(Path(raw).read_text())
    g = globals()
    for key, value in data.items():
        if key not in g:
            raise SystemExit(f"[overrides] unknown constant {key}")
        if key in ("TOP_SHARDS", "REPLAY_SHARDS", "TOP_MONTHS"):
            value = tuple(value)
        elif key in ("RUN_DIR", "BASE", "SIDECAR"):
            value = Path(value)
        g[key] = value
    g["POOL_ROWS"] = int(g["TOP_ROWS"]) + int(g["REPLAY_ROWS"])
    g["TOTAL_STEPS"] = int(g["SEGMENTS"]) * int(g["STEPS_PER_SEGMENT"])
    if "RUN_DIR" in data:
        g["STATUS"] = RUN_DIR / "full5_status.txt"
        g["PAUSE"] = RUN_DIR / "PAUSE"
        g["SPEC"] = RUN_DIR / "full5_run_spec.json"
        g["REPLAY_INDEX"] = RUN_DIR / "full5_replay_index.npy"
        g["KING_INDEX"] = RUN_DIR / "full5_king_indices.npy"
        g["PROBES"] = RUN_DIR / "full5_probes.jsonl"
        g["ENTRY_PROBE"] = RUN_DIR / "full5_entry_probe.json"
        g["ETA"] = RUN_DIR / "full5_eta.json"
        g["RATE_1K"] = RUN_DIR / "full5_rate_1k.json"
    print(f"[overrides] applied {sorted(data)} (smoke only)", flush=True)


_apply_overrides()

# SFV pilot knobs (defaults preserve the full5 behaviour).
RUN_PREFIX = os.environ.get("SFV_PREFIX", "full5_seg")
VALUE_SCALE = float(os.environ.get("SFV_VALUE_SCALE", "1.0"))
PER_GAME_VALUE = os.environ.get("SFV_PER_GAME", "0") == "1"
ALLOW_ORACLE = os.environ.get("SFV_ALLOW_ORACLE", "0") == "1"
POLICY_SCALE = float(os.environ.get("SFV_POLICY_SCALE", "1.0"))
KL_TEACHER = os.environ.get("SFV_KL_TEACHER", "") or None
KL_WEIGHT = float(os.environ.get("SFV_KL_WEIGHT", "0.0"))
# Segment probe abort margin. Default 0.01 keeps the full5 behaviour; the v4w
# loop sets 0.05 (F2) so a probe drift of up to +0.05 only warns.
PROBE_ABORT_DELTA = float(os.environ.get("FULL5_PROBE_ABORT_DELTA", "0.01"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _mem() -> dict:
    out = {}
    try:
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("Rss", "Pss"):
                out[key.lower() + "_mb"] = round(int(rest.split()[0]) / 1024, 1)
    except OSError:
        pass
    return out


def _majflt() -> int:
    fields = Path("/proc/self/stat").read_text().split()
    return int(fields[11])


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def parse_args(argv):
    p = argparse.ArgumentParser(description="Full5-lite supervisor")
    p.add_argument("--base", default=str(BASE))
    p.add_argument("--base-sha", default=BASE_SHA)
    p.add_argument("--sidecar", default=str(SIDECAR))
    p.add_argument("--sidecar-sha", default=SIDECAR_SHA)
    p.add_argument("--sidecar-steps", type=int, default=SIDECAR_STEPS)
    p.add_argument("--expected-entry-ce", type=float, default=EXPECTED_ENTRY_CE)
    p.add_argument("--run-dir", default=str(RUN_DIR))
    p.add_argument("--disk-floor-gb", type=float, default=25.0)
    p.add_argument("--max-resumes", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--segment", type=int, default=-1, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _top_dirs():
    return [str(Path(p).resolve()) for p in TOP_SHARDS]


def _replay_dirs():
    return [str(Path(p).resolve()) for p in REPLAY_SHARDS]


def _config(segment):
    from beta_chess.human_run_config import HumanRunConfig
    from beta_chess.mixed_pool import plan_segment_spans

    plan = plan_segment_spans(
        POOL_ROWS,
        chunk_rows=CHUNK_ROWS,
        segments=SEGMENTS,
        chunks_per_segment=CHUNKS_PER_SEGMENT,
        seed=PLAN_SEED,
        top_rows=TOP_ROWS,
    )
    speed_gate = segment == SPEED_GATE_SEGMENT
    return HumanRunConfig(
        num_workers=2,
        mp_start_method="spawn",
        legal_mass_lambda=1.0,
        top_mover_multiplier=1.0,
        max_steps=STEPS_PER_SEGMENT,
        checkpoint_prefix=f"{RUN_PREFIX}{segment:02d}",
        value_weight_scale=VALUE_SCALE,
        policy_weight_scale=POLICY_SCALE,
        policy_kl_teacher=KL_TEACHER,
        policy_kl_weight=KL_WEIGHT,
        per_game_value_weighting=PER_GAME_VALUE,
        forbidden_sources=("book", "solved") if ALLOW_ORACLE else ("book", "solved", "oracle"),
        milestone_steps=(),
        passes=1,
        no_validation=True,
        save_last=True,
        train_fraction=1.0,
        checkpoint_every_n_steps=0,
        probe_shard_dir=None,
        probe_every_steps=0,
        warmup_steps=0,
        segment_chunk_spans=tuple(tuple(s) for s in plan[segment]),
        shuffle_seed=PLAN_SEED + segment,
        rng_seed=PLAN_SEED + segment,
        global_step_offset=segment * STEPS_PER_SEGMENT,
        lr_decay_start_step=LR_START_STEP,
        lr_decay_end_step=LR_END_STEP,
        lr_decay_min_factor=LR_MIN_FACTOR,
        throughput_mark_step=min(1_000, STEPS_PER_SEGMENT),
        throughput_out="",
        min_steps_per_s=SPEED_MIN_STEPS_S if speed_gate else 0.0,
        min_steps_per_s_start=SPEED_WINDOW_START if speed_gate else 0,
        min_steps_per_s_end=SPEED_WINDOW_END if speed_gate else 0,
    )


def _load_mixture(run_dir: Path):
    import numpy as np

    from beta_chess.mixed_pool import open_replay_mixture

    idx = np.load(run_dir / REPLAY_INDEX.name)
    ds = open_replay_mixture(
        _top_dirs(),
        _replay_dirs(),
        replay_index=idx,
        top_mover_multiplier=1.0,
    )
    if len(ds) != POOL_ROWS:
        raise RuntimeError(f"mixture rows {len(ds)} != {POOL_ROWS}")
    return ds


def _probe_loader(shard_dir, rows, seed, batch_size=2048):
    from torch.utils.data import DataLoader, Subset

    from beta_chess.data_loader import collate_sparse_batch
    from beta_chess.human_shards import open_pool_dataset
    from beta_chess.trainer import build_probe_indices

    ds = open_pool_dataset([str(shard_dir)])
    idx = build_probe_indices(str(shard_dir), rows, seed)
    return DataLoader(
        Subset(ds, idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_sparse_batch,
    ), idx


def _king_indices(shard_dir, path: Path):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from beta_chess.data_loader import collate_sparse_batch
    from beta_chess.human_shards import open_pool_dataset

    if path.exists():
        idx = np.load(path)
        if idx.size != KING_ROWS:
            raise RuntimeError(f"king index size {idx.size} != {KING_ROWS}")
        return idx
    ds = open_pool_dataset([str(shard_dir)])
    loader = DataLoader(ds, batch_size=2048, shuffle=False, num_workers=0,
                        collate_fn=collate_sparse_batch)
    out = []
    offset = 0
    with torch.inference_mode():
        for data in loader:
            state = data[0]
            played = data[1][data[3][:-1]]
            n = int(state.shape[0])
            from_sq = (played // 73).long()
            plane = played % 73
            candidate = (plane >= 56) & (plane <= 58)
            rows = torch.arange(n)
            from_row, from_col = from_sq // 8, from_sq % 8
            white = state[:, 12, 0, 0] > 0.5
            pawn = torch.where(
                white, state[rows, 5, from_row, from_col],
                state[rows, 11, from_row, from_col],
            )
            mask = (candidate & (pawn > 0.5)).numpy()
            out.append(np.flatnonzero(mask) + offset)
            offset += n
    idx = np.sort(np.concatenate(out)).astype(np.int64)
    if idx.size != KING_ROWS:
        raise RuntimeError(f"king rows {idx.size} != {KING_ROWS}")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, idx)
    os.replace(tmp, path)
    return idx


def _king_metrics(net, shard_dir, idx_path, device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset

    from beta_chess.data_loader import collate_sparse_batch
    from beta_chess.human_shards import open_pool_dataset
    from beta_chess.metrics import policy_row_metrics

    idx = np.load(idx_path)
    if idx.size == 0:
        return {"king_rows": 0, "king_decision_rows": 0,
                "king_top1": float("nan"), "king_mean_p": float("nan")}
    ds = open_pool_dataset([str(shard_dir)])
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=2048, shuffle=False,
                        num_workers=0, collate_fn=collate_sparse_batch)
    ranks, ces, counts = [], [], []
    was_training = net.training
    net.eval()
    with torch.inference_mode():
        for data in loader:
            state = data[0].to(device).float()
            logp, _, _ = net(state)
            starts = data[3][:-1]
            played = data[1][starts]
            m = policy_row_metrics(logp, played, data[12], data[13], ks=(1,))
            ranks.append(np.asarray(m["rank"]))
            ces.append(np.asarray(m["ce_masked"], dtype=np.float64))
            counts.append(np.asarray(m["legal_count"]))
    if was_training:
        net.train()
    rank = np.concatenate(ranks)
    ce = np.concatenate(ces)
    dec = np.concatenate(counts) > 1
    return {
        "king_rows": int(rank.size),
        "king_decision_rows": int(dec.sum()),
        "king_top1": float((rank[dec] <= 1).mean()),
        "king_mean_p": float(np.exp(-ce[dec]).mean()),
    }


def _boundary_paths(run_dir: Path, segment: int):
    model = run_dir / "model_data" / f"{RUN_PREFIX}{segment:02d}_iter1.pth.tar"
    side = Path(str(model) + ".resume.pt")
    manifest = run_dir / f"{RUN_PREFIX}{segment:02d}_boundary.json"
    return model, side, manifest


def _boundary_ok(run_dir: Path, segment: int) -> bool:
    model, side, manifest = _boundary_paths(run_dir, segment)
    if not (model.exists() and side.exists() and manifest.exists()):
        return False
    try:
        rec = json.loads(manifest.read_text())
        return (
            int(rec["segment"]) == segment
            and int(rec["global_step_end"]) == (segment + 1) * STEPS_PER_SEGMENT
            and rec["model_sha256"] == _sha256(model)
            and rec["sidecar_sha256"] == _sha256(side)
        )
    except (KeyError, ValueError, json.JSONDecodeError):
        return False


def _prev_boundary(run_dir: Path, segment: int):
    if segment == 0:
        return Path(BASE), Path(SIDECAR)
    model, side, manifest = _boundary_paths(run_dir, segment - 1)
    if not _boundary_ok(run_dir, segment - 1):
        raise RuntimeError(f"segment {segment - 1} boundary not verified")
    return model, side


def _worker(args) -> int:
    import torch

    from beta_chess.checkpoint import load_model_checkpoint
    from beta_chess.memory_guard import MemoryWatchdog, estimate_peak_gb, preflight_check
    from beta_chess.model import ChessNet
    from beta_chess.trainer import DEVICE, evaluate_policy_probe, train
    from config import load_config

    segment = int(args.segment)
    run_dir = Path(args.run_dir).resolve()
    hr = _config(segment)
    if segment == 0:
        hr.throughput_out = str(run_dir / RATE_1K.name)
    cfg = load_config()
    for key, value in DEFAULT_ARCH.items():
        setattr(cfg.training, key, value)
    cfg.training.num_epochs = 1
    cfg.training.batch_size = 256
    cfg.training.learning_rate = 3e-4
    cfg.training.max_train_positions_auto = False
    cfg.training.max_train_positions = POOL_ROWS
    cfg.runtime.max_train_positions = POOL_ROWS
    cfg.runtime.force_num_workers = hr.num_workers
    cfg.human_run = hr

    prev_model, prev_side = _prev_boundary(run_dir, segment)
    hr.init_optimizer_sidecar = str(prev_side)
    if segment > 0:
        prev = torch.load(prev_side, map_location="cpu", weights_only=False)
        if int(prev.get("optimizer_steps") or -1) != STEPS_PER_SEGMENT:
            print(f"[full5] bad sidecar optimizer_steps={prev.get('optimizer_steps')}", flush=True)
            return 6

    preflight_check(estimate_peak_gb(batch_size=256, num_workers=hr.num_workers),
                    fraction=hr.preflight_mem_fraction, label=f"full5_seg{segment:02d}")
    ds = _load_mixture(run_dir)
    print(f"[full5] segment={segment} pid={os.getpid()} pool_rows={len(ds)} "
          f"sources={ds.source_histogram()} mem={_mem()}", flush=True)

    net = ChessNet(input_channels=16, **DEFAULT_ARCH)
    if not load_model_checkpoint(net, str(prev_model), strict=True):
        print(f"[full5] cannot load {prev_model}", flush=True)
        return 4
    net.to(DEVICE)

    if segment == 0:
        loader, idx = _probe_loader(PROBE_SHARDS, PROBE_ROWS, PROBE_SEED)
        entry_ce = evaluate_policy_probe(net, loader, DEVICE)
        del loader
        expected_entry = (
            None if args.expected_entry_ce is None
            else float(args.expected_entry_ce)
        )
        if expected_entry is not None:
            delta = abs(entry_ce - expected_entry)
            if delta > 0.003:
                print(f"[full5] WARN entry probe {entry_ce:.6f} vs "
                      f"{expected_entry:.6f} (delta {delta:.6f} > 0.003); "
                      "continuing", flush=True)
        _atomic_json(run_dir / ENTRY_PROBE.name, {
            "entry_ce": float(entry_ce), "rows": len(idx),
            "seed": PROBE_SEED, "shard": PROBE_SHARDS,
            "expected": expected_entry, "at": _now(),
        })
        print(f"[full5] entry probe ce={entry_ce:.6f} rows={len(idx)}", flush=True)

    watchdog = MemoryWatchdog(floor_gb=hr.watchdog_mem_floor_gb, on_breach=print)
    watchdog.start()
    flt0 = _majflt()
    t0 = time.perf_counter()
    try:
        path, metrics = train(net, ds, 0, cfg)
    except RuntimeError as exc:
        if "throughput" in str(exc):
            print(f"[full5] ABORT speed gate: {exc}", flush=True)
            return 6
        raise
    finally:
        watchdog.stop()
    wall = time.perf_counter() - t0
    flt = _majflt() - flt0
    print(f"[full5] segment={segment} trained wall={wall:.1f}s "
          f"steps_s={STEPS_PER_SEGMENT / max(1e-9, wall):.3f} "
          f"grad_skips={int((metrics or {}).get('grad_skips', 0) or 0)} "
          f"majflt={flt} majflt_s={flt / max(1e-9, wall):.2f}", flush=True)
    _gsf = float((metrics or {}).get("grad_skip_frac", 0.0) or 0.0)
    if _gsf > 0.05:
        print(f"[full5] WARN segment={segment} grad_skip_frac={_gsf:.4f} "
              f"({int((metrics or {}).get('grad_skips', 0) or 0)}/"
              f"{STEPS_PER_SEGMENT}) > 0.05", flush=True)
    if path is None:
        print("[full5] train() returned no checkpoint", flush=True)
        return 4
    model_path, side_path, manifest_path = _boundary_paths(run_dir, segment)
    if Path(path).resolve() != model_path.resolve():
        print(f"[full5] unexpected checkpoint {path}", flush=True)
        return 4
    side_meta = torch.load(side_path, map_location="cpu", weights_only=False)
    if int(side_meta.get("optimizer_steps") or -1) != STEPS_PER_SEGMENT:
        print(f"[full5] boundary sidecar steps={side_meta.get('optimizer_steps')} "
              f"!= {STEPS_PER_SEGMENT}", flush=True)
        return 6

    # Boundary probes (log-only except the pre-registered probe abort).
    probe_ce = float("nan")
    if segment >= 0:
        loader, idx = _probe_loader(PROBE_SHARDS, PROBE_ROWS, PROBE_SEED)
        probe_ce = evaluate_policy_probe(net, loader, DEVICE)
        del loader
        print(f"[full5] segment={segment} probe_ce={probe_ce:.6f}", flush=True)
    king_idx_path = run_dir / KING_INDEX.name
    _king_indices(PROBE_SHARDS, king_idx_path)
    king = _king_metrics(net, PROBE_SHARDS, king_idx_path, DEVICE)
    print(f"[full5] segment={segment} king_rows={king['king_rows']} "
          f"king_top1={king['king_top1']:.6f} king_p={king['king_mean_p']:.6f}",
          flush=True)

    entry = {}
    entry_path = run_dir / ENTRY_PROBE.name
    if entry_path.exists():
        entry = json.loads(entry_path.read_text())
    baseline = float(entry.get("entry_ce", probe_ce))
    with open(run_dir / PROBES.name, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "segment": segment,
            "global_step_end": (segment + 1) * STEPS_PER_SEGMENT,
            "probe_ce": probe_ce,
            "baseline_ce": baseline,
            "at": _now(),
        }) + "\n")
    streak = 0
    for line in (run_dir / PROBES.name).read_text().splitlines():
        rec = json.loads(line)
        if int(rec["global_step_end"]) > 5_000 and float(rec["probe_ce"]) > float(rec["baseline_ce"]):
            streak += 1
        else:
            streak = 0
    if probe_ce > baseline + PROBE_ABORT_DELTA:
        print(f"[full5] ABORT: probe {probe_ce:.6f} above baseline {baseline:.6f} "
              f"by more than {PROBE_ABORT_DELTA:.6f}", flush=True)
        return 7
    if probe_ce > baseline:
        print(f"[full5] WARN probe {probe_ce:.6f} above baseline "
              f"{baseline:.6f} by {probe_ce - baseline:.6f} "
              f"(within {PROBE_ABORT_DELTA:.6f})", flush=True)

    model_sha = _sha256(model_path)
    side_sha = _sha256(side_path)
    _atomic_json(manifest_path, {
        "segment": segment,
        "global_step_start": segment * STEPS_PER_SEGMENT,
        "global_step_end": (segment + 1) * STEPS_PER_SEGMENT,
        "optimizer_steps": STEPS_PER_SEGMENT,
        "model": str(model_path.relative_to(run_dir)),
        "model_sha256": model_sha,
        "sidecar": str(side_path.relative_to(run_dir)),
        "sidecar_sha256": side_sha,
        "seeds": {
            "plan": PLAN_SEED,
            "shuffle": PLAN_SEED + segment,
            "rng": PLAN_SEED + segment,
            "replay": REPLAY_SEED,
        },
        "probe_ce": probe_ce,
        "king": king,
        "timing": {
            "wall_s": round(wall, 3),
            "steps_s": round(STEPS_PER_SEGMENT / max(1e-9, wall), 3),
            "major_faults": int(flt),
            "major_faults_s": round(flt / max(1e-9, wall), 3),
        },
        "metrics": {k: v for k, v in (metrics or {}).items()
                    if isinstance(v, (int, float, str, bool)) or v is None},
        "created_at": _now(),
    })
    print(f"[full5] boundary segment={segment} model_sha={model_sha[:12]} "
          f"side_sha={side_sha[:12]}", flush=True)
    return 0


def _prepare(args) -> int:
    import numpy as np

    from beta_chess.checkpoint import verify_checkpoint_sha256
    from beta_chess.human_shards import HumanPoolDataset
    from beta_chess.mixed_pool import build_replay_index, plan_segment_spans

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "model_data").mkdir(parents=True, exist_ok=True)
    base = Path(args.base).resolve()
    sidecar = Path(args.sidecar).resolve()
    if not base.exists():
        print(f"[full5] base missing: {base}", flush=True)
        return 2
    if args.base_sha is None:
        args.base_sha = _sha256(base)
    if not sidecar.exists():
        print(f"[full5] sidecar missing: {sidecar}", flush=True)
        return 2
    if args.sidecar_sha is None:
        args.sidecar_sha = _sha256(sidecar)
    if not verify_checkpoint_sha256(base, args.base_sha, tag="full5 base"):
        return 2
    if _sha256(sidecar) != args.sidecar_sha:
        print("[full5] sidecar sha mismatch", flush=True)
        return 2
    import torch

    meta = torch.load(sidecar, map_location="cpu", weights_only=False)
    _steps = meta.get("optimizer_steps")
    if args.sidecar_steps is None:
        args.sidecar_steps = _steps
    if int(-1 if _steps is None else _steps) != int(args.sidecar_steps):
        print(f"[full5] sidecar steps {_steps} != {args.sidecar_steps}", flush=True)
        return 2
    disk_paths = [REPO]
    if Path("/mnt/c").is_dir():
        disk_paths.append(Path("/mnt/c"))
    free = {str(p): shutil.disk_usage(p).free / 1e9 for p in disk_paths}
    print("[full5] base/sidecar verified; " + " ".join(
        f"free[{p}]={v:.1f} GB" for p, v in free.items()), flush=True)
    if min(free.values()) < args.disk_floor_gb:
        print(f"[full5] disk floor {min(free.values()):.1f} "
              f"< {args.disk_floor_gb}", flush=True)
        return 2

    top_rows = int(len(HumanPoolDataset(_top_dirs())))
    replay_total = int(len(HumanPoolDataset(_replay_dirs())))
    if top_rows != TOP_ROWS or replay_total != REPLAY_TOTAL:
        print(f"[full5] pool rows top={top_rows} replay_total={replay_total}", flush=True)
        return 2
    if not (run_dir / REPLAY_INDEX.name).exists():
        idx = build_replay_index(_replay_dirs(), rows=REPLAY_ROWS, seed=REPLAY_SEED)
        tmp = run_dir / (REPLAY_INDEX.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, idx)
        os.replace(tmp, run_dir / REPLAY_INDEX.name)
    idx = np.load(run_dir / REPLAY_INDEX.name)
    if idx.size != REPLAY_ROWS or int(idx.max()) >= replay_total or np.any(np.diff(idx) <= 0):
        print("[full5] replay index invalid", flush=True)
        return 2

    plan = plan_segment_spans(POOL_ROWS, chunk_rows=CHUNK_ROWS, segments=SEGMENTS,
                              chunks_per_segment=CHUNKS_PER_SEGMENT, seed=PLAN_SEED,
                              top_rows=TOP_ROWS)
    flat = [span for segment in plan for span in segment]
    need_chunks = SEGMENTS * CHUNKS_PER_SEGMENT
    if len(flat) != need_chunks or len(set(flat)) != need_chunks:
        print("[full5] plan chunk coverage invalid", flush=True)
        return 2
    if sum(hi - lo for lo, hi in flat) != need_chunks * CHUNK_ROWS:
        print("[full5] plan row count invalid", flush=True)
        return 2

    spec = {
        "pool_rows": POOL_ROWS,
        "top_rows": TOP_ROWS,
        "replay_rows": REPLAY_ROWS,
        "replay_total_rows": replay_total,
        "top_shards": _top_dirs(),
        "replay_shards": _replay_dirs(),
        "replay_seed": REPLAY_SEED,
        "plan_seed": PLAN_SEED,
        "chunk_rows": CHUNK_ROWS,
        "segments": SEGMENTS,
        "chunks_per_segment": CHUNKS_PER_SEGMENT,
        "steps_per_segment": STEPS_PER_SEGMENT,
        "total_steps": TOTAL_STEPS,
        "lr": {"schedule": "constant_then_linear_decay",
               "start_step": LR_START_STEP, "end_step": LR_END_STEP,
               "base_lr": 3e-4, "final_lr": 3e-5, "min_factor": LR_MIN_FACTOR},
        "base_checkpoint": str(base),
        "base_sha256": args.base_sha,
        "optimizer_sidecar": str(sidecar),
        "optimizer_sidecar_sha256": args.sidecar_sha,
        "probe": {"shard": PROBE_SHARDS, "rows": PROBE_ROWS, "seed": PROBE_SEED,
                  "expected_entry_ce": args.expected_entry_ce},
        "king_rows": KING_ROWS,
        "replay_index_sha256": _sha256(run_dir / REPLAY_INDEX.name),
        "plan_sha256": hashlib.sha256(
            json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "created_at": _now(),
    }
    _atomic_json(run_dir / SPEC.name, spec)
    print(f"[full5] spec ready: segments={SEGMENTS} steps={TOTAL_STEPS} "
          f"plan_chunks={need_chunks} replay_index={idx.size}", flush=True)
    print(f"[full5] EFFECTIVE LIMITS: probe_abort_delta={PROBE_ABORT_DELTA:.6f} "
          f"speed_min_steps_s={SPEED_MIN_STEPS_S:.2f} value_scale={VALUE_SCALE} "
          f"policy_scale={POLICY_SCALE} kl_weight={KL_WEIGHT} "
          f"kl_teacher={KL_TEACHER} per_game_value={PER_GAME_VALUE} "
          f"allow_oracle={ALLOW_ORACLE}", flush=True)
    return 0


def _dry_run(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    ds = _load_mixture(run_dir)
    print(f"[dry] rows={len(ds)} top={ds.n_top} replay={ds.replay_rows} "
          f"chunks={len(ds.chunk_spans(CHUNK_ROWS))} mem={_mem()}", flush=True)
    from torch.utils.data import DataLoader, Subset

    from beta_chess.data_loader import collate_sparse_batch

    loader = DataLoader(Subset(ds, list(range(256))), batch_size=256, shuffle=False,
                        num_workers=0, collate_fn=collate_sparse_batch)
    batch = next(iter(loader))
    print(f"[dry] first batch fields={len(batch)} rows={int(batch[0].shape[0])} "
          f"mem={_mem()}", flush=True)
    probe, _ = _probe_loader(PROBE_SHARDS, PROBE_ROWS, PROBE_SEED)
    print(f"[dry] probe batches={len(probe)} mem={_mem()}", flush=True)
    return 0


def main(argv) -> int:
    args = parse_args(argv)
    if args.worker:
        return _worker(args)
    rc = _prepare(args)
    if rc != 0:
        return rc
    if args.dry_run:
        return _dry_run(args)

    run_dir = Path(args.run_dir).resolve()
    pause = run_dir / PAUSE.name
    status = run_dir / STATUS.name
    log_path = run_dir / "v4_supervisor.log" if STATUS.name.startswith("v4_") else run_dir / "full5_supervisor.log"

    from beta_chess.segmented_run import supervise_segments

    def run_segment(segment: int) -> int:
        entry = os.environ.get("FULL5_DRIVER_ENTRY") or str(Path(__file__).resolve())
        cmd = [sys.executable, entry,
               "--worker", "--segment", str(segment),
               "--run-dir", str(run_dir),
               "--expected-entry-ce", str(args.expected_entry_ce)]
        print(f"[full5] spawn segment {segment}", flush=True)
        with open(run_dir / f"full5_worker_seg{segment:02d}.log", "ab") as fh:
            rc = int(subprocess.call(cmd, cwd=str(run_dir), stdout=fh, stderr=fh))
        return rc

    status_text, resumes = supervise_segments(
        range(SEGMENTS),
        run_segment=run_segment,
        is_complete=lambda k: _boundary_ok(run_dir, k),
        pause_path=pause,
        max_resumes=args.max_resumes,
    )
    # ETA: prefer the 1,000-step mark from segment 0, else segment 0 timing.
    rate_rec = run_dir / RATE_1K.name
    timing = run_dir / f"{RUN_PREFIX}00_boundary.json"
    rate, done, source = None, 0, None
    if rate_rec.exists():
        rec = json.loads(rate_rec.read_text())
        rate, done, source = float(rec["steps_s"]), int(rec["global_step"]), "rate_1k"
    elif timing.exists():
        rec = json.loads(timing.read_text())
        rate, done, source = float(rec["timing"]["steps_s"]), STEPS_PER_SEGMENT, "segment0_boundary"
    if rate:
        remaining = TOTAL_STEPS - done
        _atomic_json(run_dir / ETA.name, {
            "measured_steps_s": rate,
            "measured_through_step": done,
            "source": source,
            "remaining_steps": remaining,
            "eta_seconds": remaining / max(1e-9, rate),
            "eta_hours": remaining / max(1e-9, rate) / 3600.0,
            "at": _now(),
        })
    status.write_text(f"full5: {status_text} resumes={resumes}\n")
    print(f"[full5] {status_text} resumes={resumes} log={log_path}", flush=True)
    return 0 if status_text in ("COMPLETE", "PAUSED") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
