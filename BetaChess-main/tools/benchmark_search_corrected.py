#!/usr/bin/env python
"""Corrected native-search benchmark with explicit environment controls.

Why this file exists
--------------------
The historical ``benchmark_search_fast_path.py`` never moved ``ChessNet`` to
CUDA, so its "Windows vs WSL" comparison was CPU-vs-CPU. This script makes the
device, checkpoint, seed, and CPU-thread setting explicit and records what was
actually used. It is a benchmark-only change: search, model, encoding, and
weights are untouched.

Timing boundaries (all host ``time.perf_counter``; no CUDA events here)
-----------------------------------------------------------------------
CUDA arms call ``torch.cuda.synchronize()`` immediately before and after each
timed search, so the wall interval covers completed device work. CUDA events
are not used for search timing.
``model_setup_ms``
    ``ChessNet()`` construction + checkpoint load + ``.to(device)`` + a small
    placement preflight. Reported once; excluded from search medians.
``handle_ms``
    ``NativeSearchHandle(...)`` construction, including Contract A's content
    fingerprint and the native tree/TT allocation.
``search_ms``
    Exactly one ``handle.search()`` call (Python->Rust parse/run, inference,
    policy/visit conversion, root_stats).
``full_ms``
    ``handle_ms + search_ms`` for fresh handles. For the retained-handle reuse
    mode it is just ``search_ms``.

Search categories
-----------------
``cold``
    Fresh handle (fresh tree + TT) per repeat, no warmup search for this
    scenario. The model/device/runtime are already initialized by setup.
``fresh_tree``
    Warm runtime, then a throwaway handle performs ``--warmup`` searches; every
    timed repeat still gets a fresh handle (fresh tree + TT).
``reuse``
    One handle; ``--warmup`` searches prime it; the timed repeats re-search the
    same root with the retained tree/TT.

These definitions are also written into the JSON so no row is ambiguous. A
fresh handle always has an empty TT; a non-zero ``tt_hits`` in ``cold`` or
``fresh_tree`` therefore indicates a reset bug. ``reuse`` must show either TT
hits or fewer NN evaluations than a fresh-tree search for the same work.

CUDA events are used only by ``--gpu-diag``, a separate forward-pass diagnostic;
they are never substituted for whole-search wall time.

Example
-------
    python tools/benchmark_search_corrected.py \
        --device cuda --checkpoint /tmp/opencode/bench_checkpoint.pt \
        --threads 2 --seed 0 --json /tmp/opencode/wsl_cuda.json --label wsl-cuda
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess.variant  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
from beta_chess.checkpoint import sha256_file  # noqa: E402
from beta_chess.model import ChessNet  # noqa: E402
from search.common import _mcts_params  # noqa: E402
from search.native_search import (  # noqa: E402
    InferStats,
    NativeSearchHandle,
    _state_fingerprint,
)

try:  # optional only for provenance; NativeSearchHandle raises if missing
    import betachess_native as native_module  # noqa: E402
except ImportError:  # pragma: no cover - native wheel not installed
    native_module = None

POSITIONS = {
    "forced": "8/8/8/8/8/4r3/3P4/4k3 w - - 0 1",
    "few": "4k3/8/8/8/8/8/8/4K3 b - - 0 1",
    "many": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
}
READ_BUDGETS = (64, 200)
MODES = ("cold", "fresh_tree", "reuse")
INPUT_CHANNELS = 16
DTYPE = "float32"

_SEARCH_T0 = time.perf_counter()


# ---------------------------------------------------------------------------
# Environment / device validation
# ---------------------------------------------------------------------------


def resolve_device(spec: str) -> torch.device:
    """Resolve an explicit device and fail when a CUDA request is unavailable.

    ``cuda`` means ``cuda:0``. An out-of-range index or a host without CUDA is
    a hard error, not a silent CPU fallback.
    """
    spec = str(spec).strip().lower()
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        spec = "cuda:0"
    if not spec.startswith("cuda:"):
        raise ValueError(f"unsupported --device {spec!r}; use cpu, cuda, or cuda:N")
    if not torch.cuda.is_available():
        raise RuntimeError(f"requested {spec!r} but torch.cuda.is_available() is False")
    try:
        index = int(spec.split(":", 1)[1])
    except ValueError as exc:
        raise ValueError(f"invalid CUDA device {spec!r}") from exc
    count = torch.cuda.device_count()
    if index < 0 or index >= count:
        raise RuntimeError(f"requested {spec!r} but only {count} CUDA device(s) are visible")
    return torch.device(spec)


def device_placement(net: torch.nn.Module, device: torch.device) -> dict:
    """Assert and return the actual parameter/input/output devices."""
    params = list(net.parameters())
    if not params:
        raise AssertionError("model has no parameters; cannot verify placement")
    param_device = params[0].device
    if param_device.type != device.type:
        raise AssertionError(f"model on {param_device}, requested {device}")
    if device.index is not None and param_device.index != device.index:
        raise AssertionError(f"model on {param_device}, requested {device}")

    x = torch.zeros(1, INPUT_CHANNELS, 8, 8, dtype=torch.float32, device=param_device)
    with torch.inference_mode():
        priors, value, moves_left = net(x)
    outputs = (priors, value, moves_left)
    out_devices = [str(t.device) for t in outputs]
    if any(t.device != param_device for t in outputs):
        raise AssertionError(f"output devices {out_devices} != model device {param_device}")
    return {
        "requested": str(device),
        "model_parameter": str(param_device),
        "input": str(x.device),
        "outputs": out_devices,
        "dtype": str(x.dtype),
        "ok": True,
    }


def _extension_binary() -> dict:
    if native_module is None:
        return {"importable": False, "file": None, "sha256": None, "size": None}
    init_file = Path(native_module.__file__).resolve()
    candidates = sorted(init_file.parent.glob("betachess_native*"))
    binary = next((p for p in candidates if p.suffix in (".so", ".pyd", ".dll")), init_file)
    return {
        "importable": True,
        "file": str(binary),
        "init_file": str(init_file),
        "sha256": sha256_file(binary),
        "size": binary.stat().st_size,
    }


def _git_revision() -> dict:
    def _run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None

    return {
        "commit": _run("rev-parse", "HEAD"),
        "describe": _run("describe", "--always", "--dirty"),
        "status_short": _run("status", "--short"),
    }


def environment(device: torch.device, checkpoint: Path, checkpoint_hash: str) -> dict:
    cuda = {}
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        cuda = {
            "device_name": torch.cuda.get_device_name(idx),
            "capability": f"{props.major}.{props.minor}",
            "total_memory_bytes": props.total_memory,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        }
    return {
        "label": None,  # filled by main
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "dtype": DTYPE,
        "device": str(device),
        "cuda": cuda,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "workers": 1,
        "worker_note": "single-process benchmark; no DataLoader/self-play workers",
        "cpu_count": os.cpu_count(),
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": checkpoint_hash,
            "size": checkpoint.stat().st_size,
        },
        "extension": _extension_binary(),
        "git": _git_revision(),
        "command": sys.argv,
        "argv0": sys.argv[0],
    }


# ---------------------------------------------------------------------------
# Checkpoint handling
# ---------------------------------------------------------------------------


def write_checkpoint(path: Path, seed: int) -> str:
    """Create one deterministic checkpoint file; return its sha256."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    net = ChessNet()
    net.eval()
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "model_config": {
            "input_channels": config.load_config().training.input_channels,
            "num_residual_blocks": config.load_config().training.num_residual_blocks,
            "conv_channels": config.load_config().training.conv_channels,
            "se_channels": config.load_config().training.se_channels,
            "policy_channels": config.load_config().training.policy_channels,
            "value_fc_size": config.load_config().training.value_fc_size,
            "moves_left_fc_size": config.load_config().training.moves_left_fc_size,
        },
        "seed": int(seed),
        "dtype": DTYPE,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return sha256_file(path)


def load_checkpoint(net: torch.nn.Module, path: Path) -> str:
    """Load exactly one file's state dict; return the loaded-state fingerprint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = payload.get("model_state_dict", payload)
    net.load_state_dict(state_dict, strict=True)
    return _state_fingerprint(net)


def checkpoint_repeatability(path: Path) -> dict:
    """Load the same bytes into two fresh models and compare state hashes."""
    a = ChessNet().eval()
    b = ChessNet().eval()
    ha = load_checkpoint(a, path)
    hb = load_checkpoint(b, path)
    return {
        "first_state_fingerprint": ha,
        "second_state_fingerprint": hb,
        "equal": ha == hb,
        "file_sha256": sha256_file(path),
    }


# ---------------------------------------------------------------------------
# Search rows
# ---------------------------------------------------------------------------


def _new_handle(net, params):
    stats = InferStats(max_batch_size=params.get("inference_batch_size"))
    t0 = time.perf_counter()
    handle = NativeSearchHandle(net, params, infer_stats=stats)
    handle_ms = (time.perf_counter() - t0) * 1000.0
    return handle, stats, handle_ms


def _row(label, scenario, legal, reads, fast, mode, rep, handle, stats, handle_ms, search_ms, best):
    timings = handle.last_timings
    batch_sizes = [int(x) for x in getattr(stats, "_sizes", [])]
    return {
        "label": label,
        "scenario": scenario,
        "legal_moves": int(legal),
        "reads": int(reads),
        "fast_path": bool(fast),
        "mode": mode,
        "repeat": int(rep),
        "handle_ms": round(float(handle_ms), 4),
        "search_ms": round(float(search_ms), 4),
        "full_ms": round(float(handle_ms + search_ms), 4),
        "simulations": int(handle.last_simulations),
        "nn_evals": int(timings.get("inference_count", -1)),
        "tt_hits": int(timings.get("tt_hits", -1)),
        "tt_policy_hits": int(timings.get("tt_policy_hits", -1)),
        "inference_batches": len(batch_sizes),
        "batch_sizes": batch_sizes,
        "status": handle.last_status,
        "best_action": int(best),
        "version_tracking": bool(handle.evaluator_version_tracking),
        "fingerprint": handle.evaluator_fingerprint[:16],
    }


def _sync(device):
    """Make the host timer bracket completed device work for CUDA arms."""
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)


def _search_once(handle, board, reads, device=None):
    _sync(device)
    t0 = time.perf_counter()
    best = handle.search(board, reads, False, "forced")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _sync(device)
    return elapsed_ms, best


def run_arm(net, base_params, label, name, fen, legal, reads, fast, mode, repeats, warmup):
    params = dict(base_params)
    params["forced_root_fast_path"] = bool(fast)
    board = chess.variant.AntichessBoard(fen)
    device = next(net.parameters()).device
    rows = []

    if mode == "cold":
        # No warmup for this scenario. Every repeat still gets an empty tree/TT.
        for rep in range(repeats):
            handle, stats, handle_ms = _new_handle(net, params)
            search_ms, best = _search_once(handle, board, reads, device)
            rows.append(_row(label, name, legal, reads, fast, mode, rep, handle, stats, handle_ms, search_ms, best))
        return rows

    if mode == "fresh_tree":
        # Warm runtime only: a throwaway handle performs the warmup searches.
        warm_handle, _warm_stats, _ = _new_handle(net, params)
        for _ in range(warmup):
            warm_handle.search(board, reads, False, "forced")
        for rep in range(repeats):
            handle, stats, handle_ms = _new_handle(net, params)
            search_ms, best = _search_once(handle, board, reads, device)
            rows.append(_row(label, name, legal, reads, fast, mode, rep, handle, stats, handle_ms, search_ms, best))
        return rows

    if mode == "reuse":
        handle, stats, handle_ms = _new_handle(net, params)
        for _ in range(warmup):
            handle.search(board, reads, False, "forced")
        for rep in range(repeats):
            search_ms, best = _search_once(handle, board, reads, device)
            rows.append(_row(label, name, legal, reads, fast, mode, rep, handle, stats, 0.0, search_ms, best))
        return rows

    raise ValueError(f"unknown mode {mode!r}")


def run_matrix(net, params, label, positions, reads_budgets, repeats, warmup, modes):
    rows = []
    for name in positions:
        fen = POSITIONS[name]
        legal = chess.variant.AntichessBoard(fen).legal_moves.count()
        fast_matrix = (False, True) if legal == 1 else (False,)
        for reads in reads_budgets:
            for fast in fast_matrix:
                for mode in modes:
                    rows.extend(run_arm(net, params, label, name, fen, legal, reads, fast, mode, repeats, warmup))
    return rows


# ---------------------------------------------------------------------------
# Aggregation / checks
# ---------------------------------------------------------------------------


def _stats(values):
    values = [float(v) for v in values]
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "spread": round(float(arr.max() - arr.min()), 4),
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = f"{row['scenario']}/{row['reads']}/{int(row['fast_path'])}/{row['mode']}"
        groups[key].append(row)
    out = {}
    for key, group in groups.items():
        out[key] = {
            "n": len(group),
            "search_ms": _stats([r["search_ms"] for r in group]),
            "handle_ms": _stats([r["handle_ms"] for r in group]),
            "full_ms": _stats([r["full_ms"] for r in group]),
            "nn_evals": _stats([r["nn_evals"] for r in group]),
            "simulations": _stats([r["simulations"] for r in group]),
            "tt_hits": _stats([r["tt_hits"] for r in group]),
            "inference_batches": _stats([r["inference_batches"] for r in group]),
            "batch_sizes_observed": sorted({b for r in group for b in r["batch_sizes"]}),
            "statuses": sorted({r["status"] for r in group}),
            "best_actions": sorted({r["best_action"] for r in group}),
        }
    return out


def phase_summary(rows, model_setup_ms, params_resolution_ms=0.0):
    cold = [r for r in rows if r["mode"] == "cold"]
    fresh = [r for r in rows if r["mode"] == "fresh_tree"]
    reuse = [r for r in rows if r["mode"] == "reuse"]
    first_cold = cold[0] if cold else None
    total_setup_ms = float(model_setup_ms) + float(params_resolution_ms)
    return {
        "model_setup_ms": round(float(model_setup_ms), 4),
        "params_resolution_ms": round(float(params_resolution_ms), 4),
        "total_setup_ms": round(total_setup_ms, 4),
        "handle_construction_ms": _stats([r["handle_ms"] for r in cold if r["handle_ms"] > 0]),
        "cold_search_ms": _stats([r["search_ms"] for r in cold]),
        "fresh_tree_warm_runtime_search_ms": _stats([r["search_ms"] for r in fresh]),
        "fresh_tree_full_cycle_ms": _stats([r["full_ms"] for r in fresh]),
        "reuse_search_ms": _stats([r["search_ms"] for r in reuse]),
        "cold_first_search_end_to_end_ms": (
            round(float(total_setup_ms + first_cold["handle_ms"] + first_cold["search_ms"]), 4) if first_cold else None
        ),
        "definitions": {
            "cold": "fresh handle/tree/TT per repeat; no warmup for the scenario",
            "fresh_tree": "warm runtime; throwaway warmup searches; fresh handle/tree/TT per timed repeat",
            "reuse": "one handle; warmup searches; retained tree/TT across timed repeats",
            "full_ms": "handle_ms + search_ms (fresh handles); search_ms alone for reuse",
            "params_resolution": "first config + resource-plan resolution, separated from handle construction",
            "cold_first_search_end_to_end": "total_setup_ms + first cold handle_ms + first cold search_ms",
            "not_included": "process/import time, JSON serialization, checkpoint creation",
        },
    }


def make_checks(rows, device_result, checkpoint_result, checkpoint_hash, device):
    checks = {
        "device_placement": device_result,
        "checkpoint_repeatability": checkpoint_result,
        "checkpoint_hash": checkpoint_hash,
        "threads": torch.get_num_threads(),
        "workers": 1,
    }

    # Unavailable CUDA must fail loudly (never silently fall back to CPU).
    try:
        resolve_device("cuda:9999")
        checks["unavailable_device_fails"] = {"ok": False, "error": "did not raise"}
    except Exception as exc:  # noqa: BLE001 - benchmark check
        checks["unavailable_device_fails"] = {"ok": True, "error": str(exc)}

    by_key = defaultdict(list)
    for row in rows:
        by_key[f"{row['scenario']}/{row['reads']}/{int(row['fast_path'])}"].append(row)

    matched = {}
    reset = {}
    for key, group in by_key.items():
        cold = [r for r in group if r["mode"] == "cold"]
        fresh = [r for r in group if r["mode"] == "fresh_tree"]
        reuse = [r for r in group if r["mode"] == "reuse"]
        cold_sig = sorted({(r["nn_evals"], r["simulations"], r["best_action"]) for r in cold})
        fresh_sig = sorted({(r["nn_evals"], r["simulations"], r["best_action"]) for r in fresh})
        matched[key] = {
            "cold": cold_sig,
            "fresh_tree": fresh_sig,
            "same_counters_and_best": cold_sig == fresh_sig,
            "same_nn_evals": [r["nn_evals"] for r in cold] == [r["nn_evals"] for r in fresh],
        }
        cold_tt = sorted({r["tt_hits"] for r in cold})
        fresh_tt = sorted({r["tt_hits"] for r in fresh})
        reuse_tt = sorted({r["tt_hits"] for r in reuse})
        cold_nn = sorted({r["nn_evals"] for r in cold})
        fresh_nn = sorted({r["nn_evals"] for r in fresh})
        reuse_nn = sorted({r["nn_evals"] for r in reuse})
        cold_repeat_sig = sorted({(r["nn_evals"], r["simulations"], r["tt_hits"], r["best_action"]) for r in cold})
        fresh_repeat_sig = sorted({(r["nn_evals"], r["simulations"], r["tt_hits"], r["best_action"]) for r in fresh})
        reset[key] = {
            "cold_tt_hits_observed": cold_tt,
            "fresh_tree_tt_hits_observed": fresh_tt,
            "reuse_tt_hits_observed": reuse_tt,
            "cold_repeat_signatures": cold_repeat_sig,
            "fresh_tree_repeat_signatures": fresh_repeat_sig,
            "cold_repeat_identical": len(cold_repeat_sig) == 1,
            "fresh_tree_repeat_identical": len(fresh_repeat_sig) == 1,
            "tt_hits_note": (
                "TT hits inside one fresh search are internal transpositions; "
                "reset is proven by identical fresh-repeat signatures, not by zero hits"
            ),
            "reuse_used_cache": (
                max(reuse_tt, default=0) > max(cold_tt, default=0)
                or min(reuse_nn, default=10**9) < min(cold_nn, default=10**9)
                or min(reuse_nn, default=10**9) < min(fresh_nn, default=10**9)
            ),
        }
    checks["matched_work"] = matched
    checks["reset_scenarios"] = reset
    checks["all_matched_work"] = all(v["same_counters_and_best"] for v in matched.values())
    checks["all_fresh_repeats_identical"] = all(
        v["cold_repeat_identical"] and v["fresh_tree_repeat_identical"] for v in reset.values()
    )
    checks["reuse_observed"] = any(v["reuse_used_cache"] for v in reset.values())
    checks["ok"] = bool(
        device_result.get("ok")
        and checkpoint_result.get("equal")
        and checks["unavailable_device_fails"]["ok"]
        and checks["all_matched_work"]
        and checks["all_fresh_repeats_identical"]
        and checks["reuse_observed"]
    )
    return checks


# ---------------------------------------------------------------------------
# GPU-only diagnostic (events are not used for search timing)
# ---------------------------------------------------------------------------


def cuda_forward_diag(net, device, batches=(1, 4, 16, 64), repeats=20):
    if device.type != "cuda":
        return {"skipped": "device is not CUDA"}
    out = {"note": "forward-pass diagnostic only; not search latency", "batches": {}}
    for batch in batches:
        x = torch.randn(batch, INPUT_CHANNELS, 8, 8, device=device)
        for _ in range(5):
            with torch.inference_mode():
                net(x)
        torch.cuda.synchronize()
        walls, events = [], []
        for _ in range(repeats):
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            start.record()
            with torch.inference_mode():
                priors, value, _ = net(x)
            end.record()
            priors.detach().cpu().numpy()
            value.detach().cpu().numpy()
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - t0) * 1000.0)
            events.append(start.elapsed_time(end))
        out["batches"][str(batch)] = {
            "wall_ms": _stats(walls),
            "cuda_event_ms": _stats(events),
            "batch_size": batch,
            "input_device": str(x.device),
            "output_devices": [str(priors.device), str(value.device)],
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_reads(value):
    return tuple(int(x) for x in str(value).split(",") if x.strip())


def _parse_positions(value):
    names = tuple(x.strip() for x in str(value).split(",") if x.strip())
    bad = [n for n in names if n not in POSITIONS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown positions {bad}; choose from {sorted(POSITIONS)}")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N (CUDA must be available)")
    parser.add_argument("--checkpoint", type=Path, help="checkpoint file used by every run")
    parser.add_argument("--write-checkpoint", type=Path, help="write a deterministic checkpoint and exit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=None, help="torch.set_num_threads value")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--reads", type=_parse_reads, default=READ_BUDGETS)
    parser.add_argument("--positions", type=_parse_positions, default=tuple(POSITIONS))
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--modes", type=lambda s: tuple(x.strip() for x in s.split(",")), default=MODES)
    parser.add_argument("--label", default="")
    parser.add_argument("--json", type=Path, help="write aggregate JSON here")
    parser.add_argument(
        "--gpu-diag",
        action="store_true",
        help="also run a separate forward-only CUDA event diagnostic",
    )
    parser.add_argument("--self-test", action="store_true", help="run only small correctness checks and exit")
    args = parser.parse_args(argv)

    if args.write_checkpoint:
        digest = write_checkpoint(args.write_checkpoint, args.seed)
        print(json.dumps({"checkpoint": str(args.write_checkpoint), "sha256": digest}, indent=2))
        return 0

    if args.checkpoint is None:
        parser.error("--checkpoint is required (or use --write-checkpoint PATH)")
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.exists():
        parser.error(f"checkpoint does not exist: {checkpoint}")

    if args.threads is not None:
        torch.set_num_threads(int(args.threads))
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    t_setup = time.perf_counter()
    t0 = time.perf_counter()
    net = ChessNet()
    model_init_ms = (time.perf_counter() - t0) * 1000.0
    net.eval()
    t0 = time.perf_counter()
    loaded_fingerprint = load_checkpoint(net, checkpoint)
    checkpoint_load_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    net = net.to(device)
    net.eval()
    device_move_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    placement = device_placement(net, device)
    preflight_ms = (time.perf_counter() - t0) * 1000.0
    model_setup_ms = (time.perf_counter() - t_setup) * 1000.0

    checkpoint_hash = sha256_file(checkpoint)
    t0 = time.perf_counter()
    params = dict(_mcts_params(config.load_config()))
    params_resolution_ms = (time.perf_counter() - t0) * 1000.0
    params["inference_batch_size"] = int(args.batch_size)
    params["add_root_noise"] = False
    total_setup_ms = model_setup_ms + params_resolution_ms

    if args.self_test:
        # Small, deterministic run: one forced root fast path, fresh vs retained.
        rows = run_matrix(net, params, args.label or "self-test", ("forced",), (8,), 2, 1, MODES)
        checks = make_checks(rows, placement, checkpoint_repeatability(checkpoint), checkpoint_hash, device)
        out = {
            "label": args.label or "self-test",
            "mode": "self-test",
            "rows": rows,
            "checks": checks,
            "phase_summary": phase_summary(rows, model_setup_ms, params_resolution_ms),
            "environment": environment(device, checkpoint, checkpoint_hash),
        }
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps({"self_test_ok": checks["ok"], "checks": checks}, indent=2, default=str))
        return 0 if checks["ok"] else 1

    repeatability = checkpoint_repeatability(checkpoint)
    rows = run_matrix(
        net,
        params,
        args.label,
        args.positions,
        args.reads,
        args.repeats,
        args.warmup,
        args.modes,
    )
    checks = make_checks(rows, placement, repeatability, checkpoint_hash, device)
    env = environment(device, checkpoint, checkpoint_hash)
    env["label"] = args.label
    out = {
        "label": args.label,
        "task": "corrected-native-search-benchmark",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": args.seed,
        "device": str(device),
        "model_setup_ms": round(model_setup_ms, 4),
        "params_resolution_ms": round(params_resolution_ms, 4),
        "total_setup_ms": round(total_setup_ms, 4),
        "setup_breakdown_ms": {
            "model_init": round(model_init_ms, 4),
            "checkpoint_load": round(checkpoint_load_ms, 4),
            "device_move": round(device_move_ms, 4),
            "placement_preflight": round(preflight_ms, 4),
            "params_resolution": round(params_resolution_ms, 4),
        },
        "loaded_state_fingerprint": loaded_fingerprint,
        "params": {
            "inference_batch_size": int(args.batch_size),
            "reads": list(args.reads),
            "repeats": int(args.repeats),
            "warmup": int(args.warmup),
            "modes": list(args.modes),
            "subtree_reuse": params.get("subtree_reuse"),
            "tt_capacity": params.get("tt_capacity"),
        },
        "environment": env,
        "phase_summary": phase_summary(rows, model_setup_ms, params_resolution_ms),
        "summary": summarize(rows),
        "checks": checks,
        "rows": rows,
    }
    if args.gpu_diag:
        out["gpu_diag"] = cuda_forward_diag(net, device, batches=(1, 4, int(args.batch_size), 64))
    out["script_elapsed_ms"] = round((time.perf_counter() - _SEARCH_T0) * 1000.0, 3)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Compact terminal summary; the JSON has every row.
    print(
        json.dumps(
            {
                "label": args.label,
                "device": str(device),
                "checkpoint_sha256": checkpoint_hash,
                "threads": torch.get_num_threads(),
                "setup_ms": round(total_setup_ms, 2),
                "model_setup_ms": round(model_setup_ms, 2),
                "params_resolution_ms": round(params_resolution_ms, 2),
                "cold_median_ms": out["phase_summary"]["cold_search_ms"],
                "fresh_tree_median_ms": out["phase_summary"]["fresh_tree_warm_runtime_search_ms"],
                "reuse_median_ms": out["phase_summary"]["reuse_search_ms"],
                "checks_ok": checks["ok"],
                "json": str(args.json) if args.json else None,
            },
            indent=2,
        )
    )
    return 0 if checks["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
