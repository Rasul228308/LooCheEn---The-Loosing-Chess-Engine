#!/usr/bin/env python
"""Bounded, no-training CPU/CUDA self-play throughput experiment.

This is a benchmark/experiment tool, not a production search change.  It runs
the production native MCTS + Python evaluator loop on one synthetic self-play
workload and records the measurements fixed in
``REPORTS/selfplay_throughput/PREREGISTRATION.md``.

Design
------
* One process == one arm (device + thread count + seed).  A matrix run starts a
  fresh process per arm so import/setup costs are not shared accidentally.
* The self-play loop mirrors ``search.mcts.MCTS_self_play``: native
  ``UCT_search`` per move, production temperature selection, subtree reuse via
  ``update_root_node``.  It deliberately does not write training shards.
* All timing is synchronized host wall time.  CUDA arms call
  ``torch.cuda.synchronize()`` immediately before and after each move.  CUDA
  events are not used for the primary search measurement.
* Startup (model/checkpoint/device setup, first params resolution), warmup, and
  steady-state measured games are reported separately.  End-to-end includes all
  three.
* Strict FP32 is forced for the experiment (TF32 off, cuDNN benchmark off,
  ``float32_matmul_precision=highest``).  This is an experiment override, not a
  production-precision change.
* ``NativeSearchHandle`` construction, Contract A content-fingerprint calls, and
  each move's inference batch sizes are instrumented from the Python side.

Subcommands
-----------
``run``       one arm; writes one JSON result.
``sweep``     CPU thread sweep (1, 2, 4), one warmup + two measured games each.
``matrix``    optional thread sweep, then five alternating CPU/CUDA pairs,
              then aggregate + preregistered decision.
``aggregate`` recompute the aggregate/decision from existing raw run JSONs.

Example
-------
    python tools/benchmark_selfplay_throughput.py matrix \
        --checkpoint model_data/current_net_b8c128_iter236.pth.tar \
        --seed 20261031 --pairs 5 --out-dir /tmp/opencode/selfplay_throughput

No production settings, weights, budgets, precision defaults, launchers, or
Contract A code are modified by this script.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess  # noqa: E402
import chess.variant  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import encoding  # noqa: E402
from beta_chess.checkpoint import load_model_checkpoint, sha256_file  # noqa: E402
from beta_chess.model import ChessNet  # noqa: E402
from data_generation import book_starts  # noqa: E402
from search import native_search  # noqa: E402
from search.common import (  # noqa: E402
    _mcts_params,
    select_action_by_temperature,
    terminal_value,
    white_result_value,
)
from search.mcts import UCT_search, get_policy, update_root_node  # noqa: E402

try:  # provenance only; a missing extension fails later with a clear error
    import betachess_native as native_module  # noqa: E402
except ImportError:  # pragma: no cover - native wheel not installed
    native_module = None

SCHEMA = "selfplay_throughput_v1"
INPUT_CHANNELS = 16
DTYPE = "float32"
DEFAULT_CHECKPOINT = "model_data/current_net_b8c128_iter236.pth.tar"
DEFAULT_BATCH_SIZE = 128
DEFAULT_READS = 64
DEFAULT_MAX_FULLMOVES = 80
DEFAULT_GAMES = 4
DEFAULT_WARMUP = 1
DEFAULT_PAIRS = 5
DEFAULT_SEED = 20261031
PREREGISTRATION = ROOT / "REPORTS" / "selfplay_throughput" / "PREREGISTRATION.md"

_PROCESS_T0 = time.perf_counter()


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _command(args: list[str], cwd: Path = ROOT) -> str:
    try:
        out = subprocess.run(args, cwd=str(cwd), text=True, capture_output=True, check=False)
        return out.stdout.strip()
    except Exception:
        return ""


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _summary(values) -> dict:
    a = np.asarray(list(values), dtype=np.float64)
    if a.size == 0:
        return {"count": 0}
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
        "min": float(a.min()),
        "max": float(a.max()),
        "stdev": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "spread_p90_minus_p10": float(np.percentile(a, 90) - np.percentile(a, 10)),
    }


def _cpu_model_name() -> str:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
        if m:
            return m.group(1).strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _native_info() -> dict:
    if native_module is None:
        return {"available": False}
    wrapper = Path(getattr(native_module, "__file__", ""))
    binary = wrapper
    inner = getattr(native_module, "betachess_native", None)
    if inner is not None:
        binary = Path(getattr(inner, "__file__", ""))
    out = {
        "available": True,
        "wrapper_path": str(wrapper),
        "path": str(binary),
    }
    try:
        out["sha256"] = _sha256(binary)
        out["size_bytes"] = binary.stat().st_size
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def _git_info() -> dict:
    status = _command(["git", "status", "--porcelain=v1"])
    return {
        "revision": _command(["git", "rev-parse", "HEAD"]),
        "describe": _command(["git", "describe", "--always", "--dirty"]),
        "dirty_path_count": len([x for x in status.splitlines() if x.strip()]),
        "status_porcelain": status.splitlines(),
    }


def _precision_flags() -> dict:
    try:
        cuda_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    except Exception:
        cuda_matmul_tf32 = None
    try:
        cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    except Exception:
        cudnn_tf32 = None
    try:
        cudnn_benchmark = bool(torch.backends.cudnn.benchmark)
    except Exception:
        cudnn_benchmark = None
    return {
        "dtype": DTYPE,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": cuda_matmul_tf32,
        "cudnn_allow_tf32": cudnn_tf32,
        "cudnn_benchmark": cudnn_benchmark,
    }


def _set_strict_fp32() -> None:
    """Experiment-only strict FP32 controls; recorded in every run JSON."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")


def _hardware_info(device: torch.device) -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": _cpu_model_name(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "requested_device": str(device),
    }
    try:
        import psutil

        info["cpu_logical"] = psutil.cpu_count(logical=True)
        info["cpu_physical"] = psutil.cpu_count(logical=False)
        vm = psutil.virtual_memory()
        info["ram_total_mb"] = int(vm.total / (1024 * 1024))
    except Exception:
        info["cpu_logical"] = os.cpu_count()
        info["cpu_physical"] = None
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info["cuda_device_name"] = props.name
        info["cuda_capability"] = f"{props.major}.{props.minor}"
        info["cuda_total_memory_mb"] = int(props.total_memory / (1024 * 1024))
        info["cuda_device_index"] = idx
    try:
        info["loadavg"] = list(os.getloadavg())
    except Exception:
        info["loadavg"] = None
    return info


# ---------------------------------------------------------------------------
# Device resolution / placement
# ---------------------------------------------------------------------------


def resolve_device(spec: str) -> torch.device:
    """Resolve explicit policy request; CUDA request on a CUDA-less host fails.

    ``auto`` selects CUDA when available, else CPU.  ``cuda``/``cuda:N``
    requires CUDA and a valid index.  There is deliberately no silent fallback
    from a requested CUDA device to CPU.
    """
    s = (spec or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if s == "cpu":
        return torch.device("cpu")
    if s == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false; refusing to fall back to CPU")
        return torch.device("cuda:0")
    if s.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {s!r} but CUDA is unavailable; refusing to fall back to CPU")
        try:
            idx = int(s.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Invalid CUDA device specification: {spec!r}") from exc
        if idx < 0 or idx >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested device {s!r} but only {torch.cuda.device_count()} CUDA device(s) are visible"
            )
        return torch.device(f"cuda:{idx}")
    raise ValueError(f"Unsupported device {spec!r}; expected auto, cpu, cuda, or cuda:N")


def device_placement(net: torch.nn.Module, device: torch.device) -> dict:
    """Run a real preflight forward and assert model/input/output placement."""
    param_devices = sorted({str(p.device) for p in net.parameters()})
    buffer_devices = sorted({str(b.device) for b in net.buffers()})
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    dummy = torch.zeros(1, INPUT_CHANNELS, 8, 8, device=device, dtype=torch.float32)
    with torch.inference_mode():
        outputs = net(dummy)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    output_devices = sorted({str(t.device) for t in outputs})
    expected = str(device)
    ok = (
        param_devices == [expected]
        and buffer_devices == [expected]
        and str(dummy.device) == expected
        and output_devices == [expected]
        and all(t.dtype == torch.float32 for t in outputs)
    )
    return {
        "requested": str(device),
        "model_param_devices": param_devices,
        "model_buffer_devices": buffer_devices,
        "input_device": str(dummy.device),
        "output_devices": output_devices,
        "output_dtypes": [str(t.dtype) for t in outputs],
        "ok": bool(ok),
    }


def _unavailable_cuda_index_fails() -> dict:
    try:
        resolve_device("cuda:9999")
    except Exception as exc:
        return {"ok": True, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": False, "error": "cuda:9999 unexpectedly resolved"}


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------


class Instrument:
    """Time handle construction and Contract A content-fingerprint calls."""

    def __init__(self):
        self.handle_records: list[dict] = []
        self.fingerprint_records: list[float] = []
        self._orig_init = None
        self._orig_fingerprint = None

    def install(self) -> None:
        self._orig_init = native_search.NativeSearchHandle.__init__
        self._orig_fingerprint = native_search._state_fingerprint

        def timed_fingerprint(net):
            t0 = time.perf_counter()
            result = self._orig_fingerprint(net)
            self.fingerprint_records.append((time.perf_counter() - t0) * 1000.0)
            return result

        def timed_init(handle, *args, **kwargs):
            fp_start = len(self.fingerprint_records)
            t0 = time.perf_counter()
            self._orig_init(handle, *args, **kwargs)
            ms = (time.perf_counter() - t0) * 1000.0
            fp_slice = self.fingerprint_records[fp_start:]
            self.handle_records.append(
                {
                    "ms": ms,
                    "fingerprint_calls": len(fp_slice),
                    "fingerprint_ms": float(sum(fp_slice)),
                }
            )

        native_search.NativeSearchHandle.__init__ = timed_init
        native_search._state_fingerprint = timed_fingerprint

    def uninstall(self) -> None:
        if self._orig_init is not None:
            native_search.NativeSearchHandle.__init__ = self._orig_init
        if self._orig_fingerprint is not None:
            native_search._state_fingerprint = self._orig_fingerprint


def _reuse_count(root) -> int | None:
    backend = getattr(root, "_backend", None)
    fn = getattr(backend, "reuse_count", None)
    if fn is None:
        return None
    try:
        return int(fn())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def _setup(args, device: torch.device):
    timings: dict[str, float] = {}
    t_setup = time.perf_counter()

    torch.set_num_threads(max(1, int(args.threads)))
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(1)
    _set_strict_fp32()

    t0 = time.perf_counter()
    net = ChessNet()
    timings["model_init_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    net.to(device)
    timings["device_move_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    if not load_model_checkpoint(net, str(args.checkpoint), strict=True):
        raise RuntimeError(f"checkpoint did not load strictly: {args.checkpoint}")
    timings["checkpoint_load_ms"] = (time.perf_counter() - t0) * 1000.0
    net.eval()

    t0 = time.perf_counter()
    placement = device_placement(net, device)
    timings["placement_preflight_ms"] = (time.perf_counter() - t0) * 1000.0
    if not placement["ok"]:
        raise RuntimeError(f"device placement preflight failed: {placement}")

    t0 = time.perf_counter()
    params = dict(_mcts_params(None))
    timings["params_resolution_ms"] = (time.perf_counter() - t0) * 1000.0

    params["inference_batch_size"] = int(args.batch_size)
    params["num_reads"] = int(args.reads)
    params["game_move_limit"] = int(args.max_fullmoves)
    params["threads_per_worker"] = int(args.threads)
    params["search_mode"] = "selfplay"
    params["max_positions_per_game"] = 0
    params["subtree_reuse"] = 0.25  # preregistered workload value

    t0 = time.perf_counter()
    state_fingerprint = native_search._state_fingerprint(net)
    timings["initial_state_fingerprint_ms"] = (time.perf_counter() - t0) * 1000.0

    timings["setup_total_ms"] = (time.perf_counter() - t_setup) * 1000.0
    return net, params, placement, state_fingerprint, timings


def _classify_termination(board, outcome) -> tuple[str, str]:
    if outcome is None:
        return "max_fullmove_cap", "unfinished_or_cap"
    if outcome.termination == chess.Termination.VARIANT_WIN:
        if outcome.winner is chess.WHITE:
            return "variant_win_white", "white"
        if outcome.winner is chess.BLACK:
            return "variant_win_black", "black"
        return "variant_win_unknown", "unknown"
    result = "draw"
    if outcome.winner is chess.WHITE:
        result = "white"
    elif outcome.winner is chess.BLACK:
        result = "black"
    return outcome.termination.name.lower(), result


def _play_game(
    *,
    net,
    params,
    device: torch.device,
    stats,
    instrument: Instrument,
    seed: int,
    game_index: int,
    warmup: bool,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    board, used_book = book_starts.sample_book_board(0)
    if used_book:
        raise RuntimeError("book starts are enabled; preregistered workload requires standard start")
    if board.fen() != chess.variant.AntichessBoard().fen():
        raise RuntimeError(f"unexpected start position: {board.fen()}")

    root = None
    moves = []
    errors: list[dict] = []
    illegal_moves = 0
    syntactically_ok = True

    infer_start = len(stats._sizes)
    handle_start = len(instrument.handle_records)
    fp_start = len(instrument.fingerprint_records)
    t_game0 = time.perf_counter()

    while terminal_value(board) is None and board.fullmove_number <= params["game_move_limit"]:
        infer_i0 = len(stats._sizes)
        handle_i0 = len(instrument.handle_records)
        fp_i0 = len(instrument.fingerprint_records)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_move0 = time.perf_counter()

        t0 = time.perf_counter()
        _ = encoding.encode_board(board)  # production loop encodes every pre-move position
        encode_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        selected, root = UCT_search(
            board,
            params["num_reads"],
            net,
            root,
            search_mode="selfplay",
            params=params,
            infer_stats=stats,
        )
        search_ms = (time.perf_counter() - t0) * 1000.0

        policy = get_policy(root)
        root_q = float(root.total_value) / max(1.0, float(root.number_visits))
        t0 = time.perf_counter()
        selected_move = select_action_by_temperature(board, policy, search_mode="selfplay", params=params)
        decoded_move = encoding.decode_action(selected_move, board)
        legal = decoded_move in board.legal_moves
        if not legal:
            illegal_moves += 1
            syntactically_ok = False
            errors.append(
                {
                    "game_index": game_index,
                    "ply": len(moves) + 1,
                    "kind": "illegal_move",
                    "detail": f"selected={selected} decoded={decoded_move} fen={board.fen()}",
                }
            )
        board.push(decoded_move)
        select_push_ms = (time.perf_counter() - t0) * 1000.0

        reuse_before = _reuse_count(root)
        t0 = time.perf_counter()
        root = update_root_node(root, selected_move, board, params=params)
        advance_ms = (time.perf_counter() - t0) * 1000.0
        reuse_after = _reuse_count(root)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        move_ms = (time.perf_counter() - t_move0) * 1000.0

        timings = dict(root.last_timings)
        status = root.last_status
        simulations = int(root.last_simulations)
        tt_hits = int(float(timings.get("tt_hits", 0) or 0))
        tt_policy_hits = int(float(timings.get("tt_policy_hits", 0) or 0))
        inference_count = int(float(timings.get("inference_count", 0) or 0))
        batch_sizes = list(stats._sizes[infer_i0:])
        handle_records = list(instrument.handle_records[handle_i0:])
        fp_records = list(instrument.fingerprint_records[fp_i0:])
        reused = None if reuse_before is None or reuse_after is None else int(reuse_after - reuse_before)

        moves.append(
            {
                "ply": len(moves) + 1,
                "move": decoded_move.uci(),
                "legal": bool(legal),
                "move_ms": move_ms,
                "encode_ms": encode_ms,
                "search_ms": search_ms,
                "select_push_ms": select_push_ms,
                "advance_ms": advance_ms,
                "inference_calls": len(batch_sizes),
                "inference_positions": int(sum(batch_sizes)),
                "inference_count_timing": inference_count,
                "batch_sizes": batch_sizes,
                "batch_sum_matches_timing": bool(sum(batch_sizes) == inference_count),
                "tt_hits": tt_hits,
                "tt_policy_hits": tt_policy_hits,
                "subtree_reuse": reused,
                "simulations": simulations,
                "status": status,
                "root_q": root_q,
                "handle_count": len(handle_records),
                "handle_ms": float(sum(r["ms"] for r in handle_records)),
                "fingerprint_calls": len(fp_records),
                "fingerprint_ms": float(sum(fp_records)),
            }
        )

        if not legal:
            break

    game_wall_ms = (time.perf_counter() - t_game0) * 1000.0
    outcome = board.outcome(claim_draw=True)
    termination, result = _classify_termination(board, outcome)
    terminated = terminal_value(board) is not None
    cap_fired = (not terminated) and board.fullmove_number > params["game_move_limit"]
    complete = bool(terminated or cap_fired) and syntactically_ok and not errors

    all_sizes = list(stats._sizes[infer_start:])
    handle_records = list(instrument.handle_records[handle_start:])
    fp_records = list(instrument.fingerprint_records[fp_start:])
    plies = len(moves)
    first_move_ms = moves[0]["move_ms"] if moves else None
    return {
        "game_index": game_index,
        "warmup": bool(warmup),
        "seed": int(seed),
        "start_fen": chess.variant.AntichessBoard().fen(),
        "plies": plies,
        "fullmoves": int(board.fullmove_number),
        "game_wall_ms": game_wall_ms,
        "plies_per_s": (plies / (game_wall_ms / 1000.0)) if game_wall_ms > 0 else 0.0,
        "first_move_ms": first_move_ms,
        "move_ms": [m["move_ms"] for m in moves],
        "termination": termination,
        "result": result,
        "winner": ("white" if white_result_value(board) > 0 else "black" if white_result_value(board) < 0 else "draw"),
        "complete": bool(complete),
        "terminated": bool(terminated),
        "cap_fired": bool(cap_fired),
        "illegal_moves": illegal_moves,
        "errors": errors,
        "inference_calls": len(all_sizes),
        "inference_positions": int(sum(all_sizes)),
        "batch_sizes": all_sizes,
        "tt_hits": int(sum(m["tt_hits"] for m in moves)),
        "tt_policy_hits": int(sum(m["tt_policy_hits"] for m in moves)),
        "subtree_reuse_events": int(sum(m["subtree_reuse"] or 0 for m in moves)),
        "subtree_reuse_known": bool(all(m["subtree_reuse"] is not None for m in moves)),
        "simulations": int(sum(m["simulations"] for m in moves)),
        "status_counts": dict(Counter(m["status"] for m in moves)),
        "handle_count": len(handle_records),
        "handle_ms": float(sum(r["ms"] for r in handle_records)),
        "handle_max_ms": float(max((r["ms"] for r in handle_records), default=0.0)),
        "fingerprint_calls": len(fp_records),
        "fingerprint_ms": float(sum(fp_records)),
        "moves": moves,
    }


def _aggregate_measured(games: list[dict], steady_wall_ms: float, warmup: dict, setup_ms: float) -> dict:
    plies = sum(g["plies"] for g in games)
    moves = [m for g in games for m in g["moves"]]
    sizes = [n for m in moves for n in m["batch_sizes"]]
    latencies = [m["move_ms"] for m in moves]
    tt_hits = sum(g["tt_hits"] for g in games)
    tt_policy_hits = sum(g["tt_policy_hits"] for g in games)
    reuse = sum(g["subtree_reuse_events"] for g in games)
    inference_calls = sum(g["inference_calls"] for g in games)
    inference_positions = sum(g["inference_positions"] for g in games)
    inference_count_timing = sum(m["inference_count_timing"] for m in moves)
    handle_count = sum(g["handle_count"] for g in games)
    handle_ms = sum(g["handle_ms"] for g in games)
    fp_calls = sum(g["fingerprint_calls"] for g in games)
    fp_ms = sum(g["fingerprint_ms"] for g in games)
    return {
        "games": len(games),
        "plies": int(plies),
        "steady_wall_ms": steady_wall_ms,
        "plies_per_s": (plies / (steady_wall_ms / 1000.0)) if steady_wall_ms > 0 else 0.0,
        "games_per_hour": (len(games) / (steady_wall_ms / 1000.0) * 3600.0) if steady_wall_ms > 0 else 0.0,
        "per_game_plies_per_s": [g["plies_per_s"] for g in games],
        "game_lengths": [g["plies"] for g in games],
        "game_length_fullmoves": [g["fullmoves"] for g in games],
        "game_wall_ms": [g["game_wall_ms"] for g in games],
        "move_latency_ms": _summary(latencies),
        "first_move_latency_ms": _summary(g["first_move_ms"] for g in games if g["first_move_ms"] is not None),
        "first_move_vs_rest": {
            "first": _summary(m["move_ms"] for g in games for m in g["moves"][:1]),
            "rest": _summary(m["move_ms"] for g in games for m in g["moves"][1:]),
        },
        "inference_calls": int(inference_calls),
        "inference_positions": int(inference_positions),
        "inference_count_timing": int(inference_count_timing),
        "inference_calls_per_move": _summary(m["inference_calls"] for m in moves),
        "batch_sizes": {
            "summary": _summary(sizes),
            "histogram": {str(k): int(v) for k, v in sorted(Counter(sizes).items())},
            "observed_max": int(max(sizes)) if sizes else 0,
        },
        "tt_hits": int(tt_hits),
        "tt_policy_hits": int(tt_policy_hits),
        "tt_hits_per_ply": (tt_hits / plies) if plies else 0.0,
        "tt_policy_hits_per_ply": (tt_policy_hits / plies) if plies else 0.0,
        "subtree_reuse_events": int(reuse),
        "subtree_reuse_per_ply": (reuse / plies) if plies else 0.0,
        "simulations": int(sum(g["simulations"] for g in games)),
        "status_counts": dict(Counter(m["status"] for m in moves)),
        "handle_construction_count": int(handle_count),
        "handle_construction_ms_total": float(handle_ms),
        "handle_construction_ms": _summary(g["handle_ms"] for g in games if g["handle_count"]),
        "fingerprint_calls": int(fp_calls),
        "fingerprint_ms_total": float(fp_ms),
        "fingerprint_ms_per_call": (fp_ms / fp_calls) if fp_calls else None,
        "fingerprint_ms_per_handle": (fp_ms / handle_count) if handle_count else None,
        "game_length_summary": _summary(g["plies"] for g in games),
        "termination_counts": dict(Counter(g["termination"] for g in games)),
        "result_counts": dict(Counter(g["result"] for g in games)),
        "workspace": {
            "game_wall_total_ms": sum(g["game_wall_ms"] for g in games),
            "inter_game_gap_ms": steady_wall_ms - sum(g["game_wall_ms"] for g in games),
            "warmup_wall_ms": warmup["game_wall_ms"],
            "setup_total_ms": setup_ms,
            "end_to_end_ms": setup_ms + warmup["game_wall_ms"] + steady_wall_ms,
        },
        "batch_sum_matches": bool(all(m["batch_sum_matches_timing"] for m in moves)),
        "subtree_reuse_known": bool(all(g["subtree_reuse_known"] for g in games)),
        "illegal_moves": int(sum(g["illegal_moves"] for g in games)),
        "errors": [e for g in games for e in g["errors"]],
        "incomplete_games": int(sum(1 for g in games if not g["complete"])),
    }


def _run_one(args) -> dict:
    if int(args.warmup_games) != 1:
        raise ValueError("this preregistered workload uses exactly one warmup game")
    requested = args.device
    device = resolve_device(requested)
    unavailable_check = _unavailable_cuda_index_fails()

    net, params, placement, state_fp, setup_timings = _setup(args, device)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    checkpoint_sha = sha256_file(str(checkpoint_path))

    instrument = Instrument()
    instrument.install()
    stats = native_search.InferStats(max_batch_size=params["inference_batch_size"])

    warmup_seed = int(args.seed) + 100_000
    measured_seed = int(args.seed)
    errors: list[dict] = []
    warmup = None
    measured_games: list[dict] = []
    t_measured0 = None
    t_measured1 = None

    try:
        warmup = _play_game(
            net=net,
            params=params,
            device=device,
            stats=stats,
            instrument=instrument,
            seed=warmup_seed,
            game_index=-1,
            warmup=True,
        )
        t_measured0 = time.perf_counter()
        for i in range(int(args.games)):
            game = _play_game(
                net=net,
                params=params,
                device=device,
                stats=stats,
                instrument=instrument,
                seed=measured_seed + i,
                game_index=i,
                warmup=False,
            )
            measured_games.append(game)
            if game["errors"]:
                break
        t_measured1 = time.perf_counter()
    except Exception as exc:
        errors.append({"kind": "exception", "type": type(exc).__name__, "detail": str(exc)})
        if t_measured0 is None:
            t_measured0 = time.perf_counter()
        t_measured1 = time.perf_counter()

    instrument.uninstall()

    steady_wall_ms = (t_measured1 - t_measured0) * 1000.0 if t_measured0 and t_measured1 else 0.0
    measured = _aggregate_measured(
        measured_games,
        steady_wall_ms,
        warmup if warmup is not None else {"game_wall_ms": 0.0},
        setup_timings["setup_total_ms"],
    )
    measured["errors"].extend(errors)

    contract_a_failures = [
        e
        for e in measured["errors"]
        if "Evaluator" in str(e.get("detail", "")) or "generation" in str(e.get("detail", ""))
    ]
    requested_norm = requested.strip().lower()
    resolved_norm = str(device)
    requested_matches = (
        requested_norm == "auto"
        or requested_norm == resolved_norm
        or (requested_norm == "cuda" and resolved_norm.startswith("cuda"))
    )
    checks = {
        "device_requested_resolved": {
            "requested": requested,
            "resolved": resolved_norm,
            "matches": bool(requested_matches),
        },
        "device_requested_matches": bool(requested_matches),
        "device_placement_ok": bool(placement["ok"]),
        "unavailable_cuda_index_fails": bool(unavailable_check["ok"]),
        "strict_fp32": _precision_flags()
        == {
            "dtype": DTYPE,
            "float32_matmul_precision": "highest",
            "cuda_matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "cudnn_benchmark": False,
        },
        "warmup_completed": bool(warmup is not None and warmup["complete"]),
        "measured_games_completed": bool(measured_games) and all(g["complete"] for g in measured_games),
        "expected_measured_games": len(measured_games) == int(args.games),
        "illegal_moves_zero": measured["illegal_moves"] == 0,
        "errors_zero": len(measured["errors"]) == 0,
        "contract_a_failures_zero": len(contract_a_failures) == 0,
        "batch_sums_match": bool(measured["batch_sum_matches"]),
        "handle_per_game": measured["handle_construction_count"] == len(measured_games),
        "reuse_counter_available": bool(measured["subtree_reuse_known"]),
        "no_missing_terminations": all(
            g["termination"] != "max_fullmove_cap" or g["cap_fired"] for g in measured_games
        ),
    }
    checks["ok"] = all(v for k, v in checks.items() if k not in ("device_requested_resolved",) and isinstance(v, bool))

    env = {
        "timestamp_utc": _now_iso(),
        "schema": SCHEMA,
        "command": sys.argv,
        "source": _git_info(),
        "native": _native_info(),
        "hardware": _hardware_info(device),
        "precision": _precision_flags(),
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": checkpoint_sha,
            "size_bytes": checkpoint_path.stat().st_size,
            "state_fingerprint": state_fp,
            "parameter_tensors": len(list(net.parameters())),
            "registered_tensors": len(native_search._registered_tensors(net)),
            "parameter_count": int(sum(p.numel() for p in net.parameters())),
        },
        "device": {
            "requested": requested,
            "resolved": str(device),
            "placement": placement,
        },
        "workers": {
            "processes": 1,
            "torch_threads": int(args.threads),
            "torch_interop_threads": 1,
            "inference_workers": 1,
        },
        "workload": {
            "start": "standard Antichess start",
            "book_starts": False,
            "num_reads": int(params["num_reads"]),
            "batch_size": int(params["inference_batch_size"]),
            "game_move_limit": int(params["game_move_limit"]),
            "subtree_reuse": float(params["subtree_reuse"]),
            "add_root_noise": bool(params["add_root_noise"]),
            "forced_root_fast_path": bool(params["forced_root_fast_path"]),
            "self_play_temperature": float(params["self_play_temperature"]),
            "temperature_moves": int(params["temperature_moves"]),
            "tt_capacity": int(params["tt_capacity"]),
            "measured_games": int(args.games),
            "warmup_games": 1,
            "seed": int(args.seed),
            "seed_policy": "warmup=seed+100000; measured game i=seed+i; same across devices",
        },
        "params": params,
    }

    payload = {
        "schema": SCHEMA,
        "label": args.label,
        "environment": env,
        "setup": setup_timings,
        "warmup": warmup,
        "measured": measured,
        "checks": checks,
        "process_wall_ms": (time.perf_counter() - _PROCESS_T0) * 1000.0,
        "run_wall_ms": measured["workspace"]["end_to_end_ms"],
    }
    return payload


# ---------------------------------------------------------------------------
# Matrix / aggregation
# ---------------------------------------------------------------------------


def _run_child(
    *,
    checkpoint: str,
    device: str,
    threads: int,
    seed: int,
    games: int,
    warmup_games: int,
    reads: int,
    batch_size: int,
    max_fullmoves: int,
    label: str,
    json_path: Path,
) -> int:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run",
        "--checkpoint",
        checkpoint,
        "--device",
        device,
        "--threads",
        str(threads),
        "--seed",
        str(seed),
        "--games",
        str(games),
        "--warmup-games",
        str(warmup_games),
        "--reads",
        str(reads),
        "--batch-size",
        str(batch_size),
        "--max-fullmoves",
        str(max_fullmoves),
        "--label",
        label,
        "--json",
        str(json_path),
    ]
    print(f"[matrix] running {label}: {' '.join(cmd[2:])}", flush=True)
    return subprocess.run(cmd, cwd=str(ROOT), check=False).returncode


def _thread_sweep(args, raw_dir: Path) -> dict:
    results = []
    for threads in (1, 2, 4):
        path = raw_dir / f"sweep-cpu-t{threads}.json"
        if not path.exists():
            _run_child(
                checkpoint=args.checkpoint,
                device="cpu",
                threads=threads,
                seed=args.seed + 100 + threads,
                games=2,
                warmup_games=1,
                reads=args.reads,
                batch_size=args.batch_size,
                max_fullmoves=args.max_fullmoves,
                label=f"sweep-cpu-t{threads}",
                json_path=path,
            )
        try:
            data = _load_json(path)
        except Exception as exc:
            results.append({"threads": threads, "error": f"{type(exc).__name__}: {exc}"})
            continue
        game_rates = data.get("measured", {}).get("per_game_plies_per_s", [])
        results.append(
            {
                "threads": threads,
                "json": str(path),
                "median_game_plies_per_s": float(statistics.median(game_rates)) if game_rates else 0.0,
                "steady_plies_per_s": data.get("measured", {}).get("plies_per_s", 0.0),
                "checks_ok": data.get("checks", {}).get("ok", False),
                "games": data.get("measured", {}).get("games", 0),
            }
        )
    valid = [r for r in results if r.get("games", 0) >= 2]
    if not valid:
        raise RuntimeError("thread sweep produced no valid CPU runs")
    # Highest median steady plies/s; exact tie -> lower thread count.
    selected = max(valid, key=lambda r: (r["median_game_plies_per_s"], -r["threads"]))
    return {
        "method": "1 warmup + 2 measured games; median per-game plies/s",
        "results": results,
        "selected_threads": selected["threads"],
    }


def _bootstrap_ratio_ci(cpu_rates: list[float], cuda_rates: list[float], seed: int = 20261031) -> dict:
    ratios = np.asarray([c / p for c, p in zip(cuda_rates, cpu_rates, strict=True)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(ratios)
    boot = np.empty(10_000, dtype=np.float64)
    for i in range(boot.size):
        sample = ratios[rng.integers(0, n, n)]
        boot[i] = float(np.median(sample))
    return {
        "ratios": [float(x) for x in ratios],
        "median": float(np.median(ratios)),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "bootstrap_resamples": 10_000,
        "bootstrap_seed": seed,
        "consistency_gt_1_10": int(sum(1 for x in ratios if x > 1.10)),
    }


def _termination_shares(runs: list[dict]) -> dict:
    counts = Counter()
    total = 0
    for r in runs:
        c = r["measured"].get("termination_counts", {})
        for k, v in c.items():
            counts[k] += int(v)
            total += int(v)
    return {k: (v / total if total else 0.0) for k, v in counts.items()} | {"__total__": total}


def _median_game_length(runs: list[dict]) -> float:
    lengths = [x for r in runs for x in r["measured"].get("game_lengths", [])]
    return float(statistics.median(lengths)) if lengths else float("nan")


def _sum_batch_histograms(runs: list[dict]) -> dict:
    counts = Counter()
    for r in runs:
        for size, n in r["measured"]["batch_sizes"]["histogram"].items():
            counts[int(size)] += int(n)
    return {str(size): counts[size] for size in sorted(counts)}


def _sum_metric(runs: list[dict], key: str) -> int | float:
    return sum(r["measured"].get(key, 0) for r in runs)


def _sum_counts(runs: list[dict], key: str) -> dict:
    counts = Counter()
    for r in runs:
        counts.update(r["measured"].get(key, {}))
    return dict(counts)


def _median_run_metric(runs: list[dict], key: str, default: float = 0.0) -> float:
    values = [float(r["measured"].get(key, default)) for r in runs]
    return float(statistics.median(values)) if values else default


def _thread_sweep(raw_dir: Path, selected: int) -> dict:
    runs = []
    for threads in (1, 2, 4):
        path = raw_dir / f"sweep-cpu-t{threads}.json"
        if not path.exists():
            continue
        data = _load_json(path)
        runs.append(
            {
                "threads": threads,
                "plies_per_s": data["measured"]["plies_per_s"],
                "games_per_hour": data["measured"]["games_per_hour"],
                "move_latency_median_ms": data["measured"]["move_latency_ms"]["median"],
                "checks_ok": data["checks"]["ok"],
                "json": str(path),
            }
        )
    return {"selected_threads": selected, "runs": runs}


def _aggregate(args, raw_dir: Path, out_path: Path) -> dict:
    pairs = int(args.pairs)
    runs_cpu = []
    runs_cuda = []
    paired = []
    for p in range(pairs):
        cpu_path = raw_dir / f"cpu-pair{p}.json"
        cuda_path = raw_dir / f"cuda-pair{p}.json"
        cpu = _load_json(cpu_path)
        cuda = _load_json(cuda_path)
        runs_cpu.append(cpu)
        runs_cuda.append(cuda)
        cpu_rate = float(cpu["measured"]["plies_per_s"])
        cuda_rate = float(cuda["measured"]["plies_per_s"])
        paired.append(
            {
                "pair": p,
                "cpu_json": str(cpu_path),
                "cuda_json": str(cuda_path),
                "seed": cpu["environment"]["workload"]["seed"],
                "cpu_plies_per_s": cpu_rate,
                "cuda_plies_per_s": cuda_rate,
                "ratio_cuda_over_cpu": (cuda_rate / cpu_rate) if cpu_rate else None,
                "cpu_games_per_hour": cpu["measured"]["games_per_hour"],
                "cuda_games_per_hour": cuda["measured"]["games_per_hour"],
                "cpu_move_median_ms": cpu["measured"]["move_latency_ms"].get("median"),
                "cuda_move_median_ms": cuda["measured"]["move_latency_ms"].get("median"),
                "cpu_move_p90_ms": cpu["measured"]["move_latency_ms"].get("p90"),
                "cuda_move_p90_ms": cuda["measured"]["move_latency_ms"].get("p90"),
                "cpu_terminations": cpu["measured"].get("termination_counts"),
                "cuda_terminations": cuda["measured"].get("termination_counts"),
            }
        )

    cpu_rates = [x["cpu_plies_per_s"] for x in paired]
    cuda_rates = [x["cuda_plies_per_s"] for x in paired]
    boot = _bootstrap_ratio_ci(cpu_rates, cuda_rates)

    def _median_metric(runs: list[dict], key: str) -> float | None:
        values = [
            float(r["measured"]["move_latency_ms"][key])
            for r in runs
            if key in r["measured"].get("move_latency_ms", {})
        ]
        return float(statistics.median(values)) if values else None

    cpu_median_lat = _median_metric(runs_cpu, "median")
    cuda_median_lat = _median_metric(runs_cuda, "median")
    cpu_p90_lat = _median_metric(runs_cpu, "p90")
    cuda_p90_lat = _median_metric(runs_cuda, "p90")
    latency_median_ratio = (
        cuda_median_lat / cpu_median_lat
        if cpu_median_lat is not None and cuda_median_lat is not None and cpu_median_lat > 0
        else float("inf")
    )
    latency_p90_ratio = (
        cuda_p90_lat / cpu_p90_lat
        if cpu_p90_lat is not None and cuda_p90_lat is not None and cpu_p90_lat > 0
        else float("inf")
    )

    cpu_terms = _termination_shares(runs_cpu)
    cuda_terms = _termination_shares(runs_cuda)
    keys = (set(cpu_terms) | set(cuda_terms)) - {"__total__"}
    max_shift = max((abs(cpu_terms.get(k, 0.0) - cuda_terms.get(k, 0.0)) for k in keys), default=0.0) * 100.0

    cpu_len = _median_game_length(runs_cpu)
    cuda_len = _median_game_length(runs_cuda)
    length_ratio = cuda_len / cpu_len if cpu_len else float("inf")

    correctness = {
        "zero_illegal_moves": all(r["measured"]["illegal_moves"] == 0 for r in runs_cpu + runs_cuda),
        "zero_errors": all(not r["measured"]["errors"] for r in runs_cpu + runs_cuda),
        "zero_contract_a_failures": all(
            not [
                e
                for e in r["measured"]["errors"]
                if "Evaluator" in str(e.get("detail", "")) or "generation" in str(e.get("detail", ""))
            ]
            for r in runs_cpu + runs_cuda
        ),
        "all_games_complete": all(
            r["checks"]["measured_games_completed"] and r["checks"]["warmup_completed"] for r in runs_cpu + runs_cuda
        ),
        "all_checks_ok": all(r["checks"]["ok"] for r in runs_cpu + runs_cuda),
    }

    criteria = {
        "median_ratio_ge_1_20": boot["median"] >= 1.20,
        "bootstrap_lower_gt_1_05": boot["ci95_low"] > 1.05,
        "consistency_ge_4_of_5": boot["consistency_gt_1_10"] >= 4,
        "latency_median_le_1_10x": latency_median_ratio <= 1.10,
        "latency_p90_le_1_25x": latency_p90_ratio <= 1.25,
        "correctness": all(correctness.values()),
        "termination_shift_le_20pp": max_shift <= 20.0,
        "median_game_length_le_1_25x": length_ratio <= 1.25,
    }
    cuda_clearly_better = all(criteria.values())

    matched = {}
    for r in runs_cpu + runs_cuda:
        w = r["environment"]["workload"]
        matched.setdefault("checkpoint_sha256", set()).add(r["environment"]["checkpoint"]["sha256"])
        matched.setdefault("reads", set()).add(w["num_reads"])
        matched.setdefault("batch_size", set()).add(w["batch_size"])
        matched.setdefault("move_cap", set()).add(w["game_move_limit"])
        matched.setdefault("threads", set()).add(r["environment"]["workers"]["torch_threads"])
        matched.setdefault("precision", set()).add(json.dumps(r["environment"]["precision"], sort_keys=True))
    matched = {k: sorted(str(x) for x in v) for k, v in matched.items()}
    matched_ok = all(len(v) == 1 for v in matched.values())

    def _measurement_summary(runs: list[dict]) -> dict:
        plies = sum(int(x) for r in runs for x in r["measured"].get("game_lengths", []))
        tt_hits = _sum_metric(runs, "tt_hits")
        tt_policy_hits = _sum_metric(runs, "tt_policy_hits")
        reuse = _sum_metric(runs, "subtree_reuse_events")
        return {
            "plies": plies,
            "games": sum(int(r["measured"].get("games", 0)) for r in runs),
            "inference_calls": _sum_metric(runs, "inference_calls"),
            "inference_positions": _sum_metric(runs, "inference_positions"),
            "batch_histogram": _sum_batch_histograms(runs),
            "tt_hits": tt_hits,
            "tt_policy_hits": tt_policy_hits,
            "tt_hits_per_ply": (tt_hits / plies) if plies else 0.0,
            "subtree_reuse_events": reuse,
            "subtree_reuse_per_ply": (reuse / plies) if plies else 0.0,
            "handle_construction_count": _sum_metric(runs, "handle_construction_count"),
            "fingerprint_calls": _sum_metric(runs, "fingerprint_calls"),
        }

    def _overhead_summary(runs: list[dict]) -> dict:
        return {
            "setup_ms_median": float(statistics.median(r["setup"]["setup_total_ms"] for r in runs)),
            "process_wall_ms_median": float(statistics.median(r["process_wall_ms"] for r in runs)),
            "handle_ms_median": _median_run_metric(runs, "handle_construction_ms_total"),
            "fingerprint_ms_median": _median_run_metric(runs, "fingerprint_ms_total"),
            "handle_ms_per_game_median": float(
                statistics.median(
                    r["measured"]["handle_construction_ms_total"] / max(1, r["measured"]["games"]) for r in runs
                )
            ),
            "fingerprint_ms_per_handle_median": _median_run_metric(runs, "fingerprint_ms_per_handle"),
        }

    payload = {
        "schema": SCHEMA,
        "created_utc": _now_iso(),
        "preregistration": {
            "path": str(PREREGISTRATION),
            "sha256": _sha256(PREREGISTRATION) if PREREGISTRATION.exists() else None,
        },
        "settings": {
            "checkpoint": args.checkpoint,
            "seed": args.seed,
            "pairs": pairs,
            "games_per_run": args.games,
            "warmup_games": args.warmup_games,
            "reads": args.reads,
            "batch_size": args.batch_size,
            "max_fullmoves": args.max_fullmoves,
            "threads": args.threads,
        },
        "matched_settings": {"values": matched, "ok": matched_ok},
        "runs": {
            "cpu": [
                {
                    "label": r["label"],
                    "json": str(raw_dir / f"cpu-pair{i}.json"),
                    "plies_per_s": r["measured"]["plies_per_s"],
                    "games_per_hour": r["measured"]["games_per_hour"],
                    "move_latency_ms": r["measured"]["move_latency_ms"],
                    "inference_calls": r["measured"]["inference_calls"],
                    "inference_positions": r["measured"]["inference_positions"],
                    "batch_histogram": r["measured"]["batch_sizes"]["histogram"],
                    "tt_hits": r["measured"]["tt_hits"],
                    "tt_hits_per_ply": r["measured"]["tt_hits_per_ply"],
                    "subtree_reuse_events": r["measured"]["subtree_reuse_events"],
                    "handle_construction_count": r["measured"]["handle_construction_count"],
                    "handle_construction_ms_total": r["measured"]["handle_construction_ms_total"],
                    "fingerprint_calls": r["measured"]["fingerprint_calls"],
                    "fingerprint_ms_total": r["measured"]["fingerprint_ms_total"],
                    "game_lengths": r["measured"]["game_lengths"],
                    "terminations": r["measured"]["termination_counts"],
                    "setup_ms": r["setup"]["setup_total_ms"],
                    "warmup_wall_ms": r["warmup"]["game_wall_ms"],
                    "end_to_end_ms": r["measured"]["workspace"]["end_to_end_ms"],
                    "checks_ok": r["checks"]["ok"],
                }
                for i, r in enumerate(runs_cpu)
            ],
            "cuda": [
                {
                    "label": r["label"],
                    "json": str(raw_dir / f"cuda-pair{i}.json"),
                    "plies_per_s": r["measured"]["plies_per_s"],
                    "games_per_hour": r["measured"]["games_per_hour"],
                    "move_latency_ms": r["measured"]["move_latency_ms"],
                    "inference_calls": r["measured"]["inference_calls"],
                    "inference_positions": r["measured"]["inference_positions"],
                    "batch_histogram": r["measured"]["batch_sizes"]["histogram"],
                    "tt_hits": r["measured"]["tt_hits"],
                    "tt_hits_per_ply": r["measured"]["tt_hits_per_ply"],
                    "subtree_reuse_events": r["measured"]["subtree_reuse_events"],
                    "handle_construction_count": r["measured"]["handle_construction_count"],
                    "handle_construction_ms_total": r["measured"]["handle_construction_ms_total"],
                    "fingerprint_calls": r["measured"]["fingerprint_calls"],
                    "fingerprint_ms_total": r["measured"]["fingerprint_ms_total"],
                    "game_lengths": r["measured"]["game_lengths"],
                    "terminations": r["measured"]["termination_counts"],
                    "setup_ms": r["setup"]["setup_total_ms"],
                    "warmup_wall_ms": r["warmup"]["game_wall_ms"],
                    "end_to_end_ms": r["measured"]["workspace"]["end_to_end_ms"],
                    "checks_ok": r["checks"]["ok"],
                }
                for i, r in enumerate(runs_cuda)
            ],
        },
        "measurement": {
            "cpu": _measurement_summary(runs_cpu),
            "cuda": _measurement_summary(runs_cuda),
        },
        "overhead": {
            "cpu": _overhead_summary(runs_cpu),
            "cuda": _overhead_summary(runs_cuda),
        },
        "games": {
            "cpu": {
                "lengths": [x for r in runs_cpu for x in r["measured"].get("game_lengths", [])],
                "terminations": dict(_termination_shares(runs_cpu)),
                "results": _sum_counts(runs_cpu, "result_counts"),
            },
            "cuda": {
                "lengths": [x for r in runs_cuda for x in r["measured"].get("game_lengths", [])],
                "terminations": dict(_termination_shares(runs_cuda)),
                "results": _sum_counts(runs_cuda, "result_counts"),
            },
        },
        "thread_sweep": _thread_sweep(raw_dir, int(args.threads)),
        "paired": paired,
        "bootstrap": boot,
        "latency": {
            "cpu_median_ms": cpu_median_lat,
            "cuda_median_ms": cuda_median_lat,
            "median_ratio": latency_median_ratio,
            "cpu_p90_ms": cpu_p90_lat,
            "cuda_p90_ms": cuda_p90_lat,
            "p90_ratio": latency_p90_ratio,
        },
        "game_length": {
            "cpu_median_plies": cpu_len,
            "cuda_median_plies": cuda_len,
            "ratio": length_ratio,
        },
        "termination_mix": {
            "cpu": cpu_terms,
            "cuda": cuda_terms,
            "max_shift_pp": max_shift,
        },
        "correctness": correctness,
        "criteria": criteria,
        "cuda_clearly_better": bool(cuda_clearly_better),
        "decision": (
            "implement availability-based policy"
            if cuda_clearly_better
            else "do not implement automatic performance-based switching; report inconclusive/workload-dependent"
        ),
        "environment": {"cpu": runs_cpu[0]["environment"], "cuda": runs_cuda[0]["environment"]},
    }
    _write_json(out_path, payload)
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--reads", type=int, default=DEFAULT_READS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--max-fullmoves", type=int, default=DEFAULT_MAX_FULLMOVES)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one arm")
    _add_common(run)
    run.add_argument("--device", default="auto")
    run.add_argument("--threads", type=int, required=True)
    run.add_argument("--games", type=int, default=DEFAULT_GAMES)
    run.add_argument("--warmup-games", type=int, default=DEFAULT_WARMUP)
    run.add_argument("--label", required=True)
    run.add_argument("--json", required=True)

    sweep = sub.add_parser("sweep", help="CPU thread sweep")
    _add_common(sweep)
    sweep.add_argument("--out-dir", required=True)

    matrix = sub.add_parser("matrix", help="alternating paired CPU/CUDA matrix + aggregate")
    _add_common(matrix)
    matrix.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
    matrix.add_argument("--games", type=int, default=DEFAULT_GAMES)
    matrix.add_argument("--warmup-games", type=int, default=DEFAULT_WARMUP)
    matrix.add_argument("--threads", type=int, default=None, help="skip sweep and force this CPU/CUDA thread count")
    matrix.add_argument("--out-dir", required=True)
    matrix.add_argument("--aggregate-name", default="aggregate.json")

    agg = sub.add_parser("aggregate", help="recompute aggregate from raw pair JSONs")
    _add_common(agg)
    agg.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
    agg.add_argument("--games", type=int, default=DEFAULT_GAMES)
    agg.add_argument("--warmup-games", type=int, default=DEFAULT_WARMUP)
    agg.add_argument("--threads", type=int, required=True)
    agg.add_argument("--out-dir", required=True)
    agg.add_argument("--aggregate-name", default="aggregate.json")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve() if getattr(args, "out_dir", None) else None

    if args.command == "run":
        payload = _run_one(args)
        json_path = Path(args.json)
        _write_json(json_path, payload)
        m = payload["measured"]
        print(
            f"[run] {args.label} device={payload['environment']['device']['resolved']} "
            f"plies/s={m['plies_per_s']:.2f} games/h={m['games_per_hour']:.2f} "
            f"move_med_ms={m['move_latency_ms'].get('median', 0):.2f} "
            f"checks_ok={payload['checks']['ok']} -> {json_path}",
            flush=True,
        )
        return 0 if payload["checks"]["ok"] else 2

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "sweep":
        sweep = _thread_sweep(args, raw_dir)
        path = out_dir / "sweep.json"
        _write_json(path, {"schema": SCHEMA, "sweep": sweep})
        print(f"[sweep] selected threads={sweep['selected_threads']} -> {path}", flush=True)
        return 0

    if args.command == "matrix":
        if args.threads is None:
            sweep = _thread_sweep(args, raw_dir)
            _write_json(out_dir / "sweep.json", {"schema": SCHEMA, "sweep": sweep})
            threads = sweep["selected_threads"]
            print(f"[matrix] sweep selected CPU threads={threads}", flush=True)
        else:
            threads = args.threads
            _write_json(
                out_dir / "sweep.json",
                {"schema": SCHEMA, "sweep": {"skipped": True, "selected_threads": threads}},
            )
        args.threads = threads
        for pair in range(int(args.pairs)):
            seed = int(args.seed) + pair
            order = ("cpu", "cuda") if pair % 2 == 0 else ("cuda", "cpu")
            for device in order:
                label = f"{device}-pair{pair}"
                path = raw_dir / f"{label}.json"
                _run_child(
                    checkpoint=args.checkpoint,
                    device=device,
                    threads=threads,
                    seed=seed,
                    games=args.games,
                    warmup_games=args.warmup_games,
                    reads=args.reads,
                    batch_size=args.batch_size,
                    max_fullmoves=args.max_fullmoves,
                    label=label,
                    json_path=path,
                )
        out_path = out_dir / args.aggregate_name
        agg = _aggregate(args, raw_dir, out_path)
        print(
            f"[matrix] cuda_clearly_better={agg['cuda_clearly_better']} "
            f"median_ratio={agg['bootstrap']['median']:.3f} "
            f"ci_low={agg['bootstrap']['ci95_low']:.3f} -> {out_path}",
            flush=True,
        )
        return 0

    if args.command == "aggregate":
        out_path = out_dir / args.aggregate_name
        agg = _aggregate(args, raw_dir, out_path)
        print(
            f"[aggregate] cuda_clearly_better={agg['cuda_clearly_better']} -> {out_path}",
            flush=True,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
