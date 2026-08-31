"""Self-play game-quality gate — Phase 1: tag-only telemetry.

Observability first, filtering never (in this phase). When the gate is
disabled or in ``tag_only`` mode, self-play behavior, training, shards, and
evaluation are unchanged: every game is still played to its natural end and
every position still reaches the training shard. The gate only RECORDS a
per-game quality record and a per-worker aggregate.

Correctness conventions (the reason this module exists is precision):

* **Ply counting.** The self-play loop increments ``game_moves`` exactly once
  per ``board.push``, so it is the authoritative PLY counter. python-chess's
  ``fullmove_number`` counts full moves (~half of plies) and must never be used
  as a ply count.

* **Threefold event.** The loop terminates when ``terminal_value(board)``
  (``board.outcome(claim_draw=True)``) returns a draw. python-chess treats a
  threefold as *claimable* when the current position has occurred 3 times OR a
  legal next move would reach a 3rd occurrence
  (``can_claim_threefold_repetition``). Because the loop re-checks the
  condition AFTER each push, ``threefold_detected_ply`` equals the number of
  pushes made when the draw fires — which may be ONE ply before the repeated
  position physically occurs a third time (claim-by-next-move). In this phase
  ``threefold_claimable`` is True exactly when the game ended by a threefold
  terminal draw (the two coincide for terminated games; near-threefold
  detection for non-terminal short games is future work).

* **Position identity.** ``position_key`` is the canonical repetition-equivalence
  key (python-chess ``_transposition_key``: piece placement + side to move +
  castling rights + relevant en-passant), EXCLUDING the halfmove/fullmove
  counters — returning to the same board is not artificially unique. Antichess
  here has no castling and no legal en-passant capture from a doubled pawn, but
  the key is computed generically. ``display_fen`` is kept for human forensics.

* **Classification is orthogonal to filtering.** ``is_short`` and
  ``is_early_threefold`` are REPORT ONLY in tag-only mode: ``accepted_for_training``
  is always True and ``rejection_reason`` is always None. A short decisive
  Antichess variant win is never conflated with a repetition draw.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from typing import Any

import chess

# Mode vocabulary. Only "off" and "tag_only" are implemented in Phase 1.
KNOWN_MODES = ("off", "tag_only", "exclude_train", "early_stop_replace")
IMPLEMENTED_MODES = ("off", "tag_only")
DEGRADED_REASON_UNIMPLEMENTED = "mode_not_implemented"
DEGRADED_REASON_UNKNOWN = "unknown_mode"


# ---------------------------------------------------------------------------
# Mode resolution
# ---------------------------------------------------------------------------


def resolve_mode(gate):
    """Resolve requested -> effective gate mode.

    Returns ``(requested, effective, degraded_reason)``. Unimplemented future
    modes degrade to ``tag_only``: production logs a high-severity warning and
    forces ``mode_effective = "tag_only"`` into every record; development
    (``strict_unimplemented_mode``) raises ``NotImplementedError`` instead so a
    misconfigured run can never silently pretend an aggressive mode is active.
    """
    requested = gate.mode if gate.enabled else "off"
    if requested in IMPLEMENTED_MODES:
        return requested, requested, None
    if requested in KNOWN_MODES:
        if gate.strict_unimplemented_mode:
            raise NotImplementedError(
                f"selfplay_quality_gate.mode={requested!r} is not implemented yet "
                "(only 'off' and 'tag_only' exist in Phase 1); refusing to run"
            )
        return requested, "tag_only", DEGRADED_REASON_UNIMPLEMENTED
    if gate.strict_unimplemented_mode:
        raise ValueError(
                    f"selfplay_quality_gate.mode={requested!r} is not a known mode "
                    f"(known: {sorted(KNOWN_MODES)})"
                )
    return requested, "tag_only", DEGRADED_REASON_UNKNOWN


# ---------------------------------------------------------------------------
# Position identity
# ---------------------------------------------------------------------------


def position_key_raw(board):
    """Canonical repetition-equivalence key (hashable, un-exported API).

    python-chess's ``_transposition_key`` is exactly the repetition identity the
    engine uses for threefold: piece placement + side to move + castling rights
    + relevant en-passant, excluding halfmove/fullmove counters. It is a
    private API, so a public fallback is used if it ever disappears.
    """
    try:
        return board._transposition_key()
    except AttributeError:  # pragma: no cover - version drift fallback
        return (
            board.board_fen(),
            board.turn,
            board.castling_xfen,
            board.ep_square,
        )


def position_key(board, length: int = 16) -> str:
    """Compact stable hex digest of the canonical position key (for storage)."""
    raw = position_key_raw(board)
    return hashlib.sha256(repr(raw).encode()).hexdigest()[:length]


# ---------------------------------------------------------------------------
# Termination classification
# ---------------------------------------------------------------------------


def classify_termination(board, game_move_limit: int) -> str:
    """Specific, never-generic termination reason for a finished self-play game.

    Mirrors the eval-side taxonomy in ``evaluation.arena._classify_termination``
    (``variant_win_white``/``variant_win_black``, ``threefold_repetition``,
    ``stalemate``, ...). ``max_move_cap`` is used when the loop exited because
    ``fullmove_number`` passed ``game_move_limit`` while the game was still
    playable. A threefold draw is detected with ``claim_draw=True``, matching
    the active loop's ``terminal_value``.
    """
    try:
        outcome = board.outcome(claim_draw=True)
    except TypeError:  # pragma: no cover - python-chess API drift
        outcome = board.outcome()
    if outcome is not None:
        if outcome.termination == chess.Termination.VARIANT_WIN:
            return "variant_win_white" if outcome.winner is chess.WHITE else "variant_win_black"
        if outcome.termination == chess.Termination.VARIANT_LOSS:
            return "variant_win_black" if outcome.winner is chess.WHITE else "variant_win_white"
        return outcome.termination.name.lower()

    # outcome() returned None but the variant can still be terminal (the same
    # fallback chain as search.mcts_legacy.terminal_value).
    if board.is_variant_win():
        return "variant_win_white" if board.turn is chess.WHITE else "variant_win_black"
    if board.is_variant_loss():
        return "variant_win_black" if board.turn is chess.WHITE else "variant_win_white"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.fullmove_number > game_move_limit:
        return "max_move_cap"
    return "unknown"


# ---------------------------------------------------------------------------
# Per-game record
# ---------------------------------------------------------------------------


def build_game_record(
    *,
    run_id,
    iteration,
    worker_id,
    game_idx,
    model_hash,
    parent_model_hash,
    search_config_hash,
    start_fen_hash,
    start_source,
    seed,
    shard_id,
    board,
    game_move_limit,
    ply_count,
    unique_positions,
    white_value,
    uci_moves,
    gate,
    mode_requested,
    mode_effective,
    degraded_reason,
):
    """Build the per-game quality record (orthogonal classification).

    ``ply_count`` must be the exact ply counter (``game_moves``). All fields
    are plain JSON-serializable values.
    """
    reason = classify_termination(board, game_move_limit)
    is_threefold = reason == "threefold_repetition"
    return {
        # Traceability metadata (see tools/quality_gate_report.py).
        "run_id": run_id,
        "pipeline_iteration": int(iteration),
        "worker_id": int(worker_id),
        "game_index_attempted": int(game_idx),
        "game_id": f"iter{iteration}_cpu{worker_id}_g{game_idx}",
        "model_hash": model_hash,
        "parent_model_hash": parent_model_hash,
        "search_config_hash": search_config_hash,
        "start_fen_hash": start_fen_hash,
        "start_source": start_source,
        "seed": seed,
        "shard_id": shard_id,
        "mode_requested": mode_requested,
        "mode_effective": mode_effective,
        "degraded_reason": degraded_reason,
        # Position identity (canonical key + human FEN).
        "display_fen": board.fen(),
        "position_key": position_key(board),
        # Orthogonal classification (report-only in tag_only mode).
        "termination_reason": reason,
        "ply_count": int(ply_count),
        "termination_ply": int(ply_count),
        "is_short": int(ply_count) < int(gate.min_game_ply),
        "is_early_threefold": is_threefold and int(ply_count) <= int(gate.early_threefold_max_ply),
        "threefold_claimable": is_threefold,
        "threefold_detected_ply": int(ply_count) if is_threefold else None,
        "unique_position_count": int(len(unique_positions)),
        "repeated_position": int(len(unique_positions)) < int(ply_count),
        # Filtering decision (always accept in tag_only mode).
        "accepted_for_training": True,
        "rejection_reason": None,
        "white_value": float(white_value),
        "uci_moves": [str(m) for m in uci_moves],
    }


# ---------------------------------------------------------------------------
# Per-worker aggregate
# ---------------------------------------------------------------------------


class GameQualityAggregator:
    """In-memory per-worker quality counters; flushed once at worker end.

    Nothing here filters games — it only accumulates the report fields the
    measurement run needs (early-threefold rates, termination histogram, ply
    distribution, unique-position stats, repeated-position rate, warning flags).
    """

    def __init__(self, gate, mode_requested, mode_effective, degraded_reason):
        self._gate = gate
        self._mode_requested = mode_requested
        self._mode_effective = mode_effective
        self._degraded_reason = degraded_reason
        self._attempted = 0
        self._accepted = 0
        self._accepted_positions = 0
        self._rejected_positions = 0
        self._threefold_ply12 = 0
        self._threefold_ply16 = 0
        self._threefold_ply20 = 0
        self._termination_histogram = Counter()
        self._plies: list[int] = []
        self._unique_counts: list[int] = []
        self._games_with_repeat = 0

    def record(self, rec: dict[str, Any]) -> None:
        self._attempted += 1
        if rec["accepted_for_training"]:
            self._accepted += 1
            self._accepted_positions += int(rec["unique_position_count"])
        else:
            self._rejected_positions += int(rec["unique_position_count"])
        if rec["termination_reason"] == "threefold_repetition":
            pc = int(rec["ply_count"])
            if pc <= 12:
                self._threefold_ply12 += 1
            if pc <= 16:
                self._threefold_ply16 += 1
            if pc <= 20:
                self._threefold_ply20 += 1
        self._termination_histogram[rec["termination_reason"]] += 1
        self._plies.append(int(rec["ply_count"]))
        self._unique_counts.append(int(rec["unique_position_count"]))
        if rec.get("repeated_position"):
            self._games_with_repeat += 1

    def _rate(self, numerator: int) -> float:
        return round(numerator / max(1, self._attempted), 6)

    def summary(self) -> dict[str, Any]:
        n = self._attempted
        p50, p90, p99, pmin, pmax, pmean = _percentiles(self._plies)
        rejected_games = n - self._accepted
        return {
            "enabled": bool(self._gate.enabled),
            "mode_requested": self._mode_requested,
            "mode_effective": self._mode_effective,
            "degraded_reason": self._degraded_reason,
            "attempted_games": n,
            "accepted_games": self._accepted,
            "rejected_games": rejected_games,
            "rejected_early_threefold_games": 0,
            "rejected_short_games": 0,
            "accepted_positions": self._accepted_positions,
            "rejected_positions": self._rejected_positions,
            "rejection_rate": round(rejected_games / max(1, n), 6) if n else 0.0,
            "early_threefold_rate_ply12": self._rate(self._threefold_ply12),
            "early_threefold_rate_ply16": self._rate(self._threefold_ply16),
            "early_threefold_rate_ply20": self._rate(self._threefold_ply20),
            "termination_reason_histogram": dict(self._termination_histogram),
            "ply_distribution": {
                "min": pmin,
                "p50": p50,
                "p90": p90,
                "p99": p99,
                "max": pmax,
                "mean": pmean,
            },
            "mean_unique_positions_per_accepted_game": (
                round(self._accepted_positions / max(1, self._accepted), 4) if self._accepted else 0.0
            ),
            "repeated_position_rate": self._rate(self._games_with_repeat),
            "warnings": {
                "warn_threefold_ply12": self._rate(self._threefold_ply12) > self._gate.warn_repetition_rate_ply12,
                "warn_threefold_ply20": self._rate(self._threefold_ply20) > self._gate.warn_repetition_rate_ply20,
                "hold_threefold_rate": self._rate(self._threefold_ply20) > self._gate.hold_repetition_rate,
                "stop_threefold_rate": self._rate(self._threefold_ply20) > self._gate.stop_repetition_rate,
            },
        }


def _percentiles(plies: list[int]):
    if not plies:
        return (None, None, None, None, None, None)
    import numpy as np

    a = np.asarray(plies, dtype=np.float64)
    return (
        float(np.percentile(a, 50)),
        float(np.percentile(a, 90)),
        float(np.percentile(a, 99)),
        float(a.min()),
        float(a.max()),
        float(a.mean()),
    )


# ---------------------------------------------------------------------------
# Identity hashes
# ---------------------------------------------------------------------------


def model_state_hash(net) -> str:
    """Content hash of the network state — stable across workers/processes."""
    h = hashlib.sha256()
    for name, p in net.state_dict().items():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def search_config_hash(params: dict[str, Any]) -> str:
    """Hash of the effective serializable search parameters (as actually used)."""
    serializable = {
        k: v for k, v in params.items() if isinstance(v, (int, float, bool, str, type(None)))
    }
    return hashlib.sha256(json.dumps(serializable, sort_keys=True, default=str).encode()).hexdigest()


def fen_hash(fen: str) -> str:
    return hashlib.sha256(fen.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------


def atomic_write_text(path: str, text: str) -> None:
    """Write ``text`` to ``path`` atomically (tmp + fsync + rename)."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
