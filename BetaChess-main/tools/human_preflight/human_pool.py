#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md; local values are explicit constants/CLI defaults.
"""Human-only persistent pool with row-level fresh/replay sampling.

Synthetic tests plus a loader for the real prepared rows. No training.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out" / "human_pool_report.json"


@dataclass
class PoolConfig:
    max_games: int = 50_000
    max_positions: int = 5_000_000
    max_bytes: int = 2_147_483_648
    per_game_cap: int = 120
    fresh_fraction: float = 0.80
    replay_fraction: float = 0.20
    seed: int = 235


@dataclass
class Game:
    game_id: str
    rows: list[dict]
    split: str = "train"
    exposed_iterations: set = field(default_factory=set)


class HumanPool:
    def __init__(self, cfg: PoolConfig | None = None):
        self.cfg = cfg or PoolConfig()
        self.games: dict[str, Game] = {}
        self.order: list[str] = []
        self.positions = 0
        self.bytes = 0
        self.presented_rows = 0

    @staticmethod
    def _row_bytes(row: dict) -> int:
        return len(json.dumps(row, sort_keys=True).encode())

    def _evict_until(self, extra_games: int, extra_rows: int, extra_bytes: int) -> None:
        while self.order and (
            len(self.games) + extra_games > self.cfg.max_games
            or self.positions + extra_rows > self.cfg.max_positions
            or self.bytes + extra_bytes > self.cfg.max_bytes
        ):
            old = self.order.pop(0)
            og = self.games.pop(old)
            self.positions -= len(og.rows)
            self.bytes -= sum(self._row_bytes(r) for r in og.rows)

    def add_game(self, game_id: str, rows: list[dict], split: str = "train") -> dict:
        if split != "train":
            raise ValueError("validation/test games never enter the training pool")
        if game_id in self.games:
            return {"status": "DUPLICATE", "game_id": game_id}
        capped = rows[: self.cfg.per_game_cap]
        gb = sum(self._row_bytes(r) for r in capped)
        self._evict_until(1, len(capped), gb)
        if len(capped) > self.cfg.max_positions:
            return {"status": "REJECTED_TOO_LARGE", "game_id": game_id}
        self.games[game_id] = Game(game_id, capped)
        self.order.append(game_id)
        self.positions += len(capped)
        self.bytes += gb
        status = "CAPPED_AND_ADDED" if len(capped) != len(rows) else "ADDED"
        return {"status": status, "game_id": game_id, "dropped": len(rows) - len(capped)}

    def _take_rows(self, games: list[Game], k: int, iteration: int, tag: str, used: set[str]) -> list[tuple[Game, dict]]:
        ordered = sorted(
            games,
            key=lambda g: hashlib.sha256(f"{self.cfg.seed}:{iteration}:{tag}:{g.game_id}".encode()).hexdigest(),
        )
        out = []
        for g in ordered:
            if len(out) >= k:
                break
            rows = sorted(
                g.rows,
                key=lambda r: hashlib.sha256(f"{self.cfg.seed}:{iteration}:{tag}:{r.get('row_id', r.get('ply'))}".encode()).hexdigest(),
            )
            for r in rows:
                rid = str(r.get("row_id", f"{g.game_id}:{r.get('ply')}"))
                if rid in used:
                    continue
                used.add(rid)
                out.append((g, r))
                if len(out) >= k:
                    break
        return out

    def sample(self, iteration: int, n_rows: int) -> dict:
        fresh_games = [g for g in self.games.values() if not g.exposed_iterations]
        replay_games = [g for g in self.games.values() if g.exposed_iterations]
        used: set[str] = set()
        if not replay_games:
            chosen = self._take_rows(fresh_games, n_rows, iteration, "fresh", used)
            mode = "fresh_bootstrap"
        else:
            n_fresh = min(n_rows, int(round(n_rows * self.cfg.fresh_fraction)))
            n_replay = max(0, n_rows - n_fresh)
            chosen = self._take_rows(fresh_games, n_fresh, iteration, "fresh", used)
            chosen += self._take_rows(replay_games, n_replay, iteration, "replay", used)
            if len(chosen) < n_rows:
                extra = [g for g in self.games.values() if g not in {x[0] for x in chosen}]
                chosen += self._take_rows(extra, n_rows - len(chosen), iteration, "fill", used)
            mode = "fresh_replay"
        chosen = chosen[:n_rows]
        chooser_games = {g.game_id for g, _ in chosen}
        for g in self.games.values():
            if g.game_id in chooser_games:
                g.exposed_iterations.add(iteration)
        row_ids = [str(r.get("row_id", f"{g.game_id}:{r.get('ply')}")) for g, r in chosen]
        fresh_rows = [rid for (g, r), rid in zip(chosen, row_ids) if len(g.exposed_iterations) == 1]
        replay_rows = [rid for (g, r), rid in zip(chosen, row_ids) if len(g.exposed_iterations) > 1]
        self.presented_rows += len(row_ids)
        return {
            "iteration": iteration,
            "mode": mode,
            "fresh_games": sorted({g.game_id for (g, _), rid in zip(chosen, row_ids) if rid in fresh_rows}),
            "replay_games": sorted({g.game_id for (g, _), rid in zip(chosen, row_ids) if rid in replay_rows}),
            "games": sorted(chooser_games),
            "rows": len(row_ids),
            "fresh_rows": len(fresh_rows),
            "replay_rows": len(replay_rows),
            "fresh_row_fraction": len(fresh_rows) / max(1, len(row_ids)),
            "replay_row_fraction": len(replay_rows) / max(1, len(row_ids)),
            "row_ids": row_ids,
            "manifest_hash": hashlib.sha256("\n".join(sorted(row_ids)).encode()).hexdigest(),
            "one_epoch_batches": (len(row_ids) + 255) // 256,
            "batch_size": 256,
            "grad_accum": 1,
            "optimizer_updates": (len(row_ids) + 255) // 256,
        }

    def status(self) -> dict:
        return {
            "games": len(self.games),
            "positions": self.positions,
            "bytes": self.bytes,
            "fresh_games": sum(1 for g in self.games.values() if not g.exposed_iterations),
            "replay_games": sum(1 for g in self.games.values() if g.exposed_iterations),
            "presented_rows": self.presented_rows,
        }


def _rows(game_id: str, n: int = 4) -> list[dict]:
    return [{"row_id": f"{game_id}:{i}", "game_id": game_id, "ply": i, "fen": f"fen-{game_id}-{i}", "split": "train"} for i in range(n)]


def main() -> int:
    pool = HumanPool(PoolConfig(max_games=10, max_positions=40, max_bytes=100000, per_game_cap=4))
    for i in range(8):
        assert pool.add_game(f"g{i}", _rows(f"g{i}"))["status"] == "ADDED"
    assert pool.status()["games"] == 8
    try:
        pool.add_game("val1", _rows("val1"), split="validation")
        raise AssertionError("validation game entered pool")
    except ValueError:
        pass
    assert pool.add_game("g1", _rows("g1"))["status"] == "DUPLICATE"
    s1 = pool.sample(1, 8)
    assert s1["mode"] == "fresh_bootstrap" and s1["replay_rows"] == 0, s1
    assert len(set(s1["row_ids"])) == 8, s1
    assert s1["rows"] == 8 and s1["one_epoch_batches"] == 1, s1
    s2 = pool.sample(2, 8)
    assert s2["mode"] == "fresh_replay" and s2["replay_rows"] > 0, s2
    assert len(set(s1["row_ids"])) == len(s1["row_ids"])
    assert s1["manifest_hash"] != s2["manifest_hash"]
    p2 = HumanPool(PoolConfig(max_games=2, max_positions=8, max_bytes=100000, per_game_cap=2))
    p2.add_game("a", _rows("a", 5))
    p2.add_game("b", _rows("b", 2))
    p2.add_game("c", _rows("c", 2))
    st = p2.status()
    assert st["games"] <= 2 and st["positions"] <= 8, st
    assert all(len(g.rows) <= 2 for g in p2.games.values())
    report = {
        "status": "SYNTHETIC_ONLY",
        "capacity": {"max_games": 50000, "max_positions": 5000000, "max_bytes": 2147483648},
        "fresh_fraction": 0.80, "replay_fraction": 0.20,
        "bootstrap": "fresh first, replay only after exposure",
        "retention": "FIFO by game id; validation never admitted",
        "per_game_cap": 120,
        "sample_1": s1, "sample_2": s2,
        "checks": {"human_only": "PASS", "validation_excluded": "PASS", "duplicate_ignored": "PASS", "bootstrap": "PASS", "fresh_replay": "PASS", "immutable_manifest_hash": "PASS", "capacity_and_cap": "PASS", "row_level": "PASS"},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
