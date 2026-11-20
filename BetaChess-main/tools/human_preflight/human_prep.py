#!/usr/bin/env python3
"""Bounded human PGN admission/split implementation with synthetic tests.

No real human input is available.  This module is the standalone component;
the integration interface is `prepare_games(pgn_texts, config)` returning
immutable manifests and row descriptors.  It does not touch datasets/.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.pgn
import chess.variant

OUT = Path(__file__).resolve().parent / "out" / "human_prep_report.json"
MANIFEST = Path(__file__).resolve().parent / "manifests" / "human_blocked_manifest.json"
BOT_IDS = {"variantsbot", "torombot", "anti-bot"}
BOT_TITLES = {"BOT"}


@dataclass
class Config:
    max_games: int = 50_000
    max_positions: int = 5_000_000
    max_bytes: int = 2_147_483_648
    per_game_cap: int = 120
    min_average_rating: int = 1500
    train_fraction: float = 0.85
    split_salt: str = "antichess-preflight-v1"


@dataclass
class Counters:
    games_seen: int = 0
    games_accepted: int = 0
    games_rejected: int = 0
    games_duplicate: int = 0
    bot_vs_bot: int = 0
    human_vs_bot: int = 0
    positions_seen: int = 0
    bytes_seen: int = 0
    bot_mover_positions_rejected: int = 0
    positions_accepted: int = 0
    positions_capped: int = 0
    reasons: dict = field(default_factory=lambda: {})

    def reject(self, reason: str) -> None:
        self.games_rejected += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1


def _is_antichess(headers) -> bool:
    return "antichess" in (headers.get("Variant", "") + " " + headers.get("Event", "")).lower()


def _time_control(headers) -> tuple[int, int] | None:
    raw = headers.get("TimeControl", "")
    m = re.fullmatch(r"(\d+)\+(\d+)", raw)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _rating(headers, color: str) -> int | None:
    raw = headers.get(f"{color}Elo", "")
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _is_bot(headers, color: str) -> bool:
    name = headers.get(color, "").strip().lower()
    title = headers.get(f"{color}Title", "").strip().upper()
    return title in BOT_TITLES or name in BOT_IDS


def _result_wdl(result: str, side_to_move: bool) -> int | None:
    if result == "1-0":
        return 1 if side_to_move else -1
    if result == "0-1":
        return -1 if side_to_move else 1
    if result == "1/2-1/2":
        return 0
    return None


def _game_split(game_id: str, cfg: Config) -> str:
    h = int(hashlib.sha256(f"{cfg.split_salt}:{game_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if h < cfg.train_fraction else "validation"


def _even_sample(items: list, cap: int) -> list:
    if len(items) <= cap:
        return items
    idx = [round(i * (len(items) - 1) / (cap - 1)) for i in range(cap)]
    return [items[i] for i in sorted(set(idx))]


def prepare_games(pgn_texts: list[str], cfg: Config | None = None) -> dict:
    cfg = cfg or Config()
    counters = Counters()
    seen_games = set()
    rows = []
    splits = {"train": set(), "validation": set()}
    for pgn_text in pgn_texts:
        counters.games_seen += 1
        counters.bytes_seen += len(pgn_text.encode())
        if counters.bytes_seen > cfg.max_bytes:
            counters.reject("MAX_BYTES")
            break
        if counters.games_seen > cfg.max_games:
            counters.reject("MAX_GAMES")
            break
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None or game.errors:
            counters.reject("INVALID_PGN")
            continue
        headers = game.headers
        if not _is_antichess(headers):
            counters.reject("NOT_ANTICHESS")
            continue
        tc = _time_control(headers)
        if tc is None:
            counters.reject("MISSING_OR_INVALID_TIMECONTROL")
            continue
        if tc[0] < 30:
            counters.reject("HYPERBULLET_OR_ULTRABULLET")
            continue
        wr = _rating(headers, "White")
        br = _rating(headers, "Black")
        if wr is None or br is None:
            counters.reject("MISSING_RATING")
            continue
        if (wr + br) / 2 < cfg.min_average_rating:
            counters.reject("AVERAGE_RATING_BELOW_1500")
            continue
        white_bot = _is_bot(headers, "White")
        black_bot = _is_bot(headers, "Black")
        if white_bot and black_bot:
            counters.bot_vs_bot += 1
            counters.reject("BOT_VS_BOT")
            continue
        game_id = headers.get("GameId") or hashlib.sha256(pgn_text.encode()).hexdigest()[:16]
        if game_id in seen_games:
            counters.games_duplicate += 1
            counters.reject("DUPLICATE_GAME_ID")
            continue
        seen_games.add(game_id)
        if white_bot or black_bot:
            counters.human_vs_bot += 1

        board = chess.variant.AntichessBoard()
        game_rows = []
        for ply, move in enumerate(game.mainline_moves(), start=1):
            counters.positions_seen += 1
            try:
                ac_move = board.parse_uci(move.uci())
                if ac_move not in board.legal_moves:
                    raise ValueError("illegal")
            except Exception:
                counters.reject("ILLEGAL_ANTICHESS_MOVE")
                game_rows = []
                break
            side_white = board.turn == chess.WHITE
            mover_bot = white_bot if side_white else black_bot
            if mover_bot:
                counters.bot_mover_positions_rejected += 1
                board.push(ac_move)
                continue
            game_rows.append(
                {
                    "game_id": game_id,
                    "ply": ply,
                    "fen": board.fen(),
                    "side_to_move": "white" if side_white else "black",
                    "mover": headers.get("White" if side_white else "Black"),
                    "mover_rating": wr if side_white else br,
                    "opponent_is_bot": black_bot if side_white else white_bot,
                    "uci": ac_move.uci(),
                    "wdl_stm": _result_wdl(headers.get("Result", "*"), side_white),
                    "split": _game_split(game_id, cfg),
                }
            )
            board.push(ac_move)
        if not game_rows:
            counters.reject("NO_HUMAN_POSITIONS")
            continue
        if len(game_rows) > cfg.per_game_cap:
            counters.positions_capped += len(game_rows) - cfg.per_game_cap
            game_rows = _even_sample(game_rows, cfg.per_game_cap)
        split = game_rows[0]["split"]
        splits[split].add(game_id)
        counters.games_accepted += 1
        counters.positions_accepted += len(game_rows)
        rows.extend(game_rows)
        if counters.positions_accepted > cfg.max_positions:
            counters.reject("MAX_POSITIONS")
            break
    return {
        "status": "SYNTHETIC_ONLY_NO_APPROVED_HUMAN_INPUT",
        "counters": counters.__dict__,
        "splits": {k: sorted(v) for k, v in splits.items()},
        "rows": rows,
        "manifest": {
            "row_count": len(rows),
            "train_games": len(splits["train"]),
            "validation_games": len(splits["validation"]),
            "split_before_extraction": True,
            "mover_bot_rows_excluded": counters.bot_mover_positions_rejected,
            "human_vs_bot_rows_flagged": sum(1 for r in rows if r["opponent_is_bot"]),
        },
    }


def _pgn(white="Alice", black="Bob", wr=1600, br=1700, tc="180+0", result="1-0",
         wtitle="", btitle="", gid="g1", moves="1. Nf3 Nf6 2. Ng1 Ng8 *"):
    lines = [
        '[Event "rated variant:antichess game"]',
        '[Variant "Antichess"]',
        f'[White "{white}"]', f'[Black "{black}"]',
        f'[WhiteElo "{wr}"]', f'[BlackElo "{br}"]',
        f'[WhiteTitle "{wtitle}"]', f'[BlackTitle "{btitle}"]',
        f'[TimeControl "{tc}"]', f'[Result "{result}"]', f'[GameId "{gid}"]',
    ]
    return "\n".join(lines) + "\n\n" + moves


def main() -> int:
    base = _pgn()
    human_vs_bot = _pgn(black="ToromBot", btitle="BOT", gid="g2")
    bot_vs_bot = _pgn(white="ToromBot", black="anti-bot", wtitle="BOT", btitle="BOT", gid="g3")
    low = _pgn(wr=1200, br=1300, gid="g4")
    hyper = _pgn(tc="15+0", gid="g5")
    dup = _pgn(gid="g1")

    result = prepare_games([base, human_vs_bot, bot_vs_bot, low, hyper, dup])
    c = result["counters"]
    assert c["games_seen"] == 6
    assert c["games_accepted"] == 2, c
    assert c["bot_vs_bot"] == 1
    assert c["human_vs_bot"] == 1
    assert c["games_duplicate"] == 1
    assert c["reasons"].get("BOT_VS_BOT") == 1
    assert c["reasons"].get("AVERAGE_RATING_BELOW_1500") == 1
    assert c["reasons"].get("HYPERBULLET_OR_ULTRABULLET") == 1
    assert c["reasons"].get("DUPLICATE_GAME_ID") == 1
    assert all(r["mover"] != "ToromBot" for r in result["rows"])
    assert any(r["opponent_is_bot"] for r in result["rows"])
    train, val = set(result["splits"]["train"]), set(result["splits"]["validation"])
    assert not (train & val), "game split overlap"
    for r in result["rows"]:
        assert (r["split"] == "train") == (r["game_id"] in train)

    # Per-game cap and mover-level exclusion.
    capped = prepare_games([_pgn(moves="1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 *", gid="cap")], Config(per_game_cap=2))
    assert len(capped["rows"]) == 2, capped["rows"]

    report = {
        "status": result["status"],
        "counters": c,
        "manifest": result["manifest"],
        "checks": {
            "average_rating": "PASS",
            "hyperbullet_rejected": "PASS",
            "bot_mover_rows_excluded": "PASS",
            "bot_vs_bot_rejected": "PASS",
            "human_vs_bot_flagged": "PASS",
            "duplicate_game_id_rejected": "PASS",
            "game_split_disjoint": "PASS",
            "per_game_cap": "PASS",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    blocked = {
        "status": "BLOCKED_NO_APPROVED_HUMAN_INPUT",
        "manifest_version": "antichess-human-v1",
        "input_paths": [],
        "input_hashes": [],
        "max_games": 50000,
        "max_positions": 5000000,
        "max_bytes": 2147483648,
        "rows": 0,
        "train_games": 0,
        "validation_games": 0,
        "filters": {
            "variant": "antichess",
            "min_average_rating": 1500,
            "exclude_initial_seconds_below": 30,
            "bot_mover_rows": "excluded",
            "bot_vs_bot": "rejected",
            "game_split_before_extraction": True,
        },
        "rejection_counts": {},
        "request": "Provide approved Antichess human PGN/export path and permission; no download performed.",
    }
    MANIFEST.write_text(json.dumps(blocked, indent=2) + "\n")
    for split in ("train", "validation"):
        m = dict(blocked, split=split, games=[], game_ids=[], row_identities=[])
        p = MANIFEST.parent / f"human_{split}_manifest.json"
        p.write_text(json.dumps(m, indent=2) + "\n")
        (MANIFEST.parent / f"human_{split}_manifest.sha256").write_text(
            hashlib.sha256(p.read_bytes()).hexdigest() + "\n"
        )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
