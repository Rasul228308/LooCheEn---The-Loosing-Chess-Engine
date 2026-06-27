#!/usr/bin/env python

import argparse
import gzip
import io
import os
from contextlib import contextmanager

import chess
import chess.pgn
import chess.variant
import numpy as np

import encoding


def parse_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def white_result_value(result):
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return -1.0
    return 0.0


def estimated_game_seconds(time_control):
    if not time_control or time_control == "-":
        return None
    if "+" not in time_control:
        return parse_int(time_control, None)

    base, increment = time_control.split("+", 1)
    base_seconds = parse_int(base, None)
    increment_seconds = parse_int(increment, None)
    if base_seconds is None or increment_seconds is None:
        return None
    return base_seconds + 40 * increment_seconds


def game_is_acceptable(game, args):
    headers = game.headers
    if headers.get("Variant", "").lower() != "antichess":
        return False

    result = headers.get("Result", "*")
    if result not in {"1-0", "0-1", "1/2-1/2"}:
        return False

    if args.require_rated and "rated" not in headers.get("Event", "").lower():
        return False

    if args.reject_abnormal:
        termination = headers.get("Termination", "").lower()
        if termination in {"abandoned", "rules infraction", "unterminated"}:
            return False

    white_player = headers.get("White", "")
    black_player = headers.get("Black", "")

    if args.player_whitelist:
        whitelist = {n.strip() for n in args.player_whitelist.split(",") if n.strip()}
        if white_player in whitelist or black_player in whitelist:
            pass
        else:
            white_elo = parse_int(headers.get("WhiteElo"), 0)
            black_elo = parse_int(headers.get("BlackElo"), 0)
            if min(white_elo, black_elo) < args.min_rating:
                return False

            estimated_seconds = estimated_game_seconds(headers.get("TimeControl"))
            if (
                estimated_seconds is not None
                and estimated_seconds < args.min_estimated_game_seconds
            ):
                return False
    else:
        white_elo = parse_int(headers.get("WhiteElo"), 0)
        black_elo = parse_int(headers.get("BlackElo"), 0)
        if min(white_elo, black_elo) < args.min_rating:
            return False

        estimated_seconds = estimated_game_seconds(headers.get("TimeControl"))
        if (
            estimated_seconds is not None
            and estimated_seconds < args.min_estimated_game_seconds
        ):
            return False

    if sum(1 for _ in game.mainline_moves()) < args.min_plies:
        return False

    return True


def game_to_rows(game, policy_weight, value_weight):
    result_value = white_result_value(game.headers.get("Result", "*"))
    board = chess.variant.AntichessBoard()
    rows = []

    for move in game.mainline_moves():
        if move not in board.legal_moves:
            return []

        side_value = result_value if board.turn == chess.WHITE else -result_value
        try:
            move_index = encoding.encode_action(move, board)
        except (ValueError, KeyError):
            return []

        rows.append(
            {
                "state": encoding.encode_board(board),
                "move_index": move_index,
                "value": side_value,
                "source": "lichess",
                "policy_weight": policy_weight,
                "value_weight": value_weight,
            }
        )
        board.push(move)

    return rows


def write_npz_shard(rows, output_dir, shard_index):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"lichess_shard_{shard_index:06d}.npz")

    states = np.asarray([row["state"] for row in rows], dtype=np.float32)
    moves = np.asarray([row["move_index"] for row in rows], dtype=np.int32)
    values = np.asarray([row["value"] for row in rows], dtype=np.float32)
    sources = np.full(len(rows), "lichess")
    policy_weights = np.asarray([row["policy_weight"] for row in rows], dtype=np.float32)
    value_weights = np.asarray([row["value_weight"] for row in rows], dtype=np.float32)

    np.savez_compressed(
        path,
        states=states,
        moves=moves,
        values=values,
        sources=sources,
        policy_weights=policy_weights,
        value_weights=value_weights,
    )
    return path


@contextmanager
def open_pgn_text(path):
    if path.endswith(".zst"):
        import zstandard as zstd

        with open(path, "rb") as raw:
            reader = zstd.ZstdDecompressor().stream_reader(raw)
            with io.TextIOWrapper(reader, encoding="utf-8", errors="replace") as text:
                yield text
        return

    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as text:
            yield text
        return

    with open(path, "r", encoding="utf-8", errors="replace") as text:
        yield text


def import_pgn_files(args):
    shard_rows = []
    shard_index = 0
    accepted_games = 0
    scanned_games = 0
    written_paths = []

    for pgn_path in args.pgn:
        with open_pgn_text(pgn_path) as handle:
            while True:
                game = chess.pgn.read_game(handle)
                if game is None:
                    break

                scanned_games += 1
                if not game_is_acceptable(game, args):
                    continue

                rows = game_to_rows(game, args.policy_weight, args.value_weight)
                if not rows:
                    continue

                accepted_games += 1
                shard_rows.extend(rows)

                while len(shard_rows) >= args.shard_size:
                    to_write = shard_rows[: args.shard_size]
                    written_paths.append(
                        write_npz_shard(to_write, args.output_dir, shard_index)
                    )
                    shard_index += 1
                    shard_rows = shard_rows[args.shard_size :]

                if args.max_positions and (
                    shard_index * args.shard_size + len(shard_rows)
                ) >= args.max_positions:
                    shard_rows = shard_rows[
                        : args.max_positions - shard_index * args.shard_size
                    ]
                    break

                if args.max_games and accepted_games >= args.max_games:
                    break

        if args.max_games and accepted_games >= args.max_games:
            break
        if args.max_positions and (
            shard_index * args.shard_size + len(shard_rows)
        ) >= args.max_positions:
            break

    if shard_rows:
        written_paths.append(write_npz_shard(shard_rows, args.output_dir, shard_index))

    print("Lichess import complete")
    print(f"scanned_games: {scanned_games}")
    print(f"accepted_games: {accepted_games}")
    print(f"written_shards: {len(written_paths)}")
    print(f"output_dir: {args.output_dir}")
    for path in written_paths:
        print(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert filtered Lichess Antichess PGNs into training shards."
    )
    parser.add_argument("pgn", nargs="+", help="Input .pgn, .pgn.gz, or .pgn.zst files.")
    parser.add_argument("--output-dir", default="datasets/human_antichess")
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--max-games", type=int, default=0)
    parser.add_argument("--max-positions", type=int, default=0)
    parser.add_argument("--min-rating", type=int, default=2000)
    parser.add_argument("--min-plies", type=int, default=8)
    parser.add_argument("--player-whitelist", type=str, default="",
                        help="Comma-separated player names whose games are always included (bypasses rating/time filters)")
    parser.add_argument("--min-estimated-game-seconds", type=int, default=180)
    parser.add_argument("--policy-weight", type=float, default=0.15)
    parser.add_argument("--value-weight", type=float, default=0.0)
    parser.add_argument("--require-rated", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reject-abnormal", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    import_pgn_files(parse_args())
