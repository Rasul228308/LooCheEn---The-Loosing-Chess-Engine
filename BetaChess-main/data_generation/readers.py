"""Streaming readers for the importer (Phase 7).

Every reader yields row dicts in the writer schema:
    {state (8,8,16) float32, move_index int, value float, source str}
FEN/EPD yields states only (no real targets — see ``iter_fen``).

The zstd path streams through ``zstandard`` decompression — no full-file
decompression into RAM.
"""

import io

import chess
import chess.pgn
import chess.variant
import numpy as np
import zstandard

import encoding

VALUE_FOR_RESULT = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


class GameFilters:
    """Game/position-level filters applied while importing."""

    def __init__(self, min_rating=None, time_control=None, termination=None, skip_terminal=True):
        self.min_rating = min_rating
        self.time_control = time_control
        self.termination = termination
        self.skip_terminal = skip_terminal

    def accept_game(self, headers):
        if self.min_rating is not None:
            try:
                white = int(headers.get("WhiteElo", "-"))
                black = int(headers.get("BlackElo", "-"))
            except ValueError:
                return False
            if white < self.min_rating or black < self.min_rating:
                return False
        if self.time_control is not None:
            tc = (headers.get("TimeControl") or "").strip()
            if tc != self.time_control:
                return False
        if self.termination is not None:
            term = (headers.get("Termination") or "").strip()
            if term != self.termination:
                return False
        return True


def result_value(headers):
    return VALUE_FOR_RESULT.get(headers.get("Result", "*"), 0.0)


def game_to_rows(game, source="lichess", filters=None, max_plies=None):
    """Convert one PGN game to importer row dicts (antichess semantics).

    The board is always an ``AntichessBoard`` replayed from the root; any
    move that is illegal under mandatory-capture rules (header lie or a
    standard-chess file) aborts the game with ``None``.

    ``skip_terminal`` drops the row for the position from which the
    game-ending move was played (a terminal position itself has no legal
    moves, so it cannot be encoded as a move-index row).
    """
    filters = filters or GameFilters()
    headers = game.headers
    if not filters.accept_game(headers):
        return None
    variant = (headers.get("Variant") or "").lower()
    if variant and variant != "antichess":
        return None

    final = result_value(headers)
    board = chess.variant.AntichessBoard()
    rows = []
    for mv in game.mainline_moves():
        if max_plies is not None and len(rows) >= max_plies:
            break
        if mv not in board.legal_moves:
            return None
        move_index = encoding.encode_action(mv, board)
        state = encoding.encode_board(board)
        value = final if board.turn == chess.WHITE else -final
        board.push(mv)
        try:
            outcome = board.outcome(claim_draw=True)
        except TypeError:
            outcome = board.outcome()
        if outcome is not None and filters.skip_terminal:
            break
        rows.append(
            {
                "state": state,
                "move_index": move_index,
                "value": value,
                "source": source,
            }
        )
        if outcome is not None:
            break
    return rows


def iter_pgn(path, source="lichess", filters=None, max_plies=None):
    """Stream a plain .pgn file game by game."""
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            rows = game_to_rows(game, source=source, filters=filters, max_plies=max_plies)
            if rows:
                yield rows


def iter_pgnz(path, source="lichess", filters=None, max_plies=None):
    """Stream a .pgn.zst file through zstandard decompression."""
    with open(path, "rb") as fh:
        dctx = zstandard.ZstdDecompressor()
        with dctx.stream_reader(fh) as r:
            text = io.TextIOWrapper(r, encoding="utf-8", errors="replace")
            while True:
                game = chess.pgn.read_game(text)
                if game is None:
                    break
                rows = game_to_rows(game, source=source, filters=filters, max_plies=max_plies)
                if rows:
                    yield rows


def iter_npz(path, source="lichess", filters=None):
    """Re-filter / re-shard an existing NPZ shard (human schema or raw rows).

    Handles ``moves`` / ``move_indices`` keys directly and one-hot
    ``policies`` (or raw ``rows``) by taking the argmax as the move index.
    """
    filters = filters or GameFilters()
    with np.load(path, allow_pickle=True, encoding="latin1") as shard:
        if "states" not in shard:
            return
        states = shard["states"]
        num_total = states.shape[0] if states.ndim >= 2 else states.shape[0] // (8 * 8 * 16)
        if "moves" in shard:
            moves = shard["moves"]
        elif "move_indices" in shard:
            moves = shard["move_indices"]
        elif "policies" in shard:
            moves = np.asarray([np.asarray(p).argmax() for p in shard["policies"]])
        elif "rows" in shard:
            moves = np.asarray(
                [np.asarray(r[1]).argmax() for r in shard["rows"]]
            )
        else:
            return
        values = shard["values"] if "values" in shard else np.zeros(num_total)
        sources = shard["sources"] if "sources" in shard else np.full(num_total, source, dtype=object)
        for i in range(num_total):
            if states.ndim == 1:
                start = i * 8 * 8 * 16
                state = states[start : start + 8 * 8 * 16].reshape(8, 8, 16)
            else:
                state = states[i]
            yield {
                "state": np.asarray(state, dtype=np.float32),
                "move_index": int(moves[i]),
                "value": float(values[i]) if np.ndim(values[i]) == 0 else float(values[i]),
                "source": str(sources[i]),
            }


def iter_fen(path, source="fen"):
    """FEN/EPD lines -> rows with NO real targets.

    WARNING: FEN imports carry no outcome or move targets; ``value`` is 0.0
    and ``move_index`` is the first legal action of the position. These rows
    are NOT suitable for supervised training — use for coverage/annotation
    workflows only.
    """
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fen = line.split()[0]
            try:
                board = chess.variant.AntichessBoard(fen)
            except ValueError:
                continue
            legal = list(board.legal_moves)
            move_index = encoding.encode_action(legal[0], board) if legal else 0
            yield {
                "state": encoding.encode_board(board),
                "move_index": move_index,
                "value": 0.0,
                "source": source,
            }


def iter_rows(path, fmt, source="lichess", filters=None, max_plies=None):
    """Dispatch to the right reader for a path + format."""
    if fmt == "pgn":
        yield from iter_pgn(path, source=source, filters=filters, max_plies=max_plies)
    elif fmt == "pgnz":
        yield from iter_pgnz(path, source=source, filters=filters, max_plies=max_plies)
    elif fmt == "npz":
        yield from iter_npz(path, source=source, filters=filters)
    elif fmt == "fen":
        yield from iter_fen(path, source=source)
    else:
        raise ValueError(f"unknown format {fmt}")


def detect_format(path):
    lower = path.lower()
    if lower.endswith(".pgn.zst") or lower.endswith(".pgnz"):
        return "pgnz"
    if lower.endswith(".pgn"):
        return "pgn"
    if lower.endswith(".npz"):
        return "npz"
    if lower.endswith((".fen", ".epd", ".txt")):
        return "fen"
    return None
