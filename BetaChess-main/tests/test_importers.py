"""Importer tests: synthetic PGN → shards → loader-valid rows; NPZ
re-shard roundtrip; FEN reader; .zst roundtrip."""

import os
import random
import tempfile
import unittest

import chess
import chess.pgn
import chess.variant
import numpy as np
import zstandard

import encoding
from beta_chess import SOURCE_CODE_TO_LABEL, SOURCE_CODES, _load_training_shard
from data_generation.importer import run_import
from data_generation.readers import GameFilters, iter_fen, iter_pgnz
from data_generation.writer import write_shard


def _random_game(rng):
    """One synthetic antichess game ending in a real result."""
    board = chess.variant.AntichessBoard()
    moves = []
    while board.outcome(claim_draw=True) is None and len(moves) < 120:
        mv = rng.choice(list(board.legal_moves))
        moves.append(mv)
        board.push(mv)
    outcome = board.outcome(claim_draw=True)
    result = outcome.result() if outcome is not None else "1/2-1/2"
    return moves, result


def _write_pgn(path, games):
    with open(path, "w", encoding="utf-8") as f:
        for idx, (moves, result) in enumerate(games):
            game = chess.pgn.Game()
            game.headers["Event"] = f"test-{idx}"
            game.headers["Variant"] = "Antichess"
            game.headers["WhiteElo"] = str(1900 + idx)
            game.headers["BlackElo"] = str(1850 + idx)
            game.headers["TimeControl"] = "600+0"
            game.headers["Termination"] = "Normal"
            game.headers["Result"] = result
            node = game
            for mv in moves:
                node = node.add_variation(mv)
            f.write(str(game))
            f.write("\n\n")


class ImporterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def _make_pgn(self, n=4, seed=7):
        rng = random.Random(seed)
        games = [_random_game(rng) for _ in range(n)]
        path = os.path.join(self.dir, "games.pgn")
        _write_pgn(path, games)
        return path, games

    def test_pgn_import_roundtrip_loader(self):
        path, games = self._make_pgn()
        out = os.path.join(self.dir, "shards")
        total, _ = run_import([path], out, fmt="auto", shard_size=10000)

        expected_rows = 0
        for moves, _result in games:
            board = chess.variant.AntichessBoard()
            n = 0
            for mv in moves:
                board.push(mv)
                n += 1
                if board.outcome(claim_draw=True) is not None:
                    # skip_terminal (default) drops the pre-terminal position.
                    n -= 1
                    break
            expected_rows += n

        self.assertEqual(total, expected_rows)
        shard_files = sorted(f for f in os.listdir(out) if f.endswith(".npz"))
        self.assertEqual(len(shard_files), 1)

        cd = _load_training_shard(os.path.join(out, shard_files[0]), "lichess")
        self.assertIsNotNone(cd)
        self.assertEqual(len(cd), expected_rows)
        self.assertEqual(cd.states.shape, (expected_rows, 8, 8, 16))
        # Importer shards write scalar `moves` -> k=1 sparse targets.
        self.assertEqual(len(cd.policy_indices), expected_rows)
        self.assertEqual(len(cd.policy_probs), expected_rows)
        self.assertEqual(len(cd.policy_row_ptr), expected_rows + 1)
        np.testing.assert_allclose(cd.policy_probs, 1.0)
        np.testing.assert_array_equal(cd.policy_row_ptr, np.arange(expected_rows + 1))
        self.assertTrue(np.isin(cd.values, (-1.0, 0.0, 1.0)).all())

    def test_imported_moves_decode_legal(self):
        path, games = self._make_pgn(seed=11)
        out = os.path.join(self.dir, "shards2")
        run_import([path], out, fmt="pgn", filters=GameFilters(skip_terminal=False))
        shard = os.path.join(out, "human_shard_000000.npz")
        cd = _load_training_shard(shard, "lichess")

        idx = 0
        for moves, _result in games:
            board = chess.variant.AntichessBoard()
            for mv in moves:
                if idx >= len(cd):
                    break
                target = int(cd.policy_indices[idx])
                decoded = encoding.decode_action(target, board)
                self.assertIn(decoded, board.legal_moves)
                idx += 1
                board.push(mv)
                if board.outcome(claim_draw=True) is not None:
                    break
        self.assertEqual(idx, len(cd))

    def test_filters(self):
        path, _ = self._make_pgn(n=6)
        out = os.path.join(self.dir, "filtered")
        filters = GameFilters(min_rating=1900, time_control="600+0", termination="Normal")
        total, _ = run_import([path], out, fmt="pgn", filters=filters)
        # All synthetic games have Elo 1900+/1850+ → only WhiteElo>=1900 gate
        # applies to the white player; BlackElo 1850 < 1900 excludes all.
        self.assertEqual(total, 0)

        filters = GameFilters(min_rating=1850, time_control="600+0", termination="Normal")
        out2 = os.path.join(self.dir, "filtered2")
        total2, _ = run_import([path], out2, fmt="pgn", filters=filters)
        self.assertGreater(total2, 0)

    def test_skip_terminal_positions(self):
        rng = random.Random(3)
        games = [_random_game(rng) for _ in range(2)]
        path = os.path.join(self.dir, "t.pgn")
        _write_pgn(path, games)
        out = os.path.join(self.dir, "keep_terminal")
        total_keep, _ = run_import([path], out, fmt="pgn", filters=GameFilters(skip_terminal=False))
        out2 = os.path.join(self.dir, "skip_terminal")
        total_skip, _ = run_import([path], out2, fmt="pgn", filters=GameFilters(skip_terminal=True))
        # Every game ends in a terminal position -> exactly one extra row per
        # game when terminal positions are kept.
        self.assertEqual(total_keep, total_skip + len(games))

    def test_npz_reshard_roundtrip(self):
        rng = random.Random(5)
        board = chess.variant.AntichessBoard()
        rows = []
        for i in range(100):
            mv = rng.choice(list(board.legal_moves))
            rows.append(
                {
                    "state": encoding.encode_board(board),
                    "move_index": encoding.encode_action(mv, board),
                    "value": 1.0 if i % 2 == 0 else -1.0,
                    "source": "lichess",
                }
            )
            board.push(mv)
            if board.outcome(claim_draw=True) is not None:
                board = chess.variant.AntichessBoard()
        src = os.path.join(self.dir, "src.npz")
        write_shard(src, rows)
        out = os.path.join(self.dir, "resharded")
        total, _ = run_import([src], out, fmt="npz", shard_size=40)
        self.assertEqual(total, len(rows))
        self.assertEqual(len([f for f in os.listdir(out) if f.endswith(".npz")]), 3)
        reloaded = _load_training_shard(os.path.join(out, "human_shard_000000.npz"), "lichess")
        self.assertIsNotNone(reloaded)
        self.assertEqual(len(reloaded), 40)

    def test_fen_reader(self):
        fen_path = os.path.join(self.dir, "positions.epd")
        fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
            "8/8/8/8/8/4r3/3P4/4k3 w - - 0 1",
        ]
        with open(fen_path, "w") as f:
            f.write("\n".join(fens) + "\n")
        rows = list(iter_fen(fen_path))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(np.asarray(row["state"]).shape, (8, 8, 16))
            self.assertEqual(row["value"], 0.0)
            self.assertGreaterEqual(row["move_index"], 0)

    def test_pgnz_roundtrip(self):
        path, games = self._make_pgn(n=2)
        with open(path, "rb") as fh:
            raw = fh.read()
        zpath = os.path.join(self.dir, "games.pgn.zst")
        with open(zpath, "wb") as fh:
            fh.write(zstandard.ZstdCompressor().compress(raw))

        plain_rows = list(iter_pgnz(zpath))
        total_plain = sum(len(c) for c in plain_rows)

        out = os.path.join(self.dir, "zst_out")
        total_zst, _ = run_import([zpath], out, fmt="pgnz")
        self.assertEqual(total_zst, total_plain)
        self.assertGreater(total_plain, 0)

    def test_imported_sources_tagged(self):
        path, _ = self._make_pgn(n=3)
        out = os.path.join(self.dir, "tagged")
        run_import([path], out, fmt="pgn", source="mytag")
        cd = _load_training_shard(os.path.join(out, "human_shard_000000.npz"), "mytag")
        # Custom tags are canonicalized to the "unknown" code (same weights as
        # the legacy path, which also fell back to _source_weights["unknown"]
        # for unlisted labels); only the displayed label differs.
        self.assertTrue((cd.sources == SOURCE_CODES["unknown"]).all())
        self.assertEqual(SOURCE_CODE_TO_LABEL[int(cd.sources[0])], "unknown")


if __name__ == "__main__":
    unittest.main()
