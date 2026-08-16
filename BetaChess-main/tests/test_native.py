"""Differential tests: native Rust core vs python-chess / encoding.py.

These are the correctness gate for the Rust migration (AGENTS.md "Game
Correctness First"). They compare the native movegen + board encoding +
terminal detection against the pure-Python reference across random playouts
and curated positions. Skipped when the `betachess_native` wheel is not built.
"""

import os
import random
import unittest

import chess
import chess.variant
import numpy as np
import torch

import encoding
import MCTS

try:
    import betachess_native as native
except ImportError:  # pragma: no cover - native wheel not built
    native = None

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"

CURATED_FENS = [
    START_FEN,
    # promotions (white e7 -> e8)
    "8/4P3/8/8/8/8/8/4k3 w - - 0 1",
    # capture promotion (e7xf8)
    "5r2/4P3/8/8/8/8/8/4k3 w - - 0 1",
    # black pawn pushes
    "4k3/4p3/8/8/8/8/8/4K3 b - - 0 1",
    # en passant
    "8/8/8/3pP3/8/8/8/4k3 w - d6 0 1",
    "8/8/8/3Pp3/8/8/8/4K3 w - e6 0 1",
    # mandatory capture
    "8/8/8/8/8/4r3/3P4/4k3 w - - 0 1",
    # king + knights, no king safety
    "4k3/8/8/8/8/8/8/1N2K2N w - - 0 1",
    # lone kings
    "8/8/8/8/8/8/8/K6k w - - 0 1",
    # insufficient material (bishops same color)
    "8/8/8/8/4b3/4B3/8/4k2K w - - 0 1",
]


def _random_playouts(seed, games=25, max_plies=50):
    """Yield (current_fen, history_uci, board) snapshots during random games."""
    rng = random.Random(seed)
    for _ in range(games):
        board = chess.variant.AntichessBoard()
        history = []
        for _ in range(max_plies):
            outcome = _safe_outcome(board)
            if outcome is not None:
                break
            legal = list(board.legal_moves)
            if not legal:
                break
            mv = rng.choice(legal)
            board.push(mv)
            history.append(mv.uci())
            yield board.fen(), list(history), board


def _safe_outcome(board):
    try:
        return board.outcome(claim_draw=True)
    except TypeError:
        return board.outcome()


@unittest.skipIf(native is None, "betachess_native not built")
class MovegenDifferentialTests(unittest.TestCase):
    def test_curated_fens_match(self):
        for fen in CURATED_FENS:
            board = chess.variant.AntichessBoard(fen)
            py_actions = sorted(encoding.legal_action_indices(board))
            rs_actions = sorted(native.legal_action_indices(fen).tolist())
            self.assertEqual(py_actions, rs_actions, f"curated FEN: {fen}")

    def test_random_playouts_match(self):
        mismatches = []
        for fen, history, board in _random_playouts(12345):
            py_actions = sorted(encoding.legal_action_indices(board))
            rs_actions = sorted(native.legal_action_indices(fen).tolist())
            if py_actions != rs_actions:
                mismatches.append((fen, history, py_actions, rs_actions))
                if len(mismatches) >= 5:
                    break
        self.assertEqual(mismatches, [], f"{len(mismatches)} movegen mismatches")

    def test_encode_roundtrip_matches(self):
        checked = 0
        for fen, history, board in _random_playouts(999):
            py_enc = encoding.encode_board(board).transpose(2, 0, 1)
            rs_enc = native.replay_encode(START_FEN, history)
            self.assertEqual(py_enc.shape, rs_enc.shape, fen)
            np.testing.assert_array_equal(py_enc, rs_enc, err_msg=fen)
            checked += 1
            if checked >= 200:
                break

    def test_terminal_value_matches_with_history(self):
        mismatches = []
        checked = 0
        for fen, history, board in _random_playouts(4242):
            py_val = MCTS.terminal_value(board)
            rs_val = native.replay_terminal_value(START_FEN, history)
            if py_val != rs_val:
                mismatches.append((fen, history, py_val, rs_val))
                if len(mismatches) >= 5:
                    break
            checked += 1
            if checked >= 300:
                break
        self.assertEqual(mismatches, [], f"{len(mismatches)} terminal mismatches")

    def test_terminal_value_curated(self):
        cases = [
            ("8/8/8/8/8/8/8/8 w - - 0 1", 1.0),
            ("8/8/8/8/8/8/P7/8 b - - 0 1", 1.0),
            ("8/8/8/8/8/8/8/K7 w - - 0 1", 0.0),
        ]
        for fen, expected in cases:
            self.assertEqual(native.terminal_value(fen), expected, fen)

    def test_promotion_actions_include_king_dup(self):
        # e7e8k and e7e8q both encode to 3803; R/B/N to 3860/3862/3861.
        actions = sorted(native.legal_action_indices("8/4P3/8/8/8/8/8/4k3 w - - 0 1").tolist())
        self.assertEqual(actions, [3803, 3803, 3860, 3861, 3862])


class EquivalenceTests(unittest.TestCase):
    """Native search vs legacy search — same moves, same visit distributions.

    Uses a parameterless uniform net so the two implementations can only differ
    through algorithmic drift (TT handling, FPU, virtual loss, backup)."""

    class _UniformNet(torch.nn.Module):
        def forward(self, x):
            b = x.shape[0]
            policy = torch.full(
                (b, encoding.MOVE_REPRESENTATION_SIZE),
                1.0 / encoding.MOVE_REPRESENTATION_SIZE,
                dtype=torch.float32,
                device=x.device,
            )
            value = torch.zeros((b, 3), dtype=torch.float32, device=x.device)
            value[:, 1] = 1.0
            moves_left = torch.zeros((b, 1), dtype=torch.float32, device=x.device)
            return policy, value, moves_left

    EQUIV_FENS = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "4k3/4p3/8/8/8/2N5/4P3/4K3 w - - 0 1",
        "8/8/8/3pP3/8/8/8/4k3 w - d6 0 1",
        "rnbqkbnr/1ppppppp/8/p7/8/2N5/PPPPPPPP/R1BQKBNR w KQkq - 0 2",
    ]

    def test_best_move_agreement(self):
        import MCTS_legacy

        net = self._UniformNet()
        for reads in (8, 20):
            for fen in self.EQUIV_FENS:
                board = chess.variant.AntichessBoard(fen)
                lbest, lroot = MCTS_legacy.UCT_search(
                    board, reads, net, root=None, search_mode="eval"
                )
                nbest, nroot = MCTS.UCT_search(
                    board, reads, net, root=None, search_mode="eval"
                )
                self.assertEqual(
                    lbest,
                    nbest,
                    f"reads={reads} fen={fen} legacy={lbest} native={nbest}",
                )

    def test_visit_policy_agreement(self):
        import MCTS_legacy

        net = self._UniformNet()
        for fen in self.EQUIV_FENS:
            board = chess.variant.AntichessBoard(fen)
            _, lroot = MCTS_legacy.UCT_search(board, 16, net, root=None, search_mode="eval")
            lpol = MCTS_legacy.get_policy(lroot)
            _, nroot = MCTS.UCT_search(board, 16, net, root=None, search_mode="eval")
            npol = MCTS.get_policy(nroot)
            # Both backends should produce the same visit counts with a uniform
            # net and identical parameters.
            np.testing.assert_allclose(npol, lpol, atol=1e-5, err_msg=fen)

    def test_selfplay_short_game(self):
        # Smoke: the shared self-play loop runs to a terminal state in native
        # mode and produces a dataset shard.
        import tempfile

        net = self._UniformNet()
        params = dict(MCTS._mcts_params(None))
        params["num_games"] = 1
        params["num_reads"] = 8
        params["game_move_limit"] = 30
        params["dirichlet_epsilon"] = 0.0
        params["subtree_reuse"] = 0.0
        with tempfile.TemporaryDirectory() as out:
            MCTS.MCTS_self_play(net, 0, 0, output_dir=out, num_games=1)
            self.assertTrue(os.path.exists(os.path.join(out, "_mcts_worker_0_done")))


if __name__ == "__main__":
    unittest.main()
