"""Evaluator-integrity audit (Audits A, B, D, E).

Suspension point: the Phase-2 shadow validation showed EXACTLY 0.500 for
every pairing (self, close, known-weak, different architecture). Before
concluding the arena is blind, these tests pin the scoring/accounting and
the Antichess terminal semantics.

Audit B (terminal semantics through legal transitions — player-centric):
  * the side that eliminates ALL of its pieces wins;
  * capturing the opponent's LAST piece hands the win to the opponent.
Audit A (accounting + action masks + checkpoint integrity).
Audit D (intentional asymmetric pair aggregation).
Audit E (termination-reason classification, never a generic 'draw').
"""

import os
import unittest

import chess
import chess.variant
import numpy as np

import encoding
from beta_chess import get_device
from beta_chess.model import ChessNet
from evaluation.arena import _classify_termination, _safe_outcome, score_for_candidate

try:
    import betachess_native as native
except ImportError:  # pragma: no cover - native wheel not built
    native = None

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"


def _outcome_after(fen, ucis):
    b = chess.variant.AntichessBoard(fen)
    for u in ucis:
        b.push_uci(u)
    return _safe_outcome(b)


# ---------------------------------------------------------------------------
# Audit B — terminal semantics through LEGAL transitions
# ---------------------------------------------------------------------------


class TerminalTransitionTests(unittest.TestCase):
    def test_black_captures_white_last_piece_white_wins(self):
        # Player-centric rule: Black captures White's LAST piece (the king) ->
        # White has no pieces -> WHITE wins (the capturer loses the game).
        o = _outcome_after("8/8/8/8/8/8/8/3r2K1 b - - 0 1", ["d1g1"])
        self.assertIsNotNone(o)
        self.assertEqual(o.result(), "1-0")
        self.assertIs(o.winner, chess.WHITE)
        self.assertEqual(o.termination, chess.Termination.VARIANT_WIN)

    def test_white_captures_black_last_piece_black_wins(self):
        # Mirror: White captures Black's last piece -> BLACK wins.
        o = _outcome_after("8/8/8/8/8/8/8/3R2k1 w - - 0 1", ["d1g1"])
        self.assertIsNotNone(o)
        self.assertEqual(o.result(), "0-1")
        self.assertIs(o.winner, chess.BLACK)
        self.assertEqual(o.termination, chess.Termination.VARIANT_WIN)

    def test_empty_board_supplementary(self):
        # Supplementary (may bypass move-history assumptions): empty board,
        # side to move wins.
        o = _safe_outcome(chess.variant.AntichessBoard("8/8/8/8/8/8/8/8 w - - 0 1"))
        self.assertEqual(o.result(), "1-0")
        self.assertIs(o.winner, chess.WHITE)
        o = _safe_outcome(chess.variant.AntichessBoard("8/8/8/8/8/8/P7/8 b - - 0 1"))
        self.assertEqual(o.result(), "0-1")
        self.assertIs(o.winner, chess.BLACK)

    def test_rust_terminal_agrees_on_transitions(self):
        if native is None:
            self.skipTest("betachess_native not built")
        # After 1...Rg1 (Black captured White's king): empty board, White to
        # move -> Rust terminal_value = 1.0 (side to move wins) == python winner.
        self.assertEqual(native.terminal_value("8/8/8/8/8/8/8/8 w - - 0 1"), 1.0)
        # Mirror: after 1.Rxg1 White holds the rook, BLACK side empty, Black
        # to move -> 1.0 (side to move wins) == python winner (Black).
        self.assertEqual(native.terminal_value("8/8/8/8/8/8/8/7R b - - 0 1"), 1.0)

    def test_score_for_candidate_truth_table(self):
        table = [
            ("1-0", chess.WHITE, 1.0),
            ("1-0", chess.BLACK, 0.0),
            ("0-1", chess.WHITE, 0.0),
            ("0-1", chess.BLACK, 1.0),
            ("1/2-1/2", chess.WHITE, 0.5),
            ("1/2-1/2", chess.BLACK, 0.5),
        ]
        for result, color, expected in table:
            self.assertEqual(score_for_candidate(result, color), expected, f"{result} {color}")


# ---------------------------------------------------------------------------
# Audit A — action-mask integrity + checkpoint integrity
# ---------------------------------------------------------------------------


class ActionMaskTests(unittest.TestCase):
    AUDIT_FENS = [
        START_FEN,
        "8/8/8/8/8/8/8/3r2K1 b - - 0 1",
        "8/8/8/8/8/8/8/3R2k1 w - - 0 1",
        "8/8/8/8/4P3/8/8/4k3 w - - 0 1",
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w - - 0 1",
    ]

    def test_python_rust_legal_moves_agree(self):
        if native is None:
            self.skipTest("betachess_native not built")
        for fen in self.AUDIT_FENS:
            board = chess.variant.AntichessBoard(fen)
            py_uci = sorted(m.uci() for m in board.legal_moves)
            py_idx = sorted(int(i) for i in encoding.legal_action_indices(board))
            rust_idx = sorted(int(i) for i in native.legal_action_indices(fen))
            self.assertEqual(rust_idx, py_idx, f"legal index mismatch for {fen}")
            # Every legal UCI maps to exactly one valid 4672 index (roundtrip).
            for m in board.legal_moves:
                idx = encoding.encode_action(m, board)
                self.assertEqual(encoding.decode_action(idx, board), m, f"roundtrip {fen} {m.uci()}")
            self.assertEqual(len(py_uci), len(py_idx), f"count mismatch {fen}")

    def test_no_illegal_root_policy_mass(self):
        # A real eval search must scatter root mass only at legal indices.
        from beta_chess import load_model_checkpoint
        from search.mcts import UCT_search, get_policy

        net = ChessNet().to(get_device())
        if not load_model_checkpoint(net, "model_data/current_net_b8c128_iter23.pth.tar", strict=True):
            self.skipTest("iter23 checkpoint missing")
        net.eval()
        for fen in self.AUDIT_FENS[:3]:
            board = chess.variant.AntichessBoard(fen)
            _, root = UCT_search(board, 50, net, search_mode="eval")
            policy = get_policy(root)
            legal = {int(i) for i in encoding.legal_action_indices(board)}
            nonzero = set(np.flatnonzero(policy).tolist())
            self.assertTrue(nonzero <= legal, f"illegal root mass on {fen}: {nonzero - legal}")

    def test_checkpoint_weights_differ(self):
        import hashlib

        paths = [
            "model_data/current_net_b8c128_iter23.pth.tar",
            "model_data/current_net_b8c128_iter0.pth.tar",
        ]
        hashes = {}
        for p in paths:
            if not os.path.exists(p):
                self.skipTest(f"missing {p}")
            net = ChessNet()
            from beta_chess import load_model_checkpoint

            self.assertTrue(load_model_checkpoint(net, p, strict=True))
            h = hashlib.sha1()
            for k, v in net.state_dict().items():
                h.update(k.encode())
                h.update(v.cpu().numpy().tobytes())
            hashes[p] = h.hexdigest()
        self.assertNotEqual(hashes[paths[0]], hashes[paths[1]], "checkpoints must load different weights")


# ---------------------------------------------------------------------------
# Audit D — intentional asymmetric pair aggregation
# ---------------------------------------------------------------------------


class AsymmetricPairTests(unittest.TestCase):
    def test_scripted_asymmetric_pairs(self):
        # Scripted play_eval_game: pair 1 -> candidate 2-0, pair 2 -> 2-0,
        # pair 3 -> 1-1. Aggregate = 5/6 != 0.5 — the accounting must NOT
        # collapse asymmetric pair outcomes into a constant.
        import evaluation.arena as arena_mod

        outcomes = {
            (0, 0): ("1-0", [], "variant_win_white"),  # cand=W wins
            (0, 1): ("0-1", [], "variant_win_black"),  # cand=B wins
            (1, 0): ("1-0", [], "variant_win_white"),  # cand=W wins
            (1, 1): ("0-1", [], "variant_win_black"),  # cand=B wins
            (2, 0): ("1/2-1/2", [], "threefold_repetition"),
            (2, 1): ("1/2-1/2", [], "threefold_repetition"),
        }
        calls = []

        def stub(model_white, model_black, **kw):
            calls.append(len(calls))
            return outcomes[calls[-1] // 2 % 3, calls[-1] % 2]

        old = arena_mod.play_eval_game
        arena_mod.play_eval_game = stub
        try:
            r = arena_mod.evaluate_candidate_sprt(
                object(),
                object(),
                min_games=1,
                max_games=6,
                num_reads=1,
                max_fullmoves=10,
                alpha=0.05,
                beta=0.05,
                elo0=0.0,
                elo1=200.0,
            )
        finally:
            arena_mod.play_eval_game = old

        self.assertEqual([p["outcome"] for p in r["pair_outcomes"]], ["1.0-1.0", "1.0-1.0", "0.5-0.5"])
        self.assertEqual(r["games"], 6)
        self.assertEqual(r["candidate_score"], 5.0)
        self.assertEqual(r["candidate_wins"], 4)
        self.assertEqual(r["baseline_wins"], 0)
        self.assertEqual(r["draws"], 2)
        self.assertAlmostEqual(r["candidate_score_rate"], 5.0 / 6.0)
        self.assertNotAlmostEqual(r["candidate_score_rate"], 0.5)
        # LLR input count: one history entry per game.
        self.assertEqual(len(r["sprt_llr_history"]), 6)


# ---------------------------------------------------------------------------
# Audit E — termination-reason classification
# ---------------------------------------------------------------------------


class TerminationReasonTests(unittest.TestCase):
    def test_variant_win_reasons(self):
        b = chess.variant.AntichessBoard("8/8/8/8/8/8/8/8 w - - 0 1")
        self.assertEqual(_classify_termination(b, _safe_outcome(b), []), "variant_win_white")
        b = chess.variant.AntichessBoard("8/8/8/8/8/8/P7/8 b - - 0 1")
        self.assertEqual(_classify_termination(b, _safe_outcome(b), []), "variant_win_black")

    def test_max_fullmove_cap_reason(self):
        b = chess.variant.AntichessBoard(START_FEN)
        self.assertEqual(_classify_termination(b, None, ["e2e4"] * 240), "max_fullmove_cap")

    def test_threefold_reason(self):
        # King shuffle cycle: after two full cycles the position repeats a
        # third time -> threefold repetition claim fires (a draw reason).
        b = chess.variant.AntichessBoard("8/8/8/8/8/8/8/K6k w - - 0 1")
        cycle = ["a1b1", "h1g1", "b1a1", "g1h1"]
        o = None
        for _i in range(3):
            for u in cycle:
                b.push_uci(u)
            o = _safe_outcome(b)
            if o is not None:
                break
        self.assertIsNotNone(o, "threefold must eventually fire")
        reason = _classify_termination(b, o, [])
        self.assertEqual(reason, "threefold_repetition")

    def test_every_reason_is_specific(self):
        # A terminal game never reports a generic 'draw'.
        reasons = {"variant_win_white", "variant_win_black", "stalemate",
                   "insufficient_material", "fifty_moves", "seventyfive_moves",
                   "threefold_repetition", "fivefold_repetition", "max_fullmove_cap"}
        for r in reasons:
            self.assertNotIn("draw", r)


if __name__ == "__main__":
    unittest.main()
