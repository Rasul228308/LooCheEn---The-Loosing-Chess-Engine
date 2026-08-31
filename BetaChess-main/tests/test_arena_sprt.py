"""SPRT correctness tests (sprt_v2_pair_complete).

Covers the three confirmed pre-v2 defects:
  1. Hypotheses from Elo (elo0/elo1), not a hardcoded p0=0.50 + score rate.
  2. ``promoted`` is ACCEPT_H1 only — ACCEPT_H0 / MAX_GAMES never promote.
  3. Pair-complete stopping — boundaries only checked after a color-swapped
     pair; odd max_games budgets are floored to complete pairs.
Plus the shadow promotion-gate controller (spacing skip, no state writes).
"""

import os
import tempfile
import unittest

import chess.variant
import torch

import encoding
import evaluation.arena as arena_mod
import evaluation.promotion as promotion_mod

CAND = object()
BASE = object()


def _stub_always_win(model_white, model_black, **kwargs):
    """Candidate wins both colors of every pair."""
    if model_white is CAND:
        return ("1-0", [], "variant_win_white")
    return ("0-1", [], "variant_win_black")


def _stub_always_lose(model_white, model_black, **kwargs):
    if model_white is BASE:
        return ("1-0", [], "variant_win_white")
    return ("0-1", [], "variant_win_black")


def _stub_always_draw(model_white, model_black, **kwargs):
    return ("1/2-1/2", [], "threefold_repetition")


class EloHypothesisTests(unittest.TestCase):
    def test_hypotheses_from_elo(self):
        # p0 = 1/(1+10^(-elo0/400)), p1 = 1/(1+10^((elo0-elo1)/400))
        p0 = 1.0 / (1.0 + 10.0 ** (0.0 / 400.0))
        self.assertAlmostEqual(p0, 0.5, places=6)
        p1 = 1.0 / (1.0 + 10.0 ** ((0.0 - 8.0) / 400.0))
        self.assertAlmostEqual(p1, 0.5115108912, places=6)


class SprtDecisionTests(unittest.TestCase):
    def _run(self, stub, min_games=2, max_games=100, iteration=0, elo1=200.0, **kw):
        # elo1=200 (p1 ~0.76) makes the accept/reject boundaries reachable in
        # a handful of deterministic games; the elo-math test pins (0, 8).
        old = arena_mod.play_eval_game
        arena_mod.play_eval_game = stub
        try:
            return arena_mod.evaluate_candidate_sprt(
                CAND,
                BASE,
                min_games=min_games,
                max_games=max_games,
                num_reads=1,
                max_fullmoves=10,
                alpha=0.05,
                beta=0.05,
                elo0=0.0,
                elo1=elo1,
                iteration=iteration,
                **kw,
            )
        finally:
            arena_mod.play_eval_game = old

    def test_always_win_promotes_on_accept_h1(self):
        r = self._run(_stub_always_win)
        self.assertEqual(r["sprt_stop_reason"], "ACCEPT_H1")
        self.assertEqual(r["outcome"], "accept_h1")
        self.assertTrue(r["promoted"])
        self.assertGreaterEqual(r["games"], 2)
        self.assertEqual(r["candidate_score_rate"], 1.0)

    def test_always_lose_rejects_never_promotes(self):
        r = self._run(_stub_always_lose)
        self.assertEqual(r["sprt_stop_reason"], "ACCEPT_H0")
        self.assertEqual(r["outcome"], "accept_h0")
        self.assertFalse(r["promoted"], "ACCEPT_H0 must never promote")

    def test_all_draws_inconclusive(self):
        # elo1=8 keeps the hypotheses near-symmetric so draws leave LLR ~ 0
        # and the test runs to the pair budget -> MAX_GAMES (inconclusive).
        r = self._run(_stub_always_draw, elo1=8.0)
        self.assertEqual(r["sprt_stop_reason"], "MAX_GAMES")
        self.assertEqual(r["outcome"], "inconclusive")
        self.assertFalse(r["promoted"], "MAX_GAMES is inconclusive, not a promote")
        self.assertEqual(r["games"], 2 * r["max_pairs"])

    def test_pair_complete_no_mid_pair_stop(self):
        # min_games=3 (odd = mid-pair): the decision must be checked only
        # after a completed pair, so games is always even and >= 3. With
        # elo1=200 (A=2.944, +0.418 LLR per win) 8 consecutive wins cross.
        r = self._run(_stub_always_win, min_games=3, max_games=100)
        self.assertEqual(r["games"], 8)
        self.assertEqual(r["games"] % 2, 0, "never stop mid-pair")
        self.assertGreaterEqual(r["games"], 3)
        self.assertEqual(r["sprt_stop_reason"], "ACCEPT_H1")

    def test_odd_max_games_floored_to_pairs(self):
        # max_games=5 -> max_pairs=2 -> 4 games, never a trailing half-pair.
        r = self._run(_stub_always_draw, min_games=2, max_games=5)
        self.assertEqual(r["max_pairs"], 2)
        self.assertEqual(r["games"], 4)
        self.assertEqual(len(r["pair_outcomes"]), 2)
        self.assertEqual(r["pair_outcomes"][0]["outcome"], "0.5-0.5")

    def test_metadata_present(self):
        r = self._run(_stub_always_draw)
        for key in ("p0", "p1", "elo0", "elo1", "max_pairs", "pair_outcomes", "reads", "seed", "evaluator_version",
                    "fen_suite", "suite_hash", "temperature_tau"):
            self.assertIn(key, r)
        self.assertEqual(r["evaluator_version"], "sprt_v2_pair_complete")


class BoardMutationTests(unittest.TestCase):
    """Regression for the paired-arena g1 bug: play_eval_game must not mutate
    the caller's start_board (it was reusing the same board object for both
    color-swapped games, so the second game always started from the first
    game's terminal position -> every g1 was a bogus 0-ply game)."""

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

    def test_start_board_unchanged_after_game(self):
        start_fen = "4k3/8/8/8/8/8/8/K6k w - - 0 1"
        board = chess.variant.AntichessBoard(start_fen)
        net = self._UniformNet()
        result, moves, _term = arena_mod.play_eval_game(
            net,
            net,
            num_reads=8,
            max_fullmoves=40,
            start_board=board,
            eval_temperature=0.0,
            temp_first_n_plies=0,
        )
        self.assertGreater(len(moves), 0, "game should play to a terminal")
        self.assertIn(result, ("1-0", "0-1", "1/2-1/2"))
        self.assertEqual(board.fen(), start_fen, "start_board must not be mutated")


class PgnAggregationTests(unittest.TestCase):
    def _run(self, stub, **kw):
        old = arena_mod.play_eval_game
        arena_mod.play_eval_game = stub
        try:
            return arena_mod.evaluate_candidate_sprt(
                CAND,
                BASE,
                min_games=2,
                max_games=kw.pop("max_games", 6),
                num_reads=1,
                max_fullmoves=10,
                alpha=0.05,
                beta=0.05,
                elo0=0.0,
                elo1=200.0,
                **kw,
            )
        finally:
            arena_mod.play_eval_game = old

    def test_sprt_writes_one_aggregated_pgn(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(_stub_always_draw, max_games=6, pgn_dir=tmp, iteration=7)
            files = os.listdir(tmp)
            self.assertEqual(files, ["iter7_sprt.pgn"], "one aggregated PGN per run, no per-game files")
            with open(os.path.join(tmp, "iter7_sprt.pgn"), encoding="utf-8") as f:
                txt = f.read()
            self.assertEqual(txt.count("[Event "), 6, "all 6 games in the single file")

    def test_no_pgn_written_when_dir_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(_stub_always_draw, pgn_dir=None, iteration=8)
            self.assertEqual(os.listdir(tmp), [])


class ShadowGateTests(unittest.TestCase):
    def setUp(self):
        self._log_sink = []
        self._orig_sprt = promotion_mod.evaluate_candidate_sprt_checkpoints
        self._orig_log = promotion_mod.append_promotion_log
        promotion_mod.append_promotion_log = lambda _path, rec: self._log_sink.append(rec)

    def tearDown(self):
        promotion_mod.evaluate_candidate_sprt_checkpoints = self._orig_sprt
        promotion_mod.append_promotion_log = self._orig_log

    def _gate(self, iteration, cand, base, fake=None):
        promotion_mod.evaluate_candidate_sprt_checkpoints = fake or self._orig_sprt
        return promotion_mod.apply_promotion_gate(iteration, base, cand)

    def test_skipped_spacing_no_arena(self):
        with tempfile.TemporaryDirectory() as tmp:
            cand = os.path.join(tmp, "cand.pth.tar")
            base = os.path.join(tmp, "base.pth.tar")
            with open(cand, "w") as f:
                f.write("candidate")
            with open(base, "w") as f:
                f.write("baseline")
            calls = []

            def fake(*a, **kw):
                calls.append(a)
                return {"outcome": "accept_h1", "promoted": True}

            # iteration 1 with every_n=5 -> skipped_spacing (no arena call).
            r = self._gate(1, cand, base, fake=fake)
            self.assertEqual(r["promotion_status"], "skipped_spacing")
            # No arena ran, so no SPRT-derived verdict fields may exist.
            self.assertNotIn("would_promote", r)
            self.assertEqual(r["checkpoint_retained"], True)
            self.assertNotIn("promoted", r, "ambiguous 'promoted' field must not leak into gate results")
            self.assertEqual(calls, [], "no arena on a spacing-skip iteration")
            # Candidate checkpoint untouched (no copy2).
            with open(cand) as f:
                self.assertEqual(f.read(), "candidate")

    def test_shadow_would_reject_keeps_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            cand = os.path.join(tmp, "cand.pth.tar")
            base = os.path.join(tmp, "base.pth.tar")
            with open(cand, "w") as f:
                f.write("candidate-sentinel")
            with open(base, "w") as f:
                f.write("baseline-sentinel")

            def fake(*a, **kw):
                return {
                    "outcome": "accept_h0",
                    "sprt_stop_reason": "ACCEPT_H0",
                    "games": 50,
                    "candidate_score_rate": 0.4,
                }

            # iteration 5 (5 % 5 == 0) -> promotion iteration, shadow branch.
            r = self._gate(5, cand, base, fake=fake)
            self.assertEqual(r["promotion_status"], "would_reject")
            self.assertFalse(r["would_promote"])
            self.assertEqual(r["checkpoint_retained"], True)
            self.assertEqual(r["baseline_updated"], False)
            # Shadow never reverts the candidate and never writes the baseline.
            with open(cand) as f:
                self.assertEqual(f.read(), "candidate-sentinel")
            self.assertFalse(os.path.exists(promotion_mod.OPERATIONAL_BASELINE_PATH))

    def test_shadow_would_promote_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cand = os.path.join(tmp, "cand.pth.tar")
            base = os.path.join(tmp, "base.pth.tar")
            with open(cand, "w") as f:
                f.write("candidate-sentinel")

            def fake(*a, **kw):
                return {
                    "outcome": "accept_h1",
                    "sprt_stop_reason": "ACCEPT_H1",
                    "games": 60,
                    "candidate_score_rate": 0.6,
                }

            r = self._gate(5, cand, base, fake=fake)
            self.assertEqual(r["promotion_status"], "would_promote")
            self.assertTrue(r["would_promote"])
            self.assertEqual(r["promotion_outcome"], "accept_h1")
            # Shadow mode must not persist the pinned baseline.
            self.assertFalse(os.path.exists(promotion_mod.OPERATIONAL_BASELINE_PATH))


if __name__ == "__main__":
    unittest.main()
