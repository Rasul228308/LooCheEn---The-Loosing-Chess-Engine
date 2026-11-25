"""Tests for the concurrent arena tournament and its statistics."""

import gzip
import json
import os
import tempfile
import unittest

import evaluation.arena_tournament as at

VALID_LINE = "b2b3 b7b6 g2g3 g7g6 e2e3 f8h6 f1a6 b8a6"
VALID_FEN = "r1bqk1nr/p1pppp1p/np4pb/8/8/1P2P1P1/P1PP1P1P/RNBQK1NR w - - 0 5"
FORCED_LINE = "e2e3 b7b5 f1b5 g8h6 b5d7 b8d7 g2g4 h6g4"


def _write_rows(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


class OpeningSamplingTests(unittest.TestCase):
    def test_samples_seeded_non_forced_unique_opening(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "validation.jsonl.gz")
            rows = [
                {"split": "validation", "ply": 9, "opening_prefix_8": VALID_LINE, "game_id": "a"},
                {"split": "validation", "ply": 9, "opening_prefix_8": VALID_LINE, "game_id": "b"},
                {"split": "validation", "ply": 9, "opening_prefix_8": FORCED_LINE, "game_id": "forced"},
                {"split": "train", "ply": 9, "opening_prefix_8": VALID_LINE, "game_id": "train"},
            ]
            _write_rows(path, rows)
            first = at.sample_validation_openings(path, count=1, seed=7)
            second = at.sample_validation_openings(path, count=1, seed=7)
            self.assertEqual(first, second)
            self.assertEqual(len(first), 1)
            self.assertEqual(first[0]["moves"], VALID_LINE.split())
            self.assertEqual(first[0]["fen"], VALID_FEN)

            with self.assertRaises(ValueError):
                at.sample_validation_openings(path, count=2, seed=7)


class StatisticsTests(unittest.TestCase):
    def test_wilson_interval(self):
        lo, hi = at.wilson_interval(0.5, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)
        self.assertEqual(at.wilson_interval(0.0, 10)[0], 0.0)

    def test_elo_from_score(self):
        self.assertAlmostEqual(at.elo_from_score(0.5), 0.0, places=9)
        self.assertAlmostEqual(at.elo_from_score(0.75), 190.8486, places=3)
        self.assertIsNone(at.elo_from_score(0.0))
        self.assertIsNone(at.elo_from_score(1.0))

    def test_bradley_terry_recovers_ratings_and_anchors(self):
        records = []
        probabilities = {
            ("A", "B"): 0.75,
            ("A", "C"): 0.25,
            ("B", "C"): 0.1,
        }
        for (white, black), p in probabilities.items():
            for rep in range(20):
                records.append(
                    {
                        "white": white,
                        "black": black,
                        "score": p,
                        "pairing": f"{white}:{black}",
                        "opening": rep,
                    }
                )
        ratings = at.fit_bradley_terry(records, anchor="A")
        self.assertAlmostEqual(ratings["A"], 0.0, places=9)
        self.assertAlmostEqual(ratings["B"], -190.8486, places=3)
        self.assertAlmostEqual(ratings["C"], 190.8486, places=2)

    def test_bootstrap_is_centered_and_anchored(self):
        records = []
        for rep in range(10):
            records.append(
                {
                    "white": "A",
                    "black": "B",
                    "score": 0.75,
                    "pairing": "A:B",
                    "opening": rep,
                }
            )
            records.append(
                {
                    "white": "B",
                    "black": "A",
                    "score": 0.25,
                    "pairing": "A:B",
                    "opening": rep,
                }
            )
        boot = at.bootstrap_elo(records, anchor="A", n_boot=20, seed=3)
        self.assertEqual(boot["A"]["elo"], 0.0)
        lo, hi = boot["B"]["ci95"]
        self.assertLessEqual(lo, boot["B"]["elo"])
        self.assertGreaterEqual(hi, boot["B"]["elo"])

    def test_summarize_pairing_and_king_bucket(self):
        records = [
            {
                "candidate_score": 1.0,
                "opening": 0,
                "termination": "variant_win_white",
                "king_promotion_played": True,
                "king_promotion_available": True,
            },
            {
                "candidate_score": 0.0,
                "opening": 0,
                "termination": "variant_win_black",
                "king_promotion_played": False,
                "king_promotion_available": True,
            },
            {
                "candidate_score": 0.5,
                "opening": 1,
                "termination": "max_fullmove_cap",
                "king_promotion_played": False,
                "king_promotion_available": False,
            },
        ]
        row = at.summarize_pairing(records, "cand", "base")
        self.assertEqual((row["wins"], row["draws"], row["losses"]), (1, 1, 1))
        self.assertEqual(row["king_games_played"]["games"], 1)
        self.assertEqual(row["king_games_available"]["games"], 2)
        self.assertEqual(row["elo_estimate"], 0.0)
        self.assertEqual(row["pairs"], 2)

    def test_replay_king_flags(self):
        import chess

        played, available = at._replay_king_flags(VALID_LINE.split(), chess.STARTING_FEN)
        self.assertFalse(played)
        self.assertFalse(available)


class CombineTests(unittest.TestCase):
    def test_combine_honours_non_default_anchor(self):
        def payload(candidate, baseline, score):
            recs = []
            for opening in (0, 1):
                for white, black, s in (
                    (candidate, baseline, score),
                    (baseline, candidate, 1.0 - score),
                ):
                    recs.append(
                        {
                            "pairing": f"{candidate}:{baseline}",
                            "opening": opening,
                            "white": white,
                            "black": black,
                            "score": s,
                        }
                    )
            return {
                "meta": {
                    "reads": 1,
                    "workers": 1,
                    "max_fullmoves": 1,
                    "validation": "unused",
                    "wall_seconds": 1.0,
                },
                "models": {candidate: {"sha256": "a"}, baseline: {"sha256": "b"}},
                "openings": [{"moves": []}],
                "pairings": [{"candidate": candidate, "baseline": baseline, "game_results": recs}],
            }

        with tempfile.TemporaryDirectory() as tmp:
            first = os.path.join(tmp, "first.json")
            second = os.path.join(tmp, "second.json")
            with open(first, "w", encoding="utf-8") as f:
                json.dump(payload("new", "old", 0.75), f)
            with open(second, "w", encoding="utf-8") as f:
                json.dump(payload("new", "other", 0.75), f)
            result = at.combine_outputs([first, second], anchor="old", bootstrap=5, seed=1)

        self.assertEqual(result["meta"]["anchor"], "old")
        table = {row["model"]: row for row in result["elo_table"]}
        self.assertEqual(table["old"]["elo"], 0.0)
        self.assertEqual(table["old"]["elo_ci95"], [0.0, 0.0])
        self.assertGreater(table["new"]["elo"], 0.0)


if __name__ == "__main__":
    unittest.main()
