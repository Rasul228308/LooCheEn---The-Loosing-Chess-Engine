"""Tests for the unified Watkins book decoder + validation tooling."""

import os
import unittest

from config import BookValidationSettings, Config
from tools.validate_book import _book_class, _compute_metrics, _win_children
from tools.watkins_book import (
    book_node_count,
    move_to_notation,
    open_win_tree,
    replay_to_fen,
    win_node_info,
)

WATKINS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets", "watkins")
E3C6 = os.path.join(WATKINS, "e3c6.done")
G3A5 = os.path.join(WATKINS, "g3_a5.book")


class MoveNotationTests(unittest.TestCase):
    def test_known_encodings(self):
        self.assertEqual(move_to_notation(0x0314), "e2e3")
        self.assertEqual(move_to_notation(0x0CAA), "c7c6")
        self.assertEqual(move_to_notation(0x0161), "f1b5")
        self.assertEqual(move_to_notation(0x0AA1), "c6b5")
        self.assertEqual(move_to_notation(0x0259), "b2b4")

    def test_promotion_codes(self):
        # C Notate: 2=N, 3=B, 4=R, 5=Q, 6=K.
        self.assertEqual(move_to_notation(0x2201), "a2b1n")
        self.assertEqual(move_to_notation(0x3201), "a2b1b")
        self.assertEqual(move_to_notation(0x4201), "a2b1r")
        self.assertEqual(move_to_notation(0x5201), "a2b1q")
        self.assertEqual(move_to_notation(0x6201), "a2b1k")

    def test_null_markers(self):
        self.assertEqual(move_to_notation(0xFEDC), "NULL")
        self.assertEqual(move_to_notation(0x0EDC), "NULL")


class BookClassTests(unittest.TestCase):
    def test_zero_ness(self):
        self.assertEqual(_book_class(0, 0), "draw")
        self.assertEqual(_book_class(0, 1), "lost")  # good==0 -> side to move lost
        self.assertEqual(_book_class(1, 0), "won")  # bad==0 -> side to move won
        self.assertEqual(_book_class(1, 1), "unproven")


class WintreeTests(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(E3C6), "e3c6.done not present")
    def test_prolog_reconstructs_legal_root(self):
        mm, size, prolog = open_win_tree(E3C6)
        self.assertEqual(size, 2168148)
        uci = [move_to_notation(m) for m in prolog]
        self.assertEqual(uci, ["e2e3", "c7c6", "f1b5", "c6b5", "b2b4"])
        fen = replay_to_fen(uci)
        self.assertIsNotNone(fen)
        self.assertIn(" b ", fen)  # black to move after 3.b4

    @unittest.skipUnless(os.path.exists(E3C6), "e3c6.done not present")
    def test_child_walk_yields_legal_moves(self):
        from tools.validate_book import _seed_board

        mm, size, prolog = open_win_tree(E3C6)
        uci = [move_to_notation(m) for m in prolog]
        root_fen = replay_to_fen(uci)
        # node 1 (a7a5) is the first child of the prolog-root; its own children
        # (e.g. b4a5) must be legal moves from node 1's position.
        board = _seed_board(root_fen, mm, 1)
        self.assertIsNotNone(board)
        for c in _win_children(mm, 1):
            mv = board.parse_uci(move_to_notation(int(mm[c - 1]["move"])))
            self.assertIn(mv, board.legal_moves, mv)

    @unittest.skipUnless(os.path.exists(E3C6), "e3c6.done not present")
    def test_node_structure(self):
        mm, _size, _prolog = open_win_tree(E3C6)
        d = int(mm[0]["data"])
        info = win_node_info(d, 1)
        self.assertEqual(info["kind"], "child")
        self.assertEqual(info["child"], 2)


class BookFormatTests(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(G3A5), "g3_a5.book not present")
    def test_node_count_header(self):
        self.assertEqual(book_node_count(G3A5), 17567091)


class MetricsTests(unittest.TestCase):
    def test_compute_metrics(self):
        results = [
            # won position: top1 is the winning move -> win_top1 hit
            {"fen": "a", "classification": "won", "value": 0.9, "top1": "g2g3",
             "top5": ["g2g3", "x", "y", "z", "w"], "winning_moves": ["g2g3"], "moves": {}},
            # won position: top1 not winning, but top5 has it
            {"fen": "b", "classification": "won", "value": 0.8, "top1": "x",
             "top5": ["x", "g2g3", "y", "z", "w"], "winning_moves": ["g2g3"], "moves": {}},
            # lost position: value negative correct
            {"fen": "c", "classification": "lost", "value": -0.9, "top1": "x",
             "top5": [], "winning_moves": [], "moves": {}},
            # lost position: value positive wrong
            {"fen": "d", "classification": "lost", "value": 0.9, "top1": "x",
             "top5": [], "winning_moves": [], "moves": {}},
        ]
        m = _compute_metrics(results)
        self.assertEqual(m["n_positions"], 4)
        self.assertEqual(m["win_move_top1"], 0.5)  # 1 of 2
        self.assertEqual(m["win_move_top5"], 1.0)  # 2 of 2
        self.assertEqual(m["value_accuracy"], 0.75)  # 3 of 4
        self.assertEqual(m["by_class"], {"won": 2, "lost": 2})

    def test_mixed_loss_rate(self):
        results = [
            {"fen": "m1", "classification": "unproven", "value": 0.0, "top1": "bad",
             "top5": ["bad"], "winning_moves": ["good"], "moves": {"good": "won", "bad": "loss"}},
        ]
        m = _compute_metrics(results)
        self.assertEqual(m["n_mixed_positions"], 1)
        self.assertEqual(m["loss_move_rate"], 1.0)


class ConfigTests(unittest.TestCase):
    def test_book_validation_default_off(self):
        cfg = Config()
        self.assertIsInstance(cfg.book_validation, BookValidationSettings)
        self.assertFalse(cfg.book_validation.enabled)
        self.assertEqual(cfg.book_validation.book_dir, "datasets/watkins")


if __name__ == "__main__":
    unittest.main()
