"""Phase 1 self-play quality-gate tests (tag-only telemetry).

Covers the exact semantics the gate depends on: ply counting is ``game_moves``
(not ``fullmove_number``), the threefold event fires when
``outcome(claim_draw=True)`` returns a draw (claim-by-next-move included), the
canonical position key excludes move counters, classification stays orthogonal
to filtering, mode degradation is loud/visible, the worker writes atomic JSONL
+ a nested summary, and the report tool aggregates what the measurement run
needs. No training, shard, or evaluation behavior is touched.
"""

import json
import os
import tempfile
import unittest

import chess
import chess.variant
import torch

import encoding
from config import Config, GeneralSettings, MCTSSettings, SelfplayQualityGateSettings
from data_generation import quality_gate
from search import MCTS_self_play, terminal_value
from tools import quality_gate_report

try:
    import betachess_native as native
except ImportError:  # pragma: no cover - native wheel not built
    native = None

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"
# Observed real pathology: Nb1<->Na3 / Ng8<->Nh6 knight shuffle. python-chess
# fires a threefold draw at ply 7 (claim-by-next-move: black's h6g8 would reach
# the 3rd occurrence of (W b1, B g8)).
KNIGHT_LOOP = ["b1a3", "g8h6", "a3b1", "h6g8", "b1a3", "g8h6", "a3b1"]


def _play_until_terminal(moves):
    """Mirror the active MCTS_self_play loop: terminal is checked AFTER each
    push, and game_moves counts exact plies."""
    board = chess.variant.AntichessBoard()
    game_moves = 0
    unique = set()
    while terminal_value(board) is None and game_moves < len(moves):
        unique.add(quality_gate.position_key_raw(board))
        board.push_uci(moves[game_moves])
        game_moves += 1
    return board, game_moves, unique


def _record_from_board(board, ply_count, unique, uci_moves, gate=None, game_move_limit=80):
    gate = gate or SelfplayQualityGateSettings()
    return quality_gate.build_game_record(
        run_id="run_test",
        iteration=48,
        worker_id=0,
        game_idx=0,
        model_hash="m",
        parent_model_hash=None,
        search_config_hash="s",
        start_fen_hash="f",
        start_source="startpos",
        seed=0,
        shard_id="cpu0",
        board=board,
        game_move_limit=game_move_limit,
        ply_count=ply_count,
        unique_positions=unique,
        white_value=0.0,
        uci_moves=uci_moves,
        gate=gate,
        mode_requested="tag_only",
        mode_effective="tag_only",
        degraded_reason=None,
    )


def _synth_rec(i, worker, source, reason, ply, moves, early, uniq=None, repeat=False):
    return {
        "run_id": "run_test",
        "pipeline_iteration": 48,
        "worker_id": worker,
        "game_index_attempted": i,
        "game_id": f"g{i}",
        "model_hash": "m",
        "parent_model_hash": None,
        "search_config_hash": "s",
        "start_fen_hash": "f",
        "start_source": source,
        "seed": 0,
        "shard_id": "cpu0",
        "mode_requested": "tag_only",
        "mode_effective": "tag_only",
        "degraded_reason": None,
        "display_fen": "",
        "position_key": "k",
        "termination_reason": reason,
        "ply_count": ply,
        "termination_ply": ply,
        "is_short": ply < 30,
        "is_early_threefold": early,
        "threefold_claimable": reason == "threefold_repetition",
        "threefold_detected_ply": ply if reason == "threefold_repetition" else None,
        "unique_position_count": uniq if uniq is not None else ply,
        "repeated_position": repeat,
        "accepted_for_training": True,
        "rejection_reason": None,
        "white_value": 0.0,
        "uci_moves": moves,
    }


class PositionKeyTests(unittest.TestCase):
    def test_position_key_excludes_move_counters(self):
        a = chess.variant.AntichessBoard("8/8/8/8/8/8/8/K6k w - - 0 1")
        b = chess.variant.AntichessBoard("8/8/8/8/8/8/8/K6k w - - 9 30")
        self.assertEqual(quality_gate.position_key(a), quality_gate.position_key(b))
        self.assertNotEqual(a.fen(), b.fen())  # display fen keeps the counters


class TerminationTests(unittest.TestCase):
    def test_threefold_fires_exactly_at_ply_7(self):
        # Documents the active-loop counting contract: the loop exits after
        # game_moves == 7 pushes; outcome(claim_draw=True) reports the draw.
        board, game_moves, _ = _play_until_terminal(KNIGHT_LOOP)
        self.assertEqual(game_moves, 7)
        self.assertEqual(quality_gate.classify_termination(board, 80), "threefold_repetition")

    def test_threefold_knight_loop_record(self):
        board, game_moves, unique = _play_until_terminal(KNIGHT_LOOP)
        rec = _record_from_board(board, game_moves, unique, KNIGHT_LOOP[:game_moves])
        self.assertEqual(rec["termination_reason"], "threefold_repetition")
        self.assertEqual(rec["termination_ply"], 7)
        self.assertEqual(rec["threefold_detected_ply"], 7)
        self.assertTrue(rec["threefold_claimable"])
        self.assertTrue(rec["is_early_threefold"])  # 7 <= 16
        self.assertTrue(rec["is_short"])  # 7 < 30
        self.assertTrue(rec["accepted_for_training"])
        self.assertIsNone(rec["rejection_reason"])
        self.assertTrue(rec["repeated_position"])

    def test_short_decisive_variant_win_is_not_repetition(self):
        # Legal decisive Antichess win (White eliminated all its pieces) in a
        # short game: must be logged distinctly, never as a repetition.
        board = chess.variant.AntichessBoard("8/8/8/8/8/8/8/8 w - - 0 1")
        rec = _record_from_board(board, ply_count=12, unique={1, 2, 3}, uci_moves=["b1a3"])
        self.assertEqual(rec["termination_reason"], "variant_win_white")
        self.assertTrue(rec["is_short"])
        self.assertFalse(rec["is_early_threefold"])
        self.assertFalse(rec["threefold_claimable"])
        self.assertIsNone(rec["threefold_detected_ply"])
        self.assertTrue(rec["accepted_for_training"])

    def test_max_move_cap_reason(self):
        # A still-playable board past game_move_limit is its own reason (the
        # real board's fullmove_number must exceed the cap, not just ply_count).
        board = chess.variant.AntichessBoard("8/8/8/8/8/8/1P6/k7 w - - 0 81")
        rec = _record_from_board(board, ply_count=200, unique={1}, uci_moves=[], game_move_limit=80)
        self.assertEqual(rec["termination_reason"], "max_move_cap")
        self.assertFalse(rec["is_short"])  # 200 >= 30


class ModeResolutionTests(unittest.TestCase):
    def test_disabled_always_off(self):
        g = SelfplayQualityGateSettings(enabled=False, mode="early_stop_replace")
        self.assertEqual(quality_gate.resolve_mode(g), ("off", "off", None))

    def test_tag_only_implemented(self):
        g = SelfplayQualityGateSettings(enabled=True, mode="tag_only")
        self.assertEqual(quality_gate.resolve_mode(g), ("tag_only", "tag_only", None))

    def test_unimplemented_degrades_with_reason(self):
        g = SelfplayQualityGateSettings(enabled=True, mode="exclude_train")
        self.assertEqual(
            quality_gate.resolve_mode(g), ("exclude_train", "tag_only", "mode_not_implemented")
        )

    def test_strict_development_raises(self):
        g = SelfplayQualityGateSettings(enabled=True, mode="early_stop_replace", strict_unimplemented_mode=True)
        with self.assertRaises(NotImplementedError):
            quality_gate.resolve_mode(g)


class AggregatorTests(unittest.TestCase):
    def _agg(self):
        gate = SelfplayQualityGateSettings(warn_repetition_rate_ply12=0.02)
        return quality_gate.GameQualityAggregator(gate, "tag_only", "tag_only", None)

    def test_counts_and_rates(self):
        agg = self._agg()
        for _ in range(57):
            agg.record(_synth_rec(0, 0, "startpos", "variant_win_white", 40, ["b1a3"], early=False, repeat=False))
        agg.record(_synth_rec(0, 0, "startpos", "threefold_repetition", 7, KNIGHT_LOOP[:7], early=True, repeat=True))
        agg.record(_synth_rec(0, 0, "startpos", "threefold_repetition", 11, KNIGHT_LOOP[:7], early=True, repeat=True))
        agg.record(_synth_rec(0, 0, "startpos", "variant_win_black", 12, ["b1a3"], early=False, repeat=False))
        s = agg.summary()
        self.assertEqual(s["attempted_games"], 60)
        self.assertEqual(s["accepted_games"], 60)
        self.assertEqual(s["rejected_games"], 0)
        self.assertEqual(s["rejected_early_threefold_games"], 0)
        self.assertEqual(s["rejected_positions"], 0)
        self.assertAlmostEqual(s["early_threefold_rate_ply12"], 2 / 60, places=6)
        self.assertAlmostEqual(s["early_threefold_rate_ply16"], 2 / 60, places=6)
        self.assertAlmostEqual(s["early_threefold_rate_ply20"], 2 / 60, places=6)
        self.assertEqual(s["termination_reason_histogram"]["threefold_repetition"], 2)
        self.assertEqual(s["warnings"]["warn_threefold_ply12"], True)  # 0.033 > 0.02
        self.assertEqual(s["warnings"]["warn_threefold_ply20"], False)  # 0.033 < 0.05
        self.assertEqual(s["mode_effective"], "tag_only")

    def test_empty(self):
        s = self._agg().summary()
        self.assertEqual(s["attempted_games"], 0)
        self.assertEqual(s["rejection_rate"], 0.0)


class AtomicWriteTests(unittest.TestCase):
    def test_atomic_write(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "out.jsonl")
            quality_gate.atomic_write_text(p, "a\nb\n")
            with open(p, encoding="utf-8") as f:
                self.assertEqual(f.read(), "a\nb\n")
            self.assertFalse(os.path.exists(p + ".tmp"))


class ReportToolTests(unittest.TestCase):
    def test_build_report(self):
        records = []
        loop8 = KNIGHT_LOOP + ["h6g8"]
        for i in range(10):
            records.append(_synth_rec(i, worker=i % 2, source="startpos", reason="threefold_repetition",
                                      ply=7, moves=loop8, early=True, repeat=True))
        for i in range(10, 40):
            records.append(_synth_rec(i, worker=0, source="book", reason="variant_win_white",
                                      ply=40, moves=["b1a3", "g8h6"], early=False, repeat=False))
        report = quality_gate_report.build_report(records, prefix_plies=8, top_k=5)
        self.assertEqual(report["attempted_games"], 40)
        top = report["top_repeated_prefixes"][0]
        self.assertEqual(top["prefix_uci"], loop8)
        self.assertAlmostEqual(top["fraction_early_threefold"], 1.0)
        self.assertAlmostEqual(report["early_threefold_rates"]["rate_ply16"], 10 / 40)
        self.assertEqual(report["by_worker"]["0"]["attempted_games"], 35)  # 30 normal + 5 threefold
        self.assertEqual(report["by_worker"]["1"]["attempted_games"], 5)
        self.assertEqual(report["by_start_source"]["book"]["attempted_games"], 30)
        self.assertEqual(report["by_start_source"]["startpos"]["attempted_games"], 10)

    def test_lifecycle_load(self):
        with tempfile.TemporaryDirectory() as d:
            lp = os.path.join(d, "life.jsonl")
            with open(lp, "w", encoding="utf-8") as f:
                f.write(json.dumps({"iteration": 48, "trainer_input_hash": "parent123",
                                    "candidate_output_hash": "cand456"}) + "\n")
                f.write("not json\n")
            lc = quality_gate_report.load_lifecycle(lp)
            self.assertEqual(lc[48]["parent_checkpoint_hash"], "parent123")
            self.assertEqual(lc[48]["candidate_checkpoint_hash"], "cand456")


@unittest.skipIf(native is None, "betachess_native not built")
class NativeAgreementTests(unittest.TestCase):
    def test_python_native_threefold_agreement(self):
        board = chess.variant.AntichessBoard()
        for u in KNIGHT_LOOP:
            board.push_uci(u)
        py_val = terminal_value(board)
        rs_val = native.replay_terminal_value(START_FEN, KNIGHT_LOOP)
        self.assertEqual(py_val, 0.0)
        self.assertEqual(rs_val, 0.0)
        self.assertEqual(py_val, rs_val)


class SelfPlayIntegrationTests(unittest.TestCase):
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

    def _cfg(self, gate_enabled):
        return Config(
            general=GeneralSettings(resource_mode="manual", num_processes=1),
            mcts=MCTSSettings(game_move_limit=80, num_reads=8),
            selfplay_quality_gate=SelfplayQualityGateSettings(enabled=gate_enabled, mode="tag_only"),
        )

    def test_gate_inert_when_disabled(self):
        net = self._UniformNet()
        with tempfile.TemporaryDirectory() as out:
            MCTS_self_play(net, 0, 0, output_dir=out, num_games=1, num_reads=8, cfg=self._cfg(False))
            self.assertTrue(os.path.exists(os.path.join(out, "_mcts_worker_0_done")))
            self.assertFalse(os.path.exists(os.path.join(out, "_gate_games_worker_0.jsonl")))
            with open(os.path.join(out, "_perf_worker_0.json"), encoding="utf-8") as f:
                perf = json.load(f)
            self.assertIsNone(perf["quality_gate"])

    def test_gate_records_when_enabled(self):
        net = self._UniformNet()
        with tempfile.TemporaryDirectory() as out:
            MCTS_self_play(net, 0, 0, output_dir=out, num_games=1, num_reads=8, cfg=self._cfg(True))
            gate_path = os.path.join(out, "_gate_games_worker_0.jsonl")
            self.assertTrue(os.path.exists(gate_path))
            with open(gate_path, encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertTrue(rec["accepted_for_training"])
            self.assertIsNone(rec["rejection_reason"])
            self.assertEqual(rec["mode_effective"], "tag_only")
            self.assertEqual(rec["worker_id"], 0)
            self.assertEqual(rec["pipeline_iteration"], 0)
            self.assertEqual(rec["shard_id"], "cpu0")
            self.assertEqual(len(rec["uci_moves"]), rec["ply_count"])
            with open(os.path.join(out, "_perf_worker_0.json"), encoding="utf-8") as f:
                perf = json.load(f)
            self.assertEqual(perf["quality_gate"]["attempted_games"], 1)
            self.assertEqual(perf["quality_gate"]["accepted_games"], 1)
            self.assertEqual(perf["quality_gate"]["mode_effective"], "tag_only")


if __name__ == "__main__":
    unittest.main()
