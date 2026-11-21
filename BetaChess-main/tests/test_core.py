import os
import pickle
import random
import tempfile
import unittest

import chess
import chess.pgn
import chess.variant
import numpy as np
import torch

import beta_chess
import encoding
from evaluation import arena as evaluation
from evaluation.endgame import _wdl_true_classes
from search import (
    MCTSProfiler,
    UCT_search,
    terminal_value,
    white_result_value,
)


class UniformNet(torch.nn.Module):
    def forward(self, x):
        batch_size = x.shape[0]
        policy = torch.full(
            (batch_size, encoding.MOVE_REPRESENTATION_SIZE),
            1.0 / encoding.MOVE_REPRESENTATION_SIZE,
            dtype=torch.float32,
            device=x.device,
        )
        value = torch.zeros((batch_size, 3), dtype=torch.float32, device=x.device)
        value[:, 1] = 1.0
        moves_left = torch.zeros((batch_size, 1), dtype=torch.float32, device=x.device)
        return policy, value, moves_left


class EncodingTests(unittest.TestCase):
    def test_start_position_legal_moves_roundtrip(self):
        board = chess.variant.AntichessBoard()
        for move in board.legal_moves:
            encoded = encoding.encode_action(move, board)
            self.assertEqual(encoding.decode_action(encoded, board), move)

    def test_king_promotion_is_distinct_and_roundtrips(self):
        cases = [
            "8/4P3/8/8/8/8/8/4k3 w - - 0 1",       # white straight
            "5r2/4P3/8/8/8/8/8/4k3 w - - 0 1",     # white capture
            "4K3/8/8/8/8/8/4p3/5R2 b - - 0 1",     # black capture
        ]
        for fen in cases:
            board = chess.variant.AntichessBoard(fen)
            promos = [m for m in board.legal_moves if m.promotion]
            encoded = {m.uci(): encoding.encode_action(m, board) for m in promos}
            self.assertEqual(len(set(encoded.values())), len(encoded), encoded)
            for move in promos:
                idx = encoding.encode_action(move, board)
                self.assertEqual(encoding.decode_action(idx, board), move)

    def test_random_antichess_legal_moves_roundtrip(self):
        rng = random.Random(7)

        for _ in range(8):
            board = chess.variant.AntichessBoard()
            for _ in range(24):
                legal_moves = list(board.legal_moves)
                if not legal_moves or board.outcome(claim_draw=True) is not None:
                    break

                for move in legal_moves:
                    encoded = encoding.encode_action(move, board)
                    self.assertEqual(encoding.decode_action(encoded, board), move)

                board.push(rng.choice(legal_moves))


class MCTSTests(unittest.TestCase):
    def test_terminal_value_is_side_to_move_perspective(self):
        white_to_move_win = chess.variant.AntichessBoard.empty()
        self.assertEqual(terminal_value(white_to_move_win), 1.0)
        self.assertEqual(white_result_value(white_to_move_win), 1.0)

        black_to_move_win = chess.variant.AntichessBoard("8/8/8/8/8/8/P7/8 b - - 0 1")
        self.assertEqual(terminal_value(black_to_move_win), 1.0)
        self.assertEqual(white_result_value(black_to_move_win), -1.0)

        stalemate_draw = chess.variant.AntichessBoard("8/8/8/8/8/8/8/K7 w - - 0 1")
        self.assertEqual(terminal_value(stalemate_draw), 0.0)
        self.assertEqual(white_result_value(stalemate_draw), 0.0)

    def test_eval_search_can_disable_root_noise(self):
        board = chess.variant.AntichessBoard()
        net = UniformNet()

        _, root = UCT_search(board, 1, net, search_mode="eval")

        expected_prior = 1.0 / len(root.action_idxes)
        self.assertTrue(root.is_expanded)
        self.assertAlmostEqual(float(root.child_priors.sum()), 1.0, places=5)
        self.assertTrue(
            np.allclose(
                root.child_priors,
                np.full(root.action_idxes.shape, expected_prior, dtype=np.float32),
                atol=1e-6,
            )
        )

    def test_mcts_profiler_records_phase_times(self):
        board = chess.variant.AntichessBoard()
        net = UniformNet()
        profiler = MCTSProfiler()

        UCT_search(board, 2, net, search_mode="eval", profiler=profiler)

        rows = profiler.summary_rows()
        phases = {row["phase"] for row in rows}
        self.assertGreater(profiler.total_seconds(), 0.0)
        self.assertIn("select_leaf", phases)
        self.assertIn("network_inference", phases)
        self.assertIn("backup", phases)

    def test_node_terminal_value_is_cached(self):
        # Legacy UCTNode was retired; terminal caching now lives in the native
        # Rust search (SearchNode::terminal_value). The native-side behavior is
        # covered by the terminal-root tests in tests/test_native.py.
        board = chess.variant.AntichessBoard.empty()
        self.assertEqual(terminal_value(board), 1.0)


class EvaluationTests(unittest.TestCase):
    def test_candidate_score_respects_color(self):
        self.assertEqual(evaluation.score_for_candidate("1-0", chess.WHITE), 1.0)
        self.assertEqual(evaluation.score_for_candidate("0-1", chess.WHITE), 0.0)
        self.assertEqual(evaluation.score_for_candidate("0-1", chess.BLACK), 1.0)
        self.assertEqual(evaluation.score_for_candidate("1-0", chess.BLACK), 0.0)
        self.assertEqual(evaluation.score_for_candidate("1/2-1/2", chess.WHITE), 0.5)

    def test_promotion_passed_uses_score_rate(self):
        self.assertTrue(
            evaluation.promotion_passed(
                {"games": 4, "candidate_score_rate": 0.625},
                promotion_score=0.55,
            )
        )
        self.assertFalse(
            evaluation.promotion_passed(
                {"games": 4, "candidate_score_rate": 0.5},
                promotion_score=0.55,
            )
        )
        self.assertFalse(
            evaluation.promotion_passed(
                {"games": 0, "candidate_score_rate": 1.0},
                promotion_score=0.55,
            )
        )

    def test_endgame_wdl_class_mapping_matches_value_head(self):
        from beta_chess.loss import scalar_value_to_wdl

        values = np.array([-1.0, 0.0, 1.0])
        true_classes = _wdl_true_classes(values)
        np.testing.assert_array_equal(true_classes, np.array([2, 1, 0]))

        t = torch.tensor([-1.0, 0.0, 1.0])
        model_classes = torch.argmax(scalar_value_to_wdl(t), dim=1).numpy()
        np.testing.assert_array_equal(true_classes, model_classes)

    def test_loss_handles_mixed_moves_left_batch(self):
        from beta_chess.loss import ChessLoss

        criterion = ChessLoss()
        batch = 8
        value_target = torch.tensor([1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0])
        value_pred = torch.rand(batch, 3).softmax(1)
        policy_target = torch.zeros(batch, 4672)
        policy_target[:, 0] = 1.0
        policy_pred = torch.rand(batch, 4672).log_softmax(1)
        moves_left_pred = torch.rand(batch, 1).sigmoid()

        mixed = torch.full((batch,), float("nan"))
        mixed[:3] = torch.tensor([0.5, 0.4, 0.3])
        loss, *_ = criterion(
            value_target,
            value_pred,
            policy_target,
            policy_pred,
            target_moves_left=mixed,
            moves_left_pred=moves_left_pred,
            return_parts=True,
        )
        self.assertTrue(torch.isfinite(loss))

        all_valid = torch.full((batch,), 0.5)
        loss, *_ = criterion(
            value_target,
            value_pred,
            policy_target,
            policy_pred,
            target_moves_left=all_valid,
            moves_left_pred=moves_left_pred,
            return_parts=True,
        )
        self.assertTrue(torch.isfinite(loss))

        all_invalid = torch.full((batch,), float("nan"))
        loss, *_ = criterion(
            value_target,
            value_pred,
            policy_target,
            policy_pred,
            target_moves_left=all_invalid,
            moves_left_pred=moves_left_pred,
            return_parts=True,
        )
        self.assertTrue(torch.isfinite(loss))


class TrainingDataTests(unittest.TestCase):
    def test_dict_row_can_use_move_index_and_source_weights(self):
        board = chess.variant.AntichessBoard()
        move = next(iter(board.legal_moves))
        move_index = encoding.encode_action(move, board)
        state = encoding.encode_board(board)

        rows = beta_chess._coerce_dataset_rows(
            [
                {
                    "state": state,
                    "move_index": move_index,
                    "source": "lichess",
                    "value": 1.0,
                    "policy_weight": 0.3,
                    "value_weight": 0.0,
                }
            ]
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1].shape, (encoding.MOVE_REPRESENTATION_SIZE,))
        self.assertEqual(int(rows[0][1].argmax()), move_index)
        self.assertAlmostEqual(float(rows[0][1].sum()), 1.0)
        self.assertEqual(rows[0][6], "lichess")
        self.assertAlmostEqual(rows[0][4], 0.3)
        self.assertAlmostEqual(rows[0][5], 0.0)

    def test_old_selfplay_rows_remain_dataset_compatible(self):
        board = chess.variant.AntichessBoard()
        state = encoding.encode_board(board)
        policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        policy[encoding.legal_action_indices(board)[0]] = 1.0

        rows = beta_chess._coerce_dataset_rows([[state, policy, -1.0]])
        dataset = beta_chess.BoardData(np.array(rows, dtype=object))
        sample = dataset[0]

        # Sparse-policy 14-tuple: X, indices, probs, local ptr, value, q,
        # pw, vw, source, moves_left, origin_kind, origin_iteration, legal_indices, legal_row_ptr.
        self.assertEqual(len(sample), 14)
        self.assertEqual(sample[0].shape, (encoding.INPUT_CHANNELS, 8, 8))
        self.assertEqual(len(sample[1]), 1)  # one-hot row -> k=1 target
        np.testing.assert_array_equal(sample[3], np.array([0, 1], dtype=np.int64))
        self.assertEqual(sample[8], beta_chess.SOURCE_CODES["selfplay"])
        # Legacy self-play rows carry no legal mask: empty indices + [0, 0] ptr.
        self.assertEqual(len(sample[12]), 0)
        np.testing.assert_array_equal(sample[13], np.array([0, 0], dtype=np.int64))

    def test_chess_loss_respects_zero_value_weight(self):
        criterion = beta_chess.ChessLoss()
        target_policy = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        policy_pred = torch.tensor([[0.5, 0.5], [0.5, 0.5]]).log()
        target_value = torch.tensor([1.0, -1.0])
        value_pred = torch.tensor([[0.99, 0.005, 0.005], [0.005, 0.005, 0.99]])
        policy_weight = torch.ones(2)
        value_weight = torch.zeros(2)

        loss, policy_loss, value_loss, moves_left_loss = criterion(
            target_value,
            value_pred,
            target_policy,
            policy_pred,
            policy_weight,
            value_weight,
            return_parts=True,
        )

        self.assertAlmostEqual(float(loss), float(policy_loss), places=6)
        self.assertAlmostEqual(float(value_loss), 0.0, places=6)
        self.assertAlmostEqual(float(moves_left_loss), 0.0, places=6)

    def test_npz_shard_loading_and_source_fraction_limits(self):
        board = chess.variant.AntichessBoard()
        state = encoding.encode_board(board)
        move_index = encoding.legal_action_indices(board)[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            shard_path = os.path.join(tmpdir, "lichess_shard_000000.npz")
            np.savez_compressed(
                shard_path,
                states=np.asarray([state], dtype=np.float32),
                moves=np.asarray([move_index], dtype=np.int32),
                values=np.asarray([0.0], dtype=np.float32),
                sources=np.full(1, "lichess"),
                policy_weights=np.asarray([0.15], dtype=np.float32),
                value_weights=np.asarray([0.0], dtype=np.float32),
            )
            cd = beta_chess._load_training_shard(shard_path, "lichess")

        self.assertIsNotNone(cd)
        self.assertEqual(len(cd), 1)
        self.assertEqual(beta_chess.SOURCE_CODE_TO_LABEL[int(cd.sources[0])], "lichess")
        self.assertAlmostEqual(float(cd.policy_weights[0]), 0.15)
        self.assertAlmostEqual(float(cd.value_weights[0]), 0.0)

        selfplay_rows = [[state, move_index, 0.0, "selfplay", 1.0] for _ in range(10)]
        lichess_rows = [[state, move_index, 0.0, "lichess", 0.15, 0.0] for _ in range(100)]
        combined_cd = beta_chess.rows_to_columnar(beta_chess._coerce_dataset_rows(selfplay_rows + lichess_rows))
        fraction_limits = {"lichess": 0.2}
        limited = beta_chess.apply_source_fraction_limits_columnar(combined_cd, fraction_limits=fraction_limits)
        lichess_mask = limited.sources == beta_chess.SOURCE_CODES["lichess"]
        self.assertLessEqual(int(lichess_mask.sum()), int(0.2 * len(combined_cd)))
        self.assertEqual(len(limited) - int(lichess_mask.sum()), 10)

        only_lichess_cd = beta_chess.rows_to_columnar(
            beta_chess._coerce_dataset_rows([[state, move_index, 0.0, "lichess", 0.15, 0.0] for _ in range(100)])
        )
        limited_single = beta_chess.apply_source_fraction_limits_columnar(
            only_lichess_cd, fraction_limits=fraction_limits
        )
        self.assertGreater(len(limited_single), 0)
        self.assertLessEqual(len(limited_single), int(0.2 * len(only_lichess_cd)))

    def test_external_pickle_rows_use_directory_fallback_source(self):
        board = chess.variant.AntichessBoard()
        state = encoding.encode_board(board)
        policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        policy[encoding.legal_action_indices(board)[0]] = 1.0

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "legacy_rows.pkl")
            with open(path, "wb") as out:
                pickle.dump([[state, policy, 0.0]], out)
            cd = beta_chess._load_training_shard(path, "lichess")

        self.assertIsNotNone(cd)
        self.assertEqual(len(cd), 1)
        # Fallback source normalized to the lichess code.
        self.assertEqual(int(cd.sources[0]), beta_chess.SOURCE_CODES["lichess"])

    def test_flip_board_lr_roundtrip(self):
        board = chess.variant.AntichessBoard()
        for _ in range(8):
            legal = list(board.legal_moves)
            if not legal or board.outcome(claim_draw=True) is not None:
                break
            board.push(random.choice(legal))
        original = encoding.encode_board(board)
        flipped_once = encoding.flip_board_lr(original)
        flipped_twice = encoding.flip_board_lr(flipped_once)
        self.assertTrue(np.allclose(original, flipped_twice, atol=1e-6))

    def test_flip_board_lr_swaps_pieces(self):
        board = chess.variant.AntichessBoard()
        original = encoding.encode_board(board)
        flipped = encoding.flip_board_lr(original)
        # White pieces (channels 0-5) in original should match black (6-11) in flipped
        # after mirroring the file dimension. Check that piece counts swap.
        original_white = original[:, :, 0:6].sum()
        original_black = original[:, :, 6:12].sum()
        flipped_white = flipped[:, :, 0:6].sum()
        flipped_black = flipped[:, :, 6:12].sum()
        self.assertAlmostEqual(float(original_white), float(flipped_black), places=5)
        self.assertAlmostEqual(float(original_black), float(flipped_white), places=5)
        # Side-to-move should stay the same
        self.assertAlmostEqual(float(original[:, :, 12].mean()), float(flipped[:, :, 12].mean()), places=5)

    def test_flip_policy_lr_requires_board(self):
        policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        with self.assertRaises(ValueError):
            encoding.flip_policy_lr(policy)

    def test_flip_policy_lr_preserves_sum(self):
        board = chess.variant.AntichessBoard()
        policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        legal_indices = encoding.legal_action_indices(board)
        for idx in legal_indices:
            policy[idx] = 1.0 / len(legal_indices)
        original_sum = float(policy.sum())
        flipped = encoding.flip_policy_lr(policy, board)
        self.assertAlmostEqual(float(flipped.sum()), original_sum, places=5)

    def test_flip_policy_lr_king_promotion_planes(self):
        cases = [
            "8/4P3/8/8/8/8/8/4k3 w - - 0 1",
            "5r2/4P3/8/8/8/8/8/4k3 w - - 0 1",
            "4K3/8/8/8/8/8/4p3/5R2 b - - 0 1",
        ]
        for fen in cases:
            board = chess.variant.AntichessBoard(fen)
            promos = [m for m in board.legal_moves if m.promotion == chess.KING]
            self.assertTrue(promos, fen)
            for move in promos:
                idx = encoding.encode_action(move, board)
                policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
                policy[idx] = 1.0
                flipped = encoding.flip_policy_lr(policy, board)
                expected = encoding.mirror_action_index(idx, chess.PAWN)
                self.assertEqual(set(np.where(flipped > 0)[0].tolist()), {expected})
                self.assertAlmostEqual(float(flipped.sum()), 1.0, places=6)

    def test_flip_policy_lr_legal_moves_match(self):
        board = chess.variant.AntichessBoard()
        policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        legal_indices = encoding.legal_action_indices(board)
        for idx in legal_indices:
            policy[idx] = 1.0 / len(legal_indices)
        flipped = encoding.flip_policy_lr(policy, board)

        # Verify: for each original legal action, the mirrored action
        # appears in the flipped policy, and vice versa.
        mirrored_indices = {encoding.mirror_action_index(a) for a in legal_indices}
        flipped_nonzero = set(np.where(flipped > 0)[0].tolist())
        self.assertEqual(
            mirrored_indices,
            flipped_nonzero,
            "Every mirrored legal action must map 1:1 to a non-zero flipped entry",
        )

    def test_source_quota_sampler_respects_quotas(self):
        board = chess.variant.AntichessBoard()
        state = encoding.encode_board(board)
        policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        legal = encoding.legal_action_indices(board)
        policy[legal[0]] = 1.0

        rows = []
        for _ in range(70):
            rows.append([state.copy(), policy.copy(), 0.0, 0.0, 1.0, 1.0, "selfplay", float("nan")])
        for _ in range(20):
            rows.append([state.copy(), policy.copy(), 0.0, 0.0, 0.15, 0.0, "lichess", float("nan")])
        for _ in range(10):
            rows.append([state.copy(), policy.copy(), 0.0, 0.0, 0.2, 0.0, "book", float("nan")])

        dataset = np.array(rows, dtype=object)
        board_data = beta_chess.BoardData(dataset)
        sampler = beta_chess.SourceQuotaBatchSampler(
            board_data, batch_size=16, source_quotas={"selfplay": 0.7, "lichess": 0.2, "book": 0.1}
        )

        first_batch = next(iter(sampler))
        self.assertEqual(len(first_batch), 16)
        sources_in_batch = [str(board_data.sources[idx]) for idx in first_batch]
        self.assertGreaterEqual(sources_in_batch.count("selfplay"), 10)
        self.assertGreaterEqual(sources_in_batch.count("lichess"), 2)
        self.assertGreaterEqual(sources_in_batch.count("book"), 1)

    def test_source_quota_sampler_empty_source(self):
        board = chess.variant.AntichessBoard()
        state = encoding.encode_board(board)
        policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        legal = encoding.legal_action_indices(board)
        policy[legal[0]] = 1.0

        rows = []
        for _ in range(50):
            rows.append([state.copy(), policy.copy(), 0.0, 0.0, 1.0, 1.0, "selfplay", float("nan")])

        dataset = np.array(rows, dtype=object)
        board_data = beta_chess.BoardData(dataset)
        sampler = beta_chess.SourceQuotaBatchSampler(
            board_data, batch_size=8, source_quotas={"lichess": 0.5, "selfplay": 0.5}
        )

        all_indices = []
        for batch in sampler:
            all_indices.extend(batch)
        self.assertGreater(len(all_indices), 0)
        self.assertLessEqual(len(all_indices), len(rows))
        for idx in all_indices:
            self.assertIsInstance(idx, int)
            self.assertGreaterEqual(idx, 0)
            self.assertLess(idx, len(rows))

    def test_source_quota_sampler_full_epoch_coverage(self):
        # Pointer-based rewrite must consume every index exactly once per
        # epoch (the old consumed-set scan did too, but was O(batches*total)).
        board = chess.variant.AntichessBoard()
        state = encoding.encode_board(board)
        policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        legal = encoding.legal_action_indices(board)
        policy[legal[0]] = 1.0

        rows = []
        for _ in range(70):
            rows.append([state.copy(), policy.copy(), 0.0, 0.0, 1.0, 1.0, "selfplay", float("nan")])
        for _ in range(20):
            rows.append([state.copy(), policy.copy(), 0.0, 0.0, 0.15, 0.0, "lichess", float("nan")])
        for _ in range(10):
            rows.append([state.copy(), policy.copy(), 0.0, 0.0, 0.2, 0.0, "book", float("nan")])

        dataset = np.array(rows, dtype=object)
        board_data = beta_chess.BoardData(dataset)
        sampler = beta_chess.SourceQuotaBatchSampler(
            board_data, batch_size=16, source_quotas={"selfplay": 0.7, "lichess": 0.2, "book": 0.1}
        )

        for _epoch in range(3):
            seen = set()
            batches = 0
            for batch in sampler:
                batches += 1
                # every batch full except the final (partial) one
                if batches < len(sampler):
                    self.assertEqual(len(batch), 16)
                self.assertEqual(len(set(batch)), len(batch), "duplicate index within a batch")
                for idx in batch:
                    self.assertNotIn(idx, seen, f"index {idx} consumed twice in one epoch")
                    seen.add(idx)
            self.assertEqual(seen, set(range(len(rows))), "every index consumed exactly once")
            self.assertEqual(batches, len(sampler))

    def test_training_noop_fail_fast(self):
        # The iter20-23 incident guard: training that reports success but
        # produces a byte-identical checkpoint must raise and mark the
        # iteration invalid (never a false 'completed' label).
        import shutil

        from pipeline import _fail_fast_on_noop

        ckpt_backup = "training_checkpoint.json"
        backup = None
        if os.path.exists(ckpt_backup):
            backup = ckpt_backup + ".testbak"
            shutil.copy2(ckpt_backup, backup)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p = os.path.join(tmp, "ckpt.pth.tar")
                with open(p, "wb") as f:
                    f.write(b"identical-bytes")
                with self.assertRaises(RuntimeError):
                    _fail_fast_on_noop(0, p, p, {"epochs": 5, "param_delta_norm": 0.0})
                # No-op with a large delta (real training) must NOT raise.
                _fail_fast_on_noop(0, p, p, {"epochs": 5, "param_delta_norm": 1.0})
                # Explicit skip path (epochs == 0) must NOT raise.
                _fail_fast_on_noop(0, p, p, {"epochs": 0, "param_delta_norm": None})
        finally:
            if backup:
                shutil.copy2(backup, ckpt_backup)
                os.remove(backup)


if __name__ == "__main__":
    unittest.main()
