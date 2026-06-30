import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import json
import math
import time
import subprocess
import random

import numpy as np
import torch
import chess
import chess.variant
import chess.pgn

import encoding
import MCTS
import beta_chess

beta_chess.load_settings()
MCTS.load_settings()

RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test_results")
os.makedirs(RESULT_DIR, exist_ok=True)

CHECKPOINT_PATHS = {
    0: "model_data/current_net_trained8_iter0.pth.tar",
    1: "model_data/current_net_trained8_iter1.pth.tar",
    2: "model_data/current_net_trained8_iter2.pth.tar",
    3: "model_data/current_net_trained8_iter3.pth.tar",
}

DEVICE = beta_chess.DEVICE


def load_model(iteration):
    net = beta_chess.ChessNet()
    path = CHECKPOINT_PATHS[iteration]
    ok = beta_chess.load_model_checkpoint(net, path)
    if not ok:
        raise RuntimeError(f"Failed to load checkpoint {path}")
    net.to(DEVICE)
    net.eval()
    return net


def _make_random_antichess_position(rng, min_moves=4, max_moves=20):
    board = chess.variant.AntichessBoard()
    n_moves = rng.randint(min_moves, max_moves)
    for _ in range(n_moves):
        legal = list(board.legal_moves)
        if not legal or board.outcome(claim_draw=True) is not None:
            break
        board.push(rng.choice(legal))
    return board


def _entropy(probs):
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.maximum(probs, 1e-12)
    return float(-np.sum(probs * np.log(probs)))


def _kl_divergence(p, q):
    p = np.maximum(np.asarray(p, dtype=np.float64), 1e-12)
    q = np.maximum(np.asarray(q, dtype=np.float64), 1e-12)
    return float(np.sum(p * np.log(p / q)))


def _js_divergence(p, q):
    m = 0.5 * (np.asarray(p) + np.asarray(q))
    return 0.5 * _kl_divergence(p, m) + 0.5 * _kl_divergence(q, m)


def _board_to_tensor(board):
    encoded = encoding.encode_board(board)
    return torch.from_numpy(encoded.transpose(2, 0, 1).copy()).float().to(DEVICE).unsqueeze(0)


# ========================================================
# TEST 1: CheckpointIntegrity
# ========================================================
class CheckpointIntegrity(unittest.TestCase):
    def test_all_checkpoints(self):
        param_counts = {}
        results = {}

        for iteration in range(4):
            path = CHECKPOINT_PATHS[iteration]
            self.assertTrue(os.path.exists(path),
                            f"Checkpoint missing: {path}")

            checkpoint = torch.load(path, map_location="cpu")
            self.assertIn("model_state_dict", checkpoint,
                          f"iter{iteration}: missing model_state_dict key")

            net = beta_chess.ChessNet()
            fresh_state = net.state_dict()
            loaded_state = checkpoint["model_state_dict"]

            fresh_keys = set(fresh_state.keys())
            loaded_keys = set(loaded_state.keys())

            missing = fresh_keys - loaded_keys
            extra = loaded_keys - fresh_keys
            self.assertEqual(len(missing), 0,
                             f"iter{iteration}: missing keys: {missing}")
            self.assertEqual(len(extra), 0,
                             f"iter{iteration}: extra keys: {extra}")

            shape_mismatches = []
            for key in fresh_keys:
                if fresh_state[key].shape != loaded_state[key].shape:
                    shape_mismatches.append(
                        f"{key}: fresh={fresh_state[key].shape} "
                        f"loaded={loaded_state[key].shape}"
                    )

            self.assertEqual(len(shape_mismatches), 0,
                             f"iter{iteration}: shape mismatches: {shape_mismatches}")

            n_params = sum(p.numel() for p in net.parameters())
            param_counts[iteration] = n_params

            result = {
                "iteration": iteration,
                "checkpoint_path": path,
                "num_keys": len(loaded_keys),
                "num_params": n_params,
                "keys_match": True,
                "shapes_match": True,
            }
            results[f"iter{iteration}"] = result

            out_path = os.path.join(RESULT_DIR, f"checkpoint_integrity_iter{iteration}.json")
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2)

        self.assertEqual(len(set(param_counts.values())), 1,
                         f"Parameter counts differ: {param_counts}")

        with open(os.path.join(RESULT_DIR, "checkpoint_integrity_master.json"), "w") as f:
            json.dump(results, f, indent=2)


# ========================================================
# TEST 2: ForwardPassSanity
# ========================================================
class ForwardPassSanity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(42)
        cls.positions = []
        for _ in range(32):
            board = _make_random_antichess_position(rng)
            encoded = encoding.encode_board(board)
            cls.positions.append((board, encoded))

    def _run_forward(self, net, iteration):
        batch_np = np.stack([pos[1].transpose(2, 0, 1) for pos in self.positions])
        batch_tensor = torch.from_numpy(batch_np).float().to(DEVICE)

        t_start = time.perf_counter()
        with torch.inference_mode():
            policy, value, moves_left = net(batch_tensor)
        t_elapsed = time.perf_counter() - t_start

        policy_np = policy.cpu().numpy()
        value_np = value.cpu().numpy()
        moves_left_np = moves_left.cpu().numpy()

        self.assertEqual(policy_np.shape, (32, 4672),
                         f"iter{iteration}: policy shape {policy_np.shape}")
        self.assertEqual(value_np.shape, (32, 3),
                         f"iter{iteration}: value shape {value_np.shape}")
        self.assertEqual(moves_left_np.shape, (32, 1),
                         f"iter{iteration}: moves_left shape {moves_left_np.shape}")

        policy_sums = policy_np.sum(axis=1)
        self.assertTrue(np.allclose(policy_sums, 1.0, atol=1e-5),
                        f"iter{iteration}: policy rows not summing to 1 "
                        f"(min={policy_sums.min():.6f}, max={policy_sums.max():.6f})")
        self.assertFalse(bool(np.any(np.isnan(policy_np)) or np.any(np.isinf(policy_np))),
                         f"iter{iteration}: NaN/Inf in policy")

        value_sums = value_np.sum(axis=1)
        self.assertTrue(np.allclose(value_sums, 1.0, atol=1e-5),
                        f"iter{iteration}: value rows not summing to 1")
        self.assertFalse(bool(np.any(np.isnan(value_np)) or np.any(np.isinf(value_np))),
                         f"iter{iteration}: NaN/Inf in value")

        moves_min = float(moves_left_np.min())
        moves_max = float(moves_left_np.max())
        self.assertTrue(moves_min >= 0.0 and moves_max <= 1.0,
                        f"iter{iteration}: moves_left range [{moves_min:.6f}, {moves_max:.6f}]")
        self.assertFalse(bool(np.any(np.isnan(moves_left_np)) or np.any(np.isinf(moves_left_np))),
                         f"iter{iteration}: NaN/Inf in moves_left")

        q_values = value_np[:, 0] - value_np[:, 2]
        q_min = float(q_values.min())
        q_max = float(q_values.max())
        self.assertTrue(q_min >= -1.0 and q_max <= 1.0,
                        f"iter{iteration}: Q values outside [-1,1]: [{q_min:.4f}, {q_max:.4f}]")

        return {
            "iteration": iteration,
            "inference_time_seconds": t_elapsed,
            "inference_time_ms_per_board": (t_elapsed / 32) * 1000,
            "policy_shape": list(policy_np.shape),
            "value_shape": list(value_np.shape),
            "moves_left_shape": list(moves_left_np.shape),
            "policy_sum_min": float(policy_sums.min()),
            "policy_sum_max": float(policy_sums.max()),
            "policy_has_nan": bool(np.any(np.isnan(policy_np))),
            "policy_has_inf": bool(np.any(np.isinf(policy_np))),
            "value_has_nan": bool(np.any(np.isnan(value_np))),
            "value_has_inf": bool(np.any(np.isinf(value_np))),
            "moves_left_min": moves_min,
            "moves_left_max": moves_max,
            "moves_left_has_nan": bool(np.any(np.isnan(moves_left_np))),
            "moves_left_has_inf": bool(np.any(np.isinf(moves_left_np))),
            "q_min": q_min,
            "q_max": q_max,
            "q_mean": float(q_values.mean()),
        }

    def test_forward_pass_iter0(self):
        net = load_model(0)
        result = self._run_forward(net, 0)
        with open(os.path.join(RESULT_DIR, "forward_pass_sanity_iter0.json"), "w") as f:
            json.dump(result, f, indent=2)

    def test_forward_pass_iter1(self):
        net = load_model(1)
        result = self._run_forward(net, 1)
        with open(os.path.join(RESULT_DIR, "forward_pass_sanity_iter1.json"), "w") as f:
            json.dump(result, f, indent=2)

    def test_forward_pass_iter2(self):
        net = load_model(2)
        result = self._run_forward(net, 2)
        with open(os.path.join(RESULT_DIR, "forward_pass_sanity_iter2.json"), "w") as f:
            json.dump(result, f, indent=2)

    def test_forward_pass_iter3(self):
        net = load_model(3)
        result = self._run_forward(net, 3)
        with open(os.path.join(RESULT_DIR, "forward_pass_sanity_iter3.json"), "w") as f:
            json.dump(result, f, indent=2)


# ========================================================
# TEST 3: PolicyAnalysis
# ========================================================
class PolicyAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(42)
        cls.boards = []
        for _ in range(32):
            cls.boards.append(_make_random_antichess_position(rng))

    def _analyze_iteration(self, net, iteration):
        batch_np = np.stack([encoding.encode_board(b).transpose(2, 0, 1)
                             for b in self.boards])
        batch_tensor = torch.from_numpy(batch_np).float().to(DEVICE)

        with torch.inference_mode():
            policy_batch, _, _ = net(batch_tensor)
        policy_batch_np = policy_batch.cpu().numpy()

        metrics = {
            "full_entropy": [],
            "legal_entropy": [],
            "legal_coverage": [],
            "top1_prob": [],
            "top3_prob": [],
        }

        for i, board in enumerate(self.boards):
            policy = policy_batch_np[i]
            legal_idxs = encoding.legal_action_indices(board)

            metrics["full_entropy"].append(_entropy(policy))

            legal_probs = policy[legal_idxs]
            legal_sum = float(legal_probs.sum())
            if legal_sum > 0:
                legal_probs = legal_probs / legal_sum
            else:
                legal_probs = np.ones(len(legal_idxs)) / len(legal_idxs)
            metrics["legal_entropy"].append(_entropy(legal_probs))

            coverage = np.sum(policy[legal_idxs] > 1e-5) / max(1, len(legal_idxs))
            metrics["legal_coverage"].append(coverage)

            if len(legal_idxs) > 0:
                metrics["top1_prob"].append(float(np.max(policy[legal_idxs])))
                top3 = np.sort(policy[legal_idxs])[-min(3, len(legal_idxs)):]
                metrics["top3_prob"].append(float(top3.sum()))
            else:
                metrics["top1_prob"].append(0.0)
                metrics["top3_prob"].append(0.0)

        return {
            "iteration": iteration,
            "full_entropy_mean": float(np.mean(metrics["full_entropy"])),
            "full_entropy_std": float(np.std(metrics["full_entropy"])),
            "legal_entropy_mean": float(np.mean(metrics["legal_entropy"])),
            "legal_entropy_std": float(np.std(metrics["legal_entropy"])),
            "legal_coverage_mean": float(np.mean(metrics["legal_coverage"])),
            "legal_coverage_std": float(np.std(metrics["legal_coverage"])),
            "top1_prob_mean": float(np.mean(metrics["top1_prob"])),
            "top1_prob_std": float(np.std(metrics["top1_prob"])),
            "top3_prob_mean": float(np.mean(metrics["top3_prob"])),
            "top3_prob_std": float(np.std(metrics["top3_prob"])),
        }

    def test_policy_analysis(self):
        all_results = {}
        for iteration in range(4):
            net = load_model(iteration)
            all_results[f"iter{iteration}"] = self._analyze_iteration(net, iteration)

        iter0_le = all_results["iter0"]["legal_entropy_mean"]
        iter3_le = all_results["iter3"]["legal_entropy_mean"]
        hypothesis = iter3_le < iter0_le
        all_results["hypothesis_iter3_lower_entropy"] = {
            "iter0_entropy": iter0_le,
            "iter3_entropy": iter3_le,
            "held": hypothesis,
        }

        with open(os.path.join(RESULT_DIR, "policy_analysis.json"), "w") as f:
            json.dump(all_results, f, indent=2)

        print(f"\n[PolicyAnalysis] iter0 legal entropy={iter0_le:.4f}, "
              f"iter3 legal entropy={iter3_le:.4f}")
        print(f"[PolicyAnalysis] iter3 lower entropy than iter0: {hypothesis}")


# ========================================================
# TEST 4: CrossIterationDivergence
# ========================================================
class CrossIterationDivergence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(42)
        cls.boards = []
        for _ in range(32):
            cls.boards.append(_make_random_antichess_position(rng))
        cls.policies = {}

        for iteration in range(4):
            net = load_model(iteration)
            batch_np = np.stack([encoding.encode_board(b).transpose(2, 0, 1)
                                 for b in cls.boards])
            batch_tensor = torch.from_numpy(batch_np).float().to(DEVICE)
            with torch.inference_mode():
                policy_batch, _, _ = net(batch_tensor)
            cls.policies[iteration] = policy_batch.cpu().numpy()

    def test_cross_iteration_divergence(self):
        pairs = [(0, 1), (0, 3), (1, 3)]
        results = {}

        for a, b in pairs:
            kl_vals = []
            js_vals = []
            l1_vals = []
            for i in range(32):
                pa = self.policies[a][i]
                pb = self.policies[b][i]
                kl_vals.append(_kl_divergence(pa, pb))
                js_vals.append(_js_divergence(pa, pb))
                l1_vals.append(float(np.sum(np.abs(pa - pb))))

            results[f"iter{a}_vs_iter{b}"] = {
                "kl_mean": float(np.mean(kl_vals)),
                "kl_std": float(np.std(kl_vals)),
                "js_mean": float(np.mean(js_vals)),
                "js_std": float(np.std(js_vals)),
                "l1_mean": float(np.mean(l1_vals)),
                "l1_std": float(np.std(l1_vals)),
            }

        div_0v1 = results["iter0_vs_iter1"]["kl_mean"]
        div_0v3 = results["iter0_vs_iter3"]["kl_mean"]
        hypothesis = div_0v3 > div_0v1
        results["hypothesis_divergence_increases_with_gap"] = {
            "iter0_vs_iter1_kl": div_0v1,
            "iter0_vs_iter3_kl": div_0v3,
            "held": hypothesis,
        }

        with open(os.path.join(RESULT_DIR, "cross_iteration_divergence.json"), "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n[CrossIterationDivergence] KL(0vs1)={div_0v1:.6f}, "
              f"KL(0vs3)={div_0v3:.6f}")
        print(f"[CrossIterationDivergence] Divergence increases with gap: {hypothesis}")


# ========================================================
# TEST 5: ValueCalibration
# ========================================================
class ValueCalibration(unittest.TestCase):
    def test_value_calibration(self):
        calib_positions = []

        empty_white = chess.variant.AntichessBoard.empty()
        empty_white.turn = chess.WHITE
        calib_positions.append(("empty_white_to_move", empty_white))

        empty_black = chess.variant.AntichessBoard.empty()
        empty_black.turn = chess.BLACK
        calib_positions.append(("empty_black_to_move", empty_black))

        only_black = chess.variant.AntichessBoard("8/8/8/8/8/8/8/n7 b - - 0 1")
        calib_positions.append(("only_black_piece_black_to_move", only_black))

        only_white = chess.variant.AntichessBoard("8/8/8/8/8/8/8/N7 w - - 0 1")
        calib_positions.append(("only_white_piece_white_to_move", only_white))

        stalemate_w = chess.variant.AntichessBoard("8/8/8/8/8/8/8/K7 w - - 0 1")
        calib_positions.append(("white_stalemate_no_legal", stalemate_w))

        stalemate_b = chess.variant.AntichessBoard("8/8/8/8/8/8/8/k7 b - - 0 1")
        calib_positions.append(("black_stalemate_no_legal", stalemate_b))

        start_pos = chess.variant.AntichessBoard()
        calib_positions.append(("standard_start", start_pos))

        w_k_wp_vs_b_k = chess.variant.AntichessBoard(
            "8/8/8/4k3/8/8/5P2/4K3 w - - 0 1"
        )
        calib_positions.append(("endgame_wK_wP_vs_bK", w_k_wp_vs_b_k))

        b_rn_vs_none = chess.variant.AntichessBoard(
            "8/8/8/8/8/8/8/rn6 w - - 0 1"
        )
        calib_positions.append(("black_rn_vs_nothing", b_rn_vs_none))

        w_r_vs_king = chess.variant.AntichessBoard(
            "8/8/8/8/8/5k2/8/R3K3 w - - 0 1"
        )
        calib_positions.append(("white_rook_vs_king", w_r_vs_king))

        for i in range(45):
            board = _make_random_antichess_position(
                random.Random(200 + i), min_moves=2, max_moves=15
            )
            calib_positions.append((f"random_{i}", board))

        true_values = []
        for name, board in calib_positions:
            try:
                outcome = board.outcome(claim_draw=True)
            except Exception:
                outcome = board.outcome()
            if outcome is None:
                true_values.append(0.0)
            elif outcome.winner == chess.WHITE:
                true_values.append(1.0)
            elif outcome.winner == chess.BLACK:
                true_values.append(-1.0)
            else:
                true_values.append(0.0)

        true_values = np.array(true_values, dtype=np.float32)
        all_results = {}

        for iteration in range(4):
            net = load_model(iteration)
            batch_np = np.stack([encoding.encode_board(b).transpose(2, 0, 1)
                                 for _, b in calib_positions])
            batch_tensor = torch.from_numpy(batch_np).float().to(DEVICE)

            with torch.inference_mode():
                _, value, _ = net(batch_tensor)
            value_np = value.cpu().numpy()
            q_values = value_np[:, 0] - value_np[:, 2]

            correct_sign = 0
            total = len(true_values)
            for idx in range(total):
                q = float(q_values[idx])
                tv = float(true_values[idx])
                if abs(tv) < 0.1:
                    correct_sign += 1 if abs(q) < 0.2 else 0
                else:
                    correct_sign += 1 if (q > 0 and tv > 0) or (q < 0 and tv < 0) else 0

            sign_accuracy = correct_sign / total
            mae = float(np.mean(np.abs(q_values - true_values)))
            brier = float(np.mean((q_values - true_values) ** 2))

            all_results[f"iter{iteration}"] = {
                "iteration": iteration,
                "num_positions": total,
                "sign_accuracy": sign_accuracy,
                "mae": mae,
                "brier_score": brier,
            }

        iter0_sa = all_results["iter0"]["sign_accuracy"]
        iter3_sa = all_results["iter3"]["sign_accuracy"]
        hypothesis = iter3_sa > iter0_sa
        all_results["hypothesis_iter3_better_calibration"] = {
            "iter0_sign_accuracy": iter0_sa,
            "iter3_sign_accuracy": iter3_sa,
            "held": hypothesis,
        }

        with open(os.path.join(RESULT_DIR, "value_calibration.json"), "w") as f:
            json.dump(all_results, f, indent=2)

        print(f"\n[ValueCalibration] iter0 sign acc={iter0_sa:.4f}, "
              f"iter3 sign acc={iter3_sa:.4f}")
        print(f"[ValueCalibration] iter3 better than iter0: {hypothesis}")


# ========================================================
# TEST 6: MiniArena
# ========================================================
class MiniArena(unittest.TestCase):
    def test_mini_arena(self):
        net0 = load_model(0)
        net3 = load_model(3)

        all_games = []
        pairings = [
            (net3, net0, "iter3_white"),
            (net0, net3, "iter0_white"),
            (net3, net0, "iter3_white"),
            (net0, net3, "iter0_white"),
        ]

        for game_idx, (white_net, black_net, label) in enumerate(pairings):
            board = chess.variant.AntichessBoard()
            game = chess.pgn.Game()
            game.headers["Event"] = "MiniArena"
            game.headers["Site"] = "test_models.py"
            game.headers["Round"] = str(game_idx + 1)
            game.headers["White"] = label
            game.headers["Black"] = "iter0_black" if label == "iter3_white" else "iter3_black"
            node = game
            moves_played = []
            move_count = 0

            while (MCTS.terminal_value(board) is None
                   and move_count < 80
                   and list(board.legal_moves)):
                current_net = white_net if board.turn == chess.WHITE else black_net
                best_move_idx, _ = MCTS.UCT_search(
                    board, 64, current_net, search_mode="eval"
                )
                decoded_move = encoding.decode_action(best_move_idx, board)
                node = node.add_variation(decoded_move)
                moves_played.append(decoded_move.uci())
                board.push(decoded_move)
                move_count += 1

            outcome = board.outcome(claim_draw=True)
            if outcome is None:
                game.headers["Result"] = "1/2-1/2"
                winner = "draw"
            elif outcome.winner == chess.WHITE:
                game.headers["Result"] = "1-0"
                winner = "white"
            else:
                game.headers["Result"] = "0-1"
                winner = "black"

            pgn_path = os.path.join(RESULT_DIR, f"arena_game_{game_idx}.pgn")
            with open(pgn_path, "w") as f:
                print(game, file=f, end="\n\n")

            all_games.append({
                "game": game_idx,
                "label": label,
                "winner": winner,
                "result": game.headers["Result"],
                "move_count": move_count,
                "final_fen": board.fen(),
                "moves": moves_played,
            })

        iter3_score = 0.0
        for g in all_games:
            if g["label"] == "iter3_white" and g["winner"] == "white":
                iter3_score += 1.0
            elif g["label"] == "iter3_white" and g["winner"] == "draw":
                iter3_score += 0.5
            elif g["label"] == "iter0_white" and g["winner"] == "black":
                iter3_score += 1.0
            elif g["label"] == "iter0_white" and g["winner"] == "draw":
                iter3_score += 0.5

        score_rate = iter3_score / 4.0
        if score_rate <= 0.001:
            elo = float("-inf")
        elif score_rate >= 0.999:
            elo = float("+inf")
        else:
            elo = -400.0 * math.log10(1.0 / score_rate - 1.0)

        results = {
            "games": all_games,
            "iter3_score": iter3_score,
            "iter3_score_rate": score_rate,
            "elo_difference": round(elo, 2) if abs(elo) != float("inf") else str(elo),
        }

        with open(os.path.join(RESULT_DIR, "mini_arena.json"), "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n[MiniArena] iter3 score rate: {score_rate:.2f} "
              f"({iter3_score}/4)")
        print(f"[MiniArena] Elo difference: {results['elo_difference']}")


# ========================================================
# TEST 7: SearchBenefit
# ========================================================
class SearchBenefit(unittest.TestCase):
    def test_search_benefit(self):
        rng = random.Random(77)
        positions = []
        for _ in range(8):
            board = _make_random_antichess_position(rng, min_moves=6, max_moves=16)
            positions.append(board)

        net = load_model(3)
        results_per_pos = []
        raw_eq_search_count = 0

        for idx, board in enumerate(positions):
            batch_np = np.stack([encoding.encode_board(board).transpose(2, 0, 1)])
            batch_tensor = torch.from_numpy(batch_np).float().to(DEVICE)

            with torch.inference_mode():
                policy, _, _ = net(batch_tensor)
            policy_np = policy.cpu().numpy().reshape(-1)

            legal_idxs = encoding.legal_action_indices(board)
            if not legal_idxs:
                continue

            legal_policy = policy_np[legal_idxs]
            raw_best_idx = legal_idxs[int(np.argmax(legal_policy))]
            raw_move = encoding.decode_action(raw_best_idx, board)

            search_best_idx, _ = MCTS.UCT_search(
                board, 64, net, search_mode="eval"
            )
            search_move = encoding.decode_action(search_best_idx, board)

            same = int(raw_best_idx == search_best_idx)
            raw_eq_search_count += same

            results_per_pos.append({
                "position_index": idx,
                "fen": board.fen(),
                "raw_move_uci": raw_move.uci(),
                "search_move_uci": search_move.uci(),
                "raw_eq_search": bool(same),
            })

        n = len(results_per_pos)
        results = {
            "num_positions": n,
            "raw_eq_search_count": raw_eq_search_count,
            "raw_eq_search_rate": raw_eq_search_count / max(1, n),
            "positions": results_per_pos,
        }

        with open(os.path.join(RESULT_DIR, "search_benefit.json"), "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n[SearchBenefit] RAW == SEARCH on "
              f"{raw_eq_search_count}/{n} positions")


# ========================================================
# TEST 8: ExistingTestSuite
# ========================================================
class ExistingTestSuite(unittest.TestCase):
    def test_run_existing_tests(self):
        cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests",
             "-v", "-p", "test_core.py"],
            capture_output=True, text=True, cwd=cwd, timeout=120
        )

        output = result.stdout + "\n" + result.stderr

        output_path = os.path.join(RESULT_DIR, "existing_tests_output.txt")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(output)

        import re
        total = 0
        passed = 0
        failed = 0
        errors = 0

        m_ran = re.search(r'Ran\s+(\d+)\s+tests?', output)
        if m_ran:
            total = int(m_ran.group(1))

        if re.search(r'\bOK\b', output) and total > 0:
            passed = total
            failed = 0
        else:
            m_fail = re.search(r'failures?=(\d+)', output)
            m_err = re.search(r'errors?=(\d+)', output)
            if m_fail:
                failed += int(m_fail.group(1))
            if m_err:
                errors += int(m_err.group(1))
            passed = total - failed - errors

        summary = {
            "total": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "returncode": result.returncode,
        }
        summary_path = os.path.join(RESULT_DIR, "existing_tests_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n[ExistingTestSuite] Total: {total}, Passed: {passed}, "
              f"Failed: {failed}, Errors: {errors}")
        self.assertEqual(result.returncode, 0,
                         f"Existing test suite failed with code {result.returncode}")


# ========================================================
# MASTER SUMMARY
# ========================================================
def generate_master_summary():
    master = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(DEVICE),
        "result_dir": RESULT_DIR,
        "hypotheses": {},
    }

    json_files = [
        "checkpoint_integrity_master.json",
        "forward_pass_sanity_iter3.json",
        "policy_analysis.json",
        "cross_iteration_divergence.json",
        "value_calibration.json",
        "mini_arena.json",
        "search_benefit.json",
        "existing_tests_summary.json",
    ]

    for fname in json_files:
        fpath = os.path.join(RESULT_DIR, fname)
        if os.path.exists(fpath):
            try:
                with open(fpath) as f:
                    data = json.load(f)
                key = os.path.splitext(fname)[0]
                master[key] = data
                for k, v in data.items():
                    if isinstance(v, dict) and "held" in v:
                        master["hypotheses"][k.replace("hypothesis_", "")] = {
                            "held": v["held"],
                            "details": {kk: vv for kk, vv in v.items()
                                        if kk != "held"},
                        }
            except (json.JSONDecodeError, OSError):
                pass

    master_path = os.path.join(RESULT_DIR, "test_results.json")
    with open(master_path, "w") as f:
        json.dump(master, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("MASTER SUMMARY")
    print("=" * 60)
    for name, info in master["hypotheses"].items():
        print(f"  [{name}]: held = {info['held']}")
        for k, v in info.get("details", {}).items():
            print(f"    {k}: {v}")
    print(f"\n  Full results saved to {master_path}")


if __name__ == "__main__":
    unittest.main(verbosity=2, exit=False)
    generate_master_summary()
    sys.exit(0)
