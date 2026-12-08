"""Columnar data-path tests (columnar end-to-end + sparse policy targets).

The columnar machinery (ColumnarData, _rows_from_npz_columnar,
rows_to_columnar, vectorized dedup / fraction limits / describe,
BoardData.from_columns) must be *drop-in equivalent* to the legacy per-row
path: identical tensors (verified via dense reconstruction of the sparse
policy triple), identical source counts, identical fraction-limit counts.
These tests pin that equivalence so the train path can swap representations
without changing training data.
"""

import os
import tempfile
import unittest

import numpy as np

import encoding
from beta_chess import _load_training_shard
from beta_chess.data_loader import (
    SOURCE_CODE_TO_LABEL,
    SOURCE_CODES,
    BoardData,
    SourceQuotaBatchSampler,
    _dense_reconstruct,
    _normalize_source,
    _rows_from_npz_columnar,
    apply_source_fraction_limits,
    apply_source_fraction_limits_columnar,
    collate_sparse_batch,
    dedup_columnar,
    dense_to_sparse,
    describe_columnar,
    describe_rows,
    policy_target_stats,
    rows_to_columnar,
)

N_FIELDS = 8  # [state, policy, value, q_value, pw, vw, source, moves_left]


def _make_rows(n, source="lichess", policy_mode="full"):
    """Build n rows with the standard 8-field contract.

    Each row gets a distinct state (first plane value = row index) so dedup
    tests can create controlled duplicates.

    policy_mode "full" -> (4672,) one-hot policies (self-play style),
    "move" -> scalar move indices (legacy dict-row style).
    """
    board = encoding.encode_board(encoding_placeholder_board())
    rows = []
    for i in range(n):
        state = board.copy()
        state[0, 0, 0] = float(i)  # distinct per row (synthetic test data)
        if policy_mode == "full":
            policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
            policy[i % encoding.MOVE_REPRESENTATION_SIZE] = 1.0
        else:
            policy = i % encoding.MOVE_REPRESENTATION_SIZE
        rows.append(
            [
                state,
                policy,
                float(i) / max(1, n),
                float(i) / max(1, n),
                1.0,
                0.5,
                source,
                float(i % 20) / 20.0,
            ]
        )
    return rows


def _encoding_placeholder():
    import chess
    import chess.variant

    return chess.variant.AntichessBoard()


encoding_placeholder_board = _encoding_placeholder


class DenseSparseTests(unittest.TestCase):
    def test_dense_to_sparse_roundtrip(self):
        # Soft visit-style distributions (a few nonzero entries per row).
        dense = np.zeros((6, encoding.MOVE_REPRESENTATION_SIZE), dtype=np.float32)
        for i in range(6):
            for j in range(1, 3 + i):
                dense[i, (i * 17 + j * 3) % encoding.MOVE_REPRESENTATION_SIZE] = 1.0 / (2 + i)
        indices, probs, row_ptr = dense_to_sparse(dense)
        self.assertEqual(len(indices), np.count_nonzero(dense))
        self.assertEqual(row_ptr[-1], len(indices))
        idx, pr, ptr = dense_to_sparse(dense)
        np.testing.assert_array_equal(_dense_reconstruct(idx, pr, ptr, len(dense)), dense)

    def test_dense_to_sparse_empty(self):
        indices, probs, row_ptr = dense_to_sparse(np.zeros((3, encoding.MOVE_REPRESENTATION_SIZE)))
        self.assertEqual(len(indices), 0)
        np.testing.assert_array_equal(row_ptr, [0, 0, 0, 0])

    def test_csr_permutation_preserves_rows(self):
        # _slice_columnar with an integer array must keep each row's segment
        # intact in the new order (dense reconstruction must equal the
        # permuted dense matrix).
        rows = _make_rows(10, source="selfplay")
        cd = rows_to_columnar(rows)
        perm = np.array([7, 2, 9, 0, 5, 8, 1, 4, 6, 3])
        from beta_chess import _slice_columnar

        sliced = _slice_columnar(cd, perm)
        dense = np.stack([r[1] for r in rows])
        np.testing.assert_array_equal(
            _dense_reconstruct(sliced.policy_indices, sliced.policy_probs, sliced.policy_row_ptr, len(sliced)),
            dense[perm],
        )
        # row_ptr invariant
        self.assertEqual(sliced.policy_row_ptr[-1], len(sliced.policy_indices))
        self.assertEqual(len(sliced.policy_row_ptr), len(sliced) + 1)


class ColumnarLoadTests(unittest.TestCase):
    def test_columnar_load_matches_sparse_selfplay_schema(self):
        # Self-play shards now carry the CSR sparse triple.
        rows = _make_rows(32, source="selfplay")
        dense = np.stack([r[1] for r in rows])
        indices, probs, row_ptr = dense_to_sparse(dense)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "shard.npz")
            np.savez_compressed(
                path,
                states=np.stack([r[0] for r in rows]),
                policy_indices=indices,
                policy_probs=probs,
                policy_row_ptr=row_ptr,
                values=np.array([r[2] for r in rows], dtype=np.float32),
                q_values=np.array([r[3] for r in rows], dtype=np.float32),
                moves_left=np.array([r[7] for r in rows], dtype=np.float32),
                sources=np.array([r[6] for r in rows], dtype=object),
                policy_weights=np.array([r[4] for r in rows], dtype=np.float32),
                value_weights=np.array([r[5] for r in rows], dtype=np.float32),
            )
            cd = _rows_from_npz_columnar(path, "selfplay")
            loaded = _load_training_shard(path, "selfplay")  # same columnar path

        self.assertIsNotNone(cd)
        self.assertEqual(len(cd), 32)
        # Identical arrays through both entry points; sparse -> dense back.
        np.testing.assert_array_equal(cd.states, loaded.states)
        np.testing.assert_array_equal(cd.policy_indices, loaded.policy_indices)
        np.testing.assert_array_equal(cd.policy_probs, loaded.policy_probs)
        np.testing.assert_array_equal(cd.policy_row_ptr, loaded.policy_row_ptr)
        np.testing.assert_array_equal(
            _dense_reconstruct(cd.policy_indices, cd.policy_probs, cd.policy_row_ptr, len(cd)), dense
        )
        # Source codes decode back to the file labels.
        self.assertEqual([SOURCE_CODE_TO_LABEL[int(c)] for c in cd.sources], ["selfplay"] * 32)

    def test_columnar_load_legacy_dense_policies(self):
        # Pre-sparse shards with the dense `policies` column must load the
        # same targets (sparse-ified at load).
        rows = _make_rows(16, source="selfplay")
        dense = np.stack([r[1] for r in rows])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legacy_dense.npz")
            np.savez_compressed(
                path,
                states=np.stack([r[0] for r in rows]),
                policies=dense,
                values=np.array([r[2] for r in rows], dtype=np.float32),
                sources=np.array([r[6] for r in rows], dtype=object),
            )
            cd = _load_training_shard(path, "selfplay")
        np.testing.assert_array_equal(
            _dense_reconstruct(cd.policy_indices, cd.policy_probs, cd.policy_row_ptr, len(cd)), dense
        )

    def test_columnar_load_human_schema_sparse_targets(self):
        # Importer/human shards: scalar `moves` (int) -> k=1 targets, not a
        # dense one-hot; no q_values/moves_left columns -> copies/NaN.
        rows = _make_rows(16, source="lichess", policy_mode="move")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "human_shard_000000.npz")
            np.savez(
                path,
                states=np.stack([r[0] for r in rows]),
                moves=np.array([r[1] for r in rows], dtype=np.int32),
                values=np.array([r[2] for r in rows], dtype=np.float32),
                sources=np.array([r[6] for r in rows], dtype=object),
                policy_weights=np.array([r[4] for r in rows], dtype=np.float32),
                value_weights=np.array([r[5] for r in rows], dtype=np.float32),
            )
            cd = _rows_from_npz_columnar(path, "lichess")

        self.assertIsNotNone(cd)
        # k=1 per row: indices == moves, probs == 1, row_ptr == arange(n+1).
        expected_idx = np.arange(16, dtype=np.int64) % encoding.MOVE_REPRESENTATION_SIZE
        np.testing.assert_array_equal(cd.policy_indices, expected_idx)
        np.testing.assert_array_equal(cd.policy_probs, np.ones(16, dtype=np.float32))
        np.testing.assert_array_equal(cd.policy_row_ptr, np.arange(17, dtype=np.int64))
        # Missing columns: q_values = values copy, moves_left = NaN.
        np.testing.assert_array_equal(cd.q_values, cd.values)
        self.assertTrue(np.isnan(cd.moves_left).all())
        self.assertEqual([SOURCE_CODE_TO_LABEL[int(c)] for c in cd.sources], ["lichess"] * 16)

    def test_columnar_load_rejects_rowskey_npz(self):
        rows = _make_rows(4, source="book")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legacy_rows.npz")
            np.savez(path, rows=np.array(rows, dtype=object))
            self.assertIsNone(_rows_from_npz_columnar(path, "book"))
            # Legacy loader still handles it (fallback path preserved).
            self.assertEqual(len(_load_training_shard(path, "book")), 4)


class RowsBridgeTests(unittest.TestCase):
    def test_rows_to_columnar_matches_object_path(self):
        rows = _make_rows(24, source="selfplay")
        cd = rows_to_columnar(rows)
        self.assertEqual(len(cd), 24)
        # Sources normalize through the code map.
        self.assertTrue((cd.sources == SOURCE_CODES["selfplay"]).all())
        np.testing.assert_array_equal(
            _dense_reconstruct(cd.policy_indices, cd.policy_probs, cd.policy_row_ptr, len(cd)),
            np.stack([np.asarray(r[1]) for r in rows]),
        )

        # BoardData equivalence: columnar vs object-array constructor (both
        # expose the same sparse triple + 10-tuple getitem contract).
        dataset = np.array(rows, dtype=object)
        legacy = BoardData(dataset)
        columnar = BoardData.from_columns(cd)
        for i in [0, 5, 23]:
            np.testing.assert_array_equal(legacy[i][0], columnar[i][0])
            np.testing.assert_array_equal(legacy[i][1], columnar[i][1])
            np.testing.assert_array_equal(legacy[i][2], columnar[i][2])
            np.testing.assert_array_equal(legacy[i][3], columnar[i][3])
            self.assertEqual(legacy[i][8], columnar[i][8])
        self.assertEqual(legacy.sources, columnar.sources)

    def test_rows_to_columnar_empty(self):
        self.assertIsNone(rows_to_columnar([]))


class VectorizedOpsTests(unittest.TestCase):
    def test_dedup_columnar_order_preserving(self):
        # Two identical states (row 5 == row 0) -> first occurrence wins.
        rows = _make_rows(8, source="lichess")
        rows[5][0] = rows[0][0].copy()
        cd = rows_to_columnar(rows)
        deduped = dedup_columnar(cd)
        self.assertEqual(len(deduped), 7)
        np.testing.assert_array_equal(deduped.states[0], cd.states[0])
        # order-preserving: sequence of states equals the first occurrences
        kept = [i for i in range(8) if i != 5]
        for i, j in enumerate(kept):
            np.testing.assert_array_equal(deduped.states[i], cd.states[j])

    def test_dedup_columnar_matches_set_dedup(self):
        rows = _make_rows(40, source="lichess")
        for dup in (3, 17, 33):
            rows[dup][0] = rows[0][0].copy()
        cd = rows_to_columnar(rows)
        # Legacy set-based dedup (as train() did pre-columnar).
        seen = set()
        legacy = []
        for row in rows:
            key = np.asarray(row[0]).tobytes()
            if key not in seen:
                seen.add(key)
                legacy.append(row)
        deduped = dedup_columnar(cd)
        self.assertEqual(len(deduped), len(legacy))
        np.testing.assert_array_equal(deduped.states, np.stack([r[0] for r in legacy]))
        np.testing.assert_array_equal(
            _dense_reconstruct(deduped.policy_indices, deduped.policy_probs, deduped.policy_row_ptr, len(deduped)),
            np.stack([np.asarray(r[1]) for r in legacy]),
        )

    def test_fraction_limits_columnar_matches_legacy_counts(self):
        rows = _make_rows(60, source="lichess") + _make_rows(40, source="book")
        cd = rows_to_columnar(rows)
        limits = {"lichess": 0.5, "book": 0.2}
        legacy = apply_source_fraction_limits(list(rows), fraction_limits=limits)
        columnar = apply_source_fraction_limits_columnar(cd, fraction_limits=limits)

        def counts(rows_):
            from collections import Counter

            return Counter(str(r[6]) for r in rows_)

        def counts_cd(cd_):
            from collections import Counter

            return Counter(SOURCE_CODE_TO_LABEL[int(c)] for c in cd_.sources)

        # Same per-source caps and same total (RNG differs, sets may differ).
        self.assertEqual(counts(legacy), counts_cd(columnar))
        self.assertEqual(len(legacy), len(columnar))
        # Limits respected: lichess <= 0.5*100, book <= 0.2*100.
        self.assertLessEqual(counts_cd(columnar)["lichess"], 50)
        self.assertLessEqual(counts_cd(columnar)["book"], 20)

    def test_fraction_limits_columnar_zero_limit_drops_source(self):
        rows = _make_rows(10, source="book") + _make_rows(10, source="lichess")
        cd = rows_to_columnar(rows)
        columnar = apply_source_fraction_limits_columnar(cd, fraction_limits={"book": 0.0})
        self.assertNotIn("book", [SOURCE_CODE_TO_LABEL[int(c)] for c in columnar.sources])
        self.assertEqual(len(columnar), 10)

    def test_describe_columnar_matches_describe_rows(self):
        import contextlib
        import io

        rows = _make_rows(30, source="lichess") + _make_rows(10, source="book")
        cd = rows_to_columnar(rows)

        def capture(fn, *args):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fn(*args)
            return buf.getvalue()

        out_legacy = capture(describe_rows, rows, "t")
        out_columnar = capture(describe_columnar, cd, "t")
        self.assertIn("t: 40 compatible rows", out_columnar)
        self.assertIn("lichess: count=30", out_columnar)
        self.assertIn("book: count=10", out_columnar)
        # Same totals in both representations.
        for line in out_legacy.strip().splitlines()[1:]:
            self.assertIn(line.strip(), out_columnar)

    def test_policy_target_stats_uniform_entropy(self):
        # 3 rows x 2 actions each, uniform 0.5/0.5 -> entropy ln(2) per row.
        indices = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
        probs = np.full(6, 0.5, dtype=np.float32)
        row_ptr = np.array([0, 2, 4, 6], dtype=np.int64)
        cd = rows_to_columnar(_make_rows(1))
        cd.policy_indices = indices
        cd.policy_probs = probs
        cd.policy_row_ptr = row_ptr
        s = policy_target_stats(cd)
        self.assertAlmostEqual(s["entropy_mean"], float(np.log(2.0)), places=5)
        self.assertAlmostEqual(s["entropy_p10"], float(np.log(2.0)), places=5)
        self.assertAlmostEqual(s["entropy_p90"], float(np.log(2.0)), places=5)
        self.assertEqual(s["mean_support"], 2.0)

    def test_policy_target_stats_concentrated_lower_entropy(self):
        # One deterministic row (entropy 0) vs one uniform row -> mean = ln(2)/2.
        indices = np.array([0, 1, 2], dtype=np.int64)
        probs = np.array([1.0, 0.5, 0.5], dtype=np.float32)
        row_ptr = np.array([0, 1, 3], dtype=np.int64)
        cd = rows_to_columnar(_make_rows(1))
        cd.policy_indices = indices
        cd.policy_probs = probs
        cd.policy_row_ptr = row_ptr
        s = policy_target_stats(cd)
        self.assertAlmostEqual(s["entropy_mean"], float(np.log(2.0)) / 2.0, places=5)
        self.assertEqual(s["mean_support"], 1.5)

    def test_policy_target_stats_empty(self):
        self.assertIsNone(policy_target_stats(None)["entropy_mean"])
        self.assertIsNone(policy_target_stats(None)["mean_support"])


class FromColumnsTests(unittest.TestCase):
    def test_from_columns_tensor_contract(self):
        rows = _make_rows(64, source="selfplay")
        cd = rows_to_columnar(rows)
        ds = BoardData.from_columns(cd)
        sample = ds[0]
        # 15-tuple: X, indices, probs, local ptr, value, q, pw, vw, src, ml,
        # origin_kind, origin_iteration, legal_indices, legal_row_ptr, game_weights.
        self.assertEqual(len(sample), 15)
        self.assertEqual(sample[0].shape, (encoding.INPUT_CHANNELS, 8, 8))
        self.assertEqual(len(sample[1]), 1)  # one-hot rows -> k=1
        np.testing.assert_array_equal(sample[3], np.array([0, 1], dtype=np.int64))
        self.assertEqual(int(sample[8]), SOURCE_CODES["selfplay"])
        self.assertEqual(len(ds), 64)
        self.assertEqual(ds.source_counts()["selfplay"], 64)

    def test_from_columns_sampler_compatible(self):
        rows = _make_rows(70, source="selfplay") + _make_rows(30, source="lichess")
        cd = rows_to_columnar(rows)
        ds = BoardData.from_columns(cd)
        sampler = SourceQuotaBatchSampler(ds, batch_size=16, source_quotas={"selfplay": 0.7, "lichess": 0.3})
        first = next(iter(sampler))
        self.assertEqual(len(first), 16)
        sources = [ds.sources[i] for i in first]
        self.assertGreaterEqual(sources.count("selfplay"), 10)
        self.assertGreaterEqual(sources.count("lichess"), 3)

    def test_collate_sparse_batch(self):

        rows = _make_rows(10, source="selfplay")
        cd = rows_to_columnar(rows)
        ds = BoardData.from_columns(cd)
        batch = [ds[i] for i in range(10)]
        out = collate_sparse_batch(batch)
        (xs, indices, probs, row_ptr, y_v, y_q, pws, vws, sources, ml,
         origin_kind, origin_iteration, legal_indices, legal_row_ptr,
         game_weights) = out
        self.assertEqual(xs.shape, (10, encoding.INPUT_CHANNELS, 8, 8))
        # row_ptr invariant: [0, k1, k1+k2, ...] ending at len(indices).
        self.assertEqual(row_ptr[-1], len(indices))
        self.assertEqual(len(row_ptr), 11)
        np.testing.assert_array_equal(row_ptr, ds.policy_row_ptr)
        np.testing.assert_array_equal(indices, ds.policy_indices)
        self.assertEqual(len(sources), 10)
        self.assertEqual(len(origin_kind), 10)
        self.assertEqual(len(origin_iteration), 10)


class SourceCodeTests(unittest.TestCase):
    def test_normalize_source(self):
        self.assertEqual(_normalize_source("selfplay"), SOURCE_CODES["selfplay"])
        self.assertEqual(_normalize_source("self_play"), SOURCE_CODES["selfplay"])
        self.assertEqual(_normalize_source("self-play"), SOURCE_CODES["selfplay"])
        self.assertEqual(_normalize_source(b"Lichess"), SOURCE_CODES["lichess"])
        self.assertEqual(_normalize_source("SELFPLAY"), SOURCE_CODES["selfplay"])
        self.assertEqual(_normalize_source("weird_tag"), SOURCE_CODES["unknown"])
        self.assertEqual(_normalize_source(None), SOURCE_CODES["unknown"])

    def test_loader_contract_row_recoercion_is_lossless(self):
        # Regression guard: re-coercing an 8-field loader-contract row used to
        # silently reset source -> selfplay, q_value -> value and moves_left
        # -> NaN (the old short-row branch only read the source from 3/4).
        from beta_chess.data_loader import _coerce_dataset_rows

        rows = _make_rows(3, source="lichess")
        for i, r in enumerate(rows):
            r[3] = 0.7 + i * 0.1  # distinct q_value
            r[7] = 0.5 - i * 0.1  # distinct moves_left
        recoerced = _coerce_dataset_rows(rows)
        self.assertEqual(len(recoerced), 3)
        for orig, out in zip(rows, recoerced, strict=True):
            self.assertEqual(out[6], orig[6], "source must survive re-coercion")
            self.assertAlmostEqual(float(out[3]), float(orig[3]), "q_value must survive")
            self.assertAlmostEqual(float(out[7]), float(orig[7]), "moves_left must survive")
            self.assertAlmostEqual(float(out[4]), float(orig[4]), "policy weight must survive")
            self.assertAlmostEqual(float(out[5]), float(orig[5]), "value weight must survive")


class LossEquivalenceTests(unittest.TestCase):
    def _make_dense_and_sparse(self, n=4, k=12):
        """Realistic soft policy targets: k nonzero entries per row (MCTS
        visit distributions have ~20-50 support; fully-dense random targets
        would make the fp32 summation-order delta dominate the comparison)."""
        import torch

        torch.manual_seed(3)
        dense = torch.zeros(n, encoding.MOVE_REPRESENTATION_SIZE)
        for i in range(n):
            off = (i * 37) % encoding.MOVE_REPRESENTATION_SIZE
            vals = torch.rand(k) + 0.1
            dense[i, off : off + k] = vals / vals.sum()
        policy_pred = torch.rand(n, encoding.MOVE_REPRESENTATION_SIZE) + 1e-3
        policy_pred /= policy_pred.sum(1, keepdim=True)
        return dense, policy_pred

    def _sparse_of(self, dense):
        import torch

        indices, probs, row_ptr = dense_to_sparse(dense.numpy())
        return (
            torch.from_numpy(indices),
            torch.from_numpy(probs),
            torch.from_numpy(row_ptr),
        )

    def test_sparse_vs_dense_loss_equal(self):
        from beta_chess.loss import dense_policy_ce, sparse_policy_ce

        dense, policy_pred = self._make_dense_and_sparse()
        sparse = self._sparse_of(dense)
        dense_ce = dense_policy_ce(dense, policy_pred)
        sparse_ce = sparse_policy_ce(sparse, policy_pred)
        np.testing.assert_allclose(dense_ce.numpy(), sparse_ce.numpy(), atol=1e-6)

    def test_sparse_vs_dense_loss_equal_on_cuda(self):
        # index_add_ semantics can differ subtly from CPU paths; pin the
        # sparse-vs-dense parity on the training device too.
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        from beta_chess.loss import dense_policy_ce, sparse_policy_ce

        dense, policy_pred = self._make_dense_and_sparse()
        indices, probs, row_ptr = self._sparse_of(dense)
        d = torch.device("cuda")
        dense_ce = dense_policy_ce(dense.to(d), policy_pred.to(d))
        sparse_ce = sparse_policy_ce(
            (indices.to(d), probs.to(d), row_ptr.to(d)), policy_pred.to(d)
        )
        np.testing.assert_allclose(
            dense_ce.cpu().numpy(), sparse_ce.cpu().numpy(), atol=1e-6
        )

    def test_chess_loss_sparse_and_dense_paths(self):
        import torch

        from beta_chess.loss import ChessLoss

        torch.manual_seed(7)
        b = 4
        dense, policy_pred = self._make_dense_and_sparse(b)
        sparse = self._sparse_of(dense)
        value = torch.rand(b)
        value_pred = torch.rand(b, 3) + 1e-3
        value_pred /= value_pred.sum(1, keepdim=True)
        ml = torch.full((b,), float("nan"))
        ml_pred = torch.rand(b)
        crit = ChessLoss()
        args = {
            "target_value": value,
            "value_pred": value_pred,
            "policy_pred": policy_pred,
            "policy_weight": torch.ones(b),
            "value_weight": torch.ones(b),
            "target_moves_left": ml,
            "moves_left_pred": ml_pred,
            "return_parts": True,
        }
        total_d, _, _, _ = crit(target_policy=dense, **args)
        total_s, _, _, _ = crit(target_policy=sparse, **args)
        np.testing.assert_allclose(
            total_s.detach().numpy(), total_d.detach().numpy(), atol=1e-6
        )


class ToColumnarTests(unittest.TestCase):
    def _write_legacy_rows_npz(self, path, rows):
        np.savez(path, rows=np.array(rows, dtype=object))

    def test_converter_roundtrip_identical(self):
        from data_generation.to_columnar import _out_path_for, convert_dir

        rows = _make_rows(20, source="lichess")
        with tempfile.TemporaryDirectory() as tmp:
            legacy = os.path.join(tmp, "legacy_rows.npz")
            self._write_legacy_rows_npz(legacy, rows)
            # Source is rows-key -> converted to .columnar.npz, original kept.
            self.assertEqual(_out_path_for(legacy), os.path.join(tmp, "legacy_rows.columnar.npz"))
            convert_dir(tmp)
            converted = os.path.join(tmp, "legacy_rows.columnar.npz")
            self.assertTrue(os.path.exists(converted))
            self.assertTrue(os.path.exists(legacy), "originals kept without --delete-originals")

            # The converted shard loads columnar and is identical to the
            # legacy bridge over the same source (sparse triple included).
            cd = _load_training_shard(converted, "lichess")
            legacy_cd = _load_training_shard(legacy, "lichess")
            self.assertIsNotNone(cd)
            np.testing.assert_array_equal(cd.states, legacy_cd.states)
            np.testing.assert_array_equal(cd.policy_indices, legacy_cd.policy_indices)
            np.testing.assert_array_equal(cd.policy_probs, legacy_cd.policy_probs)
            np.testing.assert_array_equal(cd.policy_row_ptr, legacy_cd.policy_row_ptr)
            np.testing.assert_array_equal(cd.values, legacy_cd.values)
            self.assertEqual([SOURCE_CODE_TO_LABEL[int(c)] for c in cd.sources], ["lichess"] * 20)

    def test_converter_dry_run_writes_nothing(self):
        from data_generation.to_columnar import convert_dir

        rows = _make_rows(5, source="book")
        with tempfile.TemporaryDirectory() as tmp:
            legacy = os.path.join(tmp, "rows.pkl")
            with open(legacy, "wb") as f:
                import pickle

                pickle.dump(rows, f)
            planned = convert_dir(tmp, dry_run=True)
            self.assertEqual(len(planned), 1)
            self.assertFalse(os.path.exists(os.path.join(tmp, "rows.npz")))

    def test_converter_skips_columnar_shards(self):
        from data_generation.to_columnar import convert_dir

        rows = _make_rows(5, source="selfplay")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "already_columnar.npz")
            indices, probs, row_ptr = dense_to_sparse(np.stack([r[1] for r in rows]))
            np.savez_compressed(
                path,
                states=np.stack([r[0] for r in rows]),
                policy_indices=indices,
                policy_probs=probs,
                policy_row_ptr=row_ptr,
                values=np.array([r[2] for r in rows], dtype=np.float32),
                sources=np.array([r[6] for r in rows], dtype=object),
            )
            self.assertEqual(convert_dir(tmp), [])


if __name__ == "__main__":
    unittest.main()
