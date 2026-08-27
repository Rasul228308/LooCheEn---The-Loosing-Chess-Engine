"""Columnar data-path tests (Phase: columnar end-to-end).

The columnar machinery (ColumnarData, _rows_from_npz_columnar,
rows_to_columnar, vectorized dedup / fraction limits / describe,
BoardData.from_columns) must be *drop-in equivalent* to the legacy per-row
path: bit-identical tensors, identical source counts, identical fraction-
limit counts. These tests pin that equivalence so the train-path migration
(Phase 4) can swap representations without changing training data.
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
    _normalize_source,
    _one_hot_policies,
    _rows_from_npz_columnar,
    apply_source_fraction_limits,
    apply_source_fraction_limits_columnar,
    dedup_columnar,
    describe_columnar,
    describe_rows,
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


class ColumnarLoadTests(unittest.TestCase):
    def test_columnar_load_matches_legacy_selfplay_schema(self):
        # Self-play shards: states + full policies + values/q_values/moves_left.
        rows = _make_rows(32, source="selfplay")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "shard.npz")
            np.savez_compressed(
                path,
                states=np.stack([r[0] for r in rows]),
                policies=np.stack([r[1] for r in rows]),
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
        # Bit-identical arrays through both entry points.
        np.testing.assert_array_equal(cd.states, loaded.states)
        np.testing.assert_array_equal(cd.policies, loaded.policies)
        np.testing.assert_array_equal(cd.values, loaded.values)
        np.testing.assert_array_equal(cd.q_values, loaded.q_values)
        np.testing.assert_array_equal(cd.moves_left, loaded.moves_left)
        # Source codes decode back to the file labels.
        self.assertEqual([SOURCE_CODE_TO_LABEL[int(c)] for c in cd.sources], ["selfplay"] * 32)

    def test_columnar_load_human_schema_onehots_moves(self):
        # Importer/human shards: scalar `moves` (int) instead of full policies,
        # no q_values/moves_left columns -> filled with copies/NaN.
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
        self.assertEqual(cd.policies.shape, (16, encoding.MOVE_REPRESENTATION_SIZE))
        # One-hot matches the legacy per-row _coerce_policy conversion.
        for i, row in enumerate(rows):
            expected = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
            expected[int(row[1])] = 1.0
            np.testing.assert_array_equal(cd.policies[i], expected)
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

        # BoardData equivalence: columnar vs object-array constructor.
        import numpy as _np

        dataset = _np.array(rows, dtype=object)
        legacy = BoardData(dataset)
        columnar = BoardData.from_columns(cd)
        for i in [0, 5, 23]:
            for a, b in zip(legacy[i], columnar[i], strict=True):
                np.testing.assert_array_equal(a, b)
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
        np.testing.assert_array_equal(deduped.policies, np.stack([r[1] for r in legacy]))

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


class FromColumnsTests(unittest.TestCase):
    def test_from_columns_tensor_contract(self):
        rows = _make_rows(64, source="selfplay")
        cd = rows_to_columnar(rows)
        ds = BoardData.from_columns(cd)
        sample = ds[0]
        self.assertEqual(len(sample), 8)
        self.assertEqual(sample[0].shape, (encoding.INPUT_CHANNELS, 8, 8))
        self.assertEqual(sample[1].shape, (encoding.MOVE_REPRESENTATION_SIZE,))
        self.assertEqual(sample[6], "selfplay")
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


class SourceCodeTests(unittest.TestCase):
    def test_normalize_source(self):
        self.assertEqual(_normalize_source("selfplay"), SOURCE_CODES["selfplay"])
        self.assertEqual(_normalize_source("self_play"), SOURCE_CODES["selfplay"])
        self.assertEqual(_normalize_source("self-play"), SOURCE_CODES["selfplay"])
        self.assertEqual(_normalize_source(b"Lichess"), SOURCE_CODES["lichess"])
        self.assertEqual(_normalize_source("SELFPLAY"), SOURCE_CODES["selfplay"])
        self.assertEqual(_normalize_source("weird_tag"), SOURCE_CODES["unknown"])
        self.assertEqual(_normalize_source(None), SOURCE_CODES["unknown"])

    def test_one_hot_policies(self):
        p = _one_hot_policies(np.array([0, 7, encoding.MOVE_REPRESENTATION_SIZE - 1]))
        self.assertEqual(p.shape, (3, encoding.MOVE_REPRESENTATION_SIZE))
        self.assertEqual(p.sum(), 3.0)
        self.assertEqual(int(p[1].argmax()), 7)
        with self.assertRaises(ValueError):
            _one_hot_policies(np.array([encoding.MOVE_REPRESENTATION_SIZE]))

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


class ToColumnarTests(unittest.TestCase):
    def _write_legacy_rows_npz(self, path, rows):
        np.savez(path, rows=np.array(rows, dtype=object))

    def test_converter_roundtrip_bit_identical(self):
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

            # The converted shard loads columnar and is bit-identical to the
            # legacy bridge over the same source.
            cd = _load_training_shard(converted, "lichess")
            legacy_cd = _load_training_shard(legacy, "lichess")
            self.assertIsNotNone(cd)
            np.testing.assert_array_equal(cd.states, legacy_cd.states)
            np.testing.assert_array_equal(cd.policies, legacy_cd.policies)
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
            np.savez_compressed(
                path,
                states=np.stack([r[0] for r in rows]),
                policies=np.stack([r[1] for r in rows]),
                values=np.array([r[2] for r in rows], dtype=np.float32),
                sources=np.array([r[6] for r in rows], dtype=object),
            )
            self.assertEqual(convert_dir(tmp), [])


if __name__ == "__main__":
    unittest.main()
