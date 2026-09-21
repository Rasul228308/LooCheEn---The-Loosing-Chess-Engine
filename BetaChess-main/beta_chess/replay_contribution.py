"""Behavior-neutral realized-minibatch provenance recorder (default off).

Records what actually reached the optimizer, rather than what was merely
eligible: per-source / per-origin-iteration / per-age-bucket draw counts, a
per-row reuse histogram, dedup collision summary, and detached per-example loss
attribution. It never touches RNG, ordering, tensors fed to the model, the loss
used for backprop, or any replay-selection decision.

Enabled only via ``diagnostics.replay_contribution_enabled``. When disabled the
trainer does not instantiate this module's hot-path objects at all.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

import beta_chess.origin_provenance as origin

SCHEMA_VERSION = "replay_contribution_v1"

# Required identity/metadata present in EVERY emitted record and summary.
REQUIRED_META_KEYS = (
    "schema_version",
    "experiment_id",
    "run_id",
    "arm_id",
    "arm_role",
    "arm_root",
    "physical_output_root",
    "iteration",
    "code_revision",
    "resolved_settings_hash",
    "replay_overlay_hash",
    "checkpoint_input_hash",
    "checkpoint_output_hash",
)

# age bucket codes match origin.AGE_BUCKETS order
_AGE_CODE = {name: i for i, name in enumerate(origin.AGE_BUCKETS)}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ContributionRecorder:
    """Accumulates realized draw + reuse + detached loss attribution."""

    def __init__(self, output_dir: str, metadata: dict, n_rows: int):
        self.output_dir = output_dir
        self.metadata = dict(metadata)
        # Identity stamped into EVERY record: never rely on the directory path
        # alone for arm attribution.
        self.base = {"schema_version": SCHEMA_VERSION}
        for k in REQUIRED_META_KEYS:
            if k != "schema_version":
                self.base[k] = self.metadata.get(k)
        self.n_rows = int(n_rows)
        self.current_iteration = int(metadata.get("iteration", -1))
        self.row_hist = np.zeros(self.n_rows, dtype=np.int64)
        self.by_source = defaultdict(int)
        self.by_origin_iteration = defaultdict(int)
        self.by_age_bucket = defaultdict(int)
        self.total_draws = 0
        self.batches = 0
        self._loss_sum = defaultdict(lambda: defaultdict(float))
        self._loss_count = defaultdict(int)

    def set_current_iteration(self, iteration: int) -> None:
        self.current_iteration = int(iteration)
        self.base["iteration"] = int(iteration)

    # --- draw provenance -------------------------------------------------
    def record_batch(self, indices: np.ndarray, source_codes, origin_kind, origin_iteration) -> None:
        if len(indices) == 0:
            return
        self.batches += 1
        self.total_draws += int(len(indices))
        np.add.at(self.row_hist, indices, 1)
        src = np.asarray(source_codes)[indices]
        codes, counts = np.unique(src, return_counts=True)
        for c, n in zip(codes.tolist(), counts.tolist(), strict=True):
            self.by_source[int(c)] += int(n)

        if origin_kind is None or origin_iteration is None:
            ok = np.full(len(indices), origin.ORIGIN_UNKNOWN_LEGACY, dtype=np.int8)
            oi = np.full(len(indices), origin.UNKNOWN_SENTINEL, dtype=np.int32)
        else:
            ok = np.asarray(origin_kind)[indices]
            oi = np.asarray(origin_iteration)[indices]
        for it, n in zip(*_counts(oi), strict=False):
            self.by_origin_iteration[int(it)] += int(n)
        for bucket_code, n in zip(*_counts(_age_bucket_codes(ok, oi, self.current_iteration)), strict=False):
            self.by_age_bucket[int(bucket_code)] += int(n)

    # --- loss attribution (detached numpy vectors, aligned with the batch) ---
    def record_loss(self, source_codes, origin_kind, origin_iteration, components: dict) -> None:
        """components: name -> flat numpy float64 vector aligned with the batch."""
        n = None
        for vec in components.values():
            n = len(vec)
            break
        if n is None or n == 0:
            return
        src = np.asarray(source_codes)
        if origin_kind is None or origin_iteration is None:
            ok = np.full(n, origin.ORIGIN_UNKNOWN_LEGACY, dtype=np.int8)
            oi = np.full(n, origin.UNKNOWN_SENTINEL, dtype=np.int32)
        else:
            ok = np.asarray(origin_kind)
            oi = np.asarray(origin_iteration)
        src = src[:n]
        ok = ok[:n]
        oi = oi[:n]
        groups = _group_keys(src, ok, oi, self.current_iteration)
        for key in np.unique(groups):
            mask = groups == key
            cnt = int(mask.sum())
            self._loss_count[str(key)] += cnt
            for name, vec in components.items():
                v = np.asarray(vec, dtype=np.float64)[:n]
                self._loss_sum[str(key)][name] += float(v[mask].sum())

    # --- outputs ---------------------------------------------------------
    def _reuse_summary(self) -> dict:
        drawn = self.row_hist[self.row_hist > 0]
        eligible = self.n_rows
        unique = int(drawn.size)
        if unique == 0:
            return {"total_draw_events": self.total_draws, "unique_row_ids_drawn": 0}
        order = np.sort(drawn)[::-1]
        total = int(order.sum())

        def top_frac(frac):
            k = max(1, int(round(frac * unique)))
            return round(float(order[:k].sum()) / max(1, total), 6)

        return {
            "total_draw_events": int(self.total_draws),
            "unique_row_ids_drawn": unique,
            "eligible_rows": eligible,
            "zero_draw_eligible_rows": int(eligible - unique),
            "fraction_of_eligible_rows_drawn": round(unique / max(1, eligible), 6),
            "mean_draws_per_drawn_row": round(float(drawn.mean()), 4),
            "median_draws": float(np.median(drawn)),
            "p90_draws": float(np.percentile(drawn, 90)),
            "p95_draws": float(np.percentile(drawn, 95)),
            "p99_draws": float(np.percentile(drawn, 99)),
            "max_draws": int(drawn.max()),
            "top_1pct_event_fraction": top_frac(0.01),
            "top_5pct_event_fraction": top_frac(0.05),
            "top_10pct_event_fraction": top_frac(0.10),
            "row_identity": "iteration_local_dataset_index",
            "histogram_exactness": "exact",
        }

    def snapshot(self) -> dict:
        return {
            **self.base,
            "generated_utc": _now(),
            "metadata": self.metadata,
            "total_draws": int(self.total_draws),
            "batches": int(self.batches),
            "draw_by_source": {str(k): v for k, v in sorted(self.by_source.items())},
            "draw_by_origin_iteration": {str(k): v for k, v in sorted(self.by_origin_iteration.items())},
            "draw_by_age_bucket": {
                origin.AGE_BUCKETS[k]: v for k, v in sorted(self.by_age_bucket.items())
            },
            "row_reuse": self._reuse_summary(),
            "dedup": origin.dedup_stats(),
        }

    def write(self) -> dict:
        os.makedirs(self.output_dir, exist_ok=True)
        snap = self.snapshot()

        def stamp(**extra):
            return {**self.base, **extra}

        _write_json_atomic(
            os.path.join(self.output_dir, "replay_contribution_schema.json"),
            stamp(fields={
                "origin_kind": "int8 SELFPLAY/EXTERNAL/BOOK/SOLVED/UNKNOWN_LEGACY",
                "origin_iteration": "int32 self-play generation iteration or sentinel",
                "replay_age": "derived at consumption: current_iteration - origin_iteration (self-play only)",
                "provenance_resolution": "int8 dedup survivor rule outcome",
                "row_identity": "iteration-local dataset index (not a cross-iteration id)",
            }),
        )
        _write_json_atomic(
            os.path.join(self.output_dir, "replay_contribution_availability.json"),
            stamp(
                realized_draw_by_source="EXACT",
                realized_draw_by_origin_iteration="EXACT" if self.by_origin_iteration else "UNAVAILABLE",
                row_reuse="EXACT (iteration-local)",
                loss_by_source="EXACT" if self._loss_sum else "UNAVAILABLE",
                loss_by_replay_age="EXACT" if self._loss_sum else "UNAVAILABLE",
                eligible_pool_distribution="PARTIAL (loader pool provenance, not realized)",
                sampler_id=self.metadata.get("sampler_id"),
            ),
        )
        with open(os.path.join(self.output_dir, "draw_contribution_by_source.jsonl"), "w", encoding="utf-8") as f:
            for code, rows in sorted(self.by_source.items()):
                rec = stamp(source_code=code, rows_drawn=rows, availability="EXACT")
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        with open(os.path.join(self.output_dir, "draw_contribution_by_generation.jsonl"), "w", encoding="utf-8") as f:
            for it, rows in sorted(self.by_origin_iteration.items()):
                rec = stamp(origin_iteration=it, rows_drawn=rows, availability="EXACT")
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        with open(os.path.join(self.output_dir, "draw_contribution_by_age_bucket.jsonl"), "w", encoding="utf-8") as f:
            for code, rows in sorted(self.by_age_bucket.items()):
                f.write(json.dumps(stamp(
                    age_bucket=origin.AGE_BUCKETS[code], rows_drawn=rows,
                    fraction_of_iteration_examples=round(rows / max(1, self.total_draws), 6),
                    availability="EXACT",
                ), sort_keys=True) + "\n")
        with open(os.path.join(self.output_dir, "row_reuse_summary.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps(stamp(**snap["row_reuse"]), sort_keys=True) + "\n")
        with open(os.path.join(self.output_dir, "loss_attribution_by_source.jsonl"), "w", encoding="utf-8") as f:
            for key, sums in self._loss_sum.items():
                f.write(json.dumps(stamp(
                    group="source", key=key, count=self._loss_count.get(key, 0),
                    sum=sums, availability="EXACT",
                ), sort_keys=True) + "\n")
        with open(os.path.join(self.output_dir, "loss_attribution_by_replay_age.jsonl"), "w", encoding="utf-8") as f:
            for key, sums in self._loss_sum.items():
                f.write(json.dumps(stamp(
                    group="source+age", key=key, count=self._loss_count.get(key, 0),
                    sum=sums, availability="EXACT",
                ), sort_keys=True) + "\n")
        _write_json_atomic(os.path.join(self.output_dir, "provenance_collision_summary.json"),
                           stamp(**origin.dedup_stats()))
        # Immutable per-iteration summary (atomic; never overwrites another iteration).
        _write_json_atomic(os.path.join(self.output_dir, "summary.json"), snap)
        return snap


class RecordingBatchSampler:
    """Wrap a batch sampler; record the realized index batches then yield them.

    Counting happens in the main process (a batch_sampler is iterated there even
    when num_workers>0), so it is worker-safe and independent of prefetch order.
    It performs zero RNG calls and never reorders the emitted batches.
    """

    def __init__(self, inner, recorder: ContributionRecorder, dataset):
        self.inner = inner
        self.recorder = recorder
        self.dataset = dataset

    def __len__(self):
        return len(self.inner)

    def __iter__(self):
        source_codes = getattr(self.dataset, "source_codes", None)
        origin_kind = getattr(self.dataset, "origin_kind", None)
        origin_iteration = getattr(self.dataset, "origin_iteration", None)
        for batch in self.inner:
            idx = np.asarray(list(batch), dtype=np.int64)
            self.recorder.record_batch(idx, source_codes, origin_kind, origin_iteration)
            yield batch


def _counts(arr):
    arr = np.asarray(arr)
    if arr.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return np.unique(arr, return_counts=True)


def _age_bucket_codes(origin_kind, origin_iteration, current_iteration):
    ok = np.asarray(origin_kind)
    oi = np.asarray(origin_iteration)
    codes = np.empty(len(ok), dtype=np.int64)
    selfplay = ok == origin.ORIGIN_SELFPLAY
    external = ok == origin.ORIGIN_EXTERNAL
    valid_sp = selfplay & (oi >= 0)
    ages = np.where(valid_sp, current_iteration - oi, 0)
    codes[:] = _AGE_CODE["unknown"]
    codes[external] = _AGE_CODE["external"]
    codes[valid_sp & (ages <= 0)] = _AGE_CODE["newest"]
    codes[valid_sp & (ages == 1)] = _AGE_CODE["age_1"]
    codes[valid_sp & (ages == 2)] = _AGE_CODE["age_2"]
    codes[valid_sp & (ages == 3)] = _AGE_CODE["age_3"]
    codes[valid_sp & (ages >= 4)] = _AGE_CODE["age_4_plus"]
    return codes


def _group_keys(source_codes, origin_kind, origin_iteration, current_iteration):
    """String group key = '<source>/<age_bucket>' for loss attribution."""
    src = np.asarray(source_codes)
    age_codes = _age_bucket_codes(origin_kind, origin_iteration, current_iteration)
    out = []
    for s, a in zip(src.tolist(), age_codes.tolist(), strict=True):
        out.append(f"{int(s)}/{origin.AGE_BUCKETS[int(a)]}")
    return np.asarray(out)


def _write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)
