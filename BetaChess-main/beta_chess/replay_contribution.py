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

import contextlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import torch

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
        # Device-side loss accumulators (populated lazily; ONE D2H at finalize).
        self._device = None
        self._num_groups = 0
        self._group_codebook = {}
        self._count_t = None
        self._sum_t = {}
        self._perf = {
            "diagnostic_sync_count": 0,
            "diagnostic_d2h_transfers": 0,
            "diagnostic_d2h_bytes": 0,
            "loss_batches": 0,
        }

    def init_loss_accumulators(self, device, num_sources, component_names) -> None:
        n_age = len(origin.AGE_BUCKETS)
        self._device = device
        self._num_groups = int(num_sources) * n_age
        self._group_codebook = {
            sid * n_age + a: (sid, origin.AGE_BUCKETS[a])
            for sid in range(int(num_sources))
            for a in range(n_age)
        }
        self._count_t = torch.zeros(self._num_groups, dtype=torch.float64, device=device)
        self._sum_t = {
            name: torch.zeros(self._num_groups, dtype=torch.float64, device=device)
            for name in component_names
        }

    def accumulate_loss_device(self, group_ids, components: dict) -> None:
        """Device-side grouped accumulation; no host transfer in the hot path."""
        ones = torch.ones_like(group_ids, dtype=torch.float64)
        self._count_t.index_add_(0, group_ids, ones)
        for name, vec in components.items():
            if name not in self._sum_t:
                self._sum_t[name] = torch.zeros(self._num_groups, dtype=torch.float64, device=group_ids.device)
            self._sum_t[name].index_add_(0, group_ids, vec.detach().to(torch.float64))
        self._perf["loss_batches"] += 1

    def finalize_loss_device(self) -> None:
        """Move compact aggregate vectors to CPU exactly once."""
        c = self._count_t.cpu()
        s = {k: v.cpu() for k, v in self._sum_t.items()}
        self._perf["diagnostic_d2h_transfers"] += 1
        self._perf["diagnostic_d2h_bytes"] += int(c.numel() * c.element_size()) + sum(
            int(v.numel() * v.element_size()) for v in s.values()
        )
        cn = c.numpy()
        sn = {k: v.numpy() for k, v in s.items()}
        for gid, cnt in enumerate(cn):
            if cnt <= 0:
                continue
            sid, bucket = self._group_codebook.get(int(gid), (None, "unknown"))
            key = f"{sid}/{bucket}"
            self._loss_count[key] += int(cnt)
            for name, arr in sn.items():
                self._loss_sum[key][name] += float(arr[gid])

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
        summary_path = os.path.join(self.output_dir, "summary.json")
        if os.path.exists(summary_path):
            # Fail closed: never silently overwrite/backfill an existing
            # iteration's telemetry (e.g. a prior validation run's records).
            raise FileExistsError(
                f"refusing to overwrite existing per-iteration summary: {summary_path}"
            )
        snap = self.snapshot()
        snap["diagnostic_perf"] = dict(self._perf)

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
        snap["artifact_bytes_before_summary"] = _dir_bytes(self.output_dir)
        _write_json_atomic(summary_path, snap)
        return snap

    def write_final_iteration_manifest(
        self,
        output_checkpoint_sha256: str | None,
    ) -> dict:
        """Write the immutable final_iteration_manifest.json linking telemetry to the output checkpoint.

        Called ONCE by the driver after the pipeline writes and hashes the output checkpoint.
        This is the authoritative binding between the per-iteration replay telemetry and the
        checkpoint it was produced alongside.

        When *output_checkpoint_sha256* is ``None``, the checkpoint either does not exist yet
        or its hash could not be computed — the manifest records that status rather than
        pretending a hash is known.
        """
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, "final_iteration_manifest.json")
        if os.path.exists(path):
            raise FileExistsError(
                f"refusing to overwrite existing final_iteration_manifest: {path}"
            )
        output_status = (
            "present"
            if output_checkpoint_sha256 is not None
            else "absent_or_unhashed"
        )
        manifest = {
            **self.base,
            "generated_utc": _now(),
            "schema_version": SCHEMA_VERSION,
            "output_checkpoint_path": self.metadata.get("output_checkpoint_path"),
            "output_checkpoint_sha256": output_checkpoint_sha256,
            "output_checkpoint_status": output_status,
            "input_checkpoint_sha256": self.metadata.get("checkpoint_input_hash"),
            "resolved_settings_hash": self.metadata.get("resolved_settings_hash"),
            "replay_overlay_hash": self.metadata.get("replay_overlay_hash"),
            "source_input_manifest_hash": self.metadata.get("source_input_manifest_hash"),
            "source_input_manifest_present": bool(self.metadata.get("source_input_manifest_hash")),
            "code_revision": self.metadata.get("code_revision"),
            "iteration": self.metadata.get("iteration"),
            "telemetry_summary_path": os.path.join(
                self.output_dir, "summary.json"
            ).replace("\\", "/"),
            "write_status": "complete",
        }
        _write_json_atomic(path, manifest)
        return manifest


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


def age_bucket_codes_tensor(origin_kind_t, origin_iteration_t, current_iteration):
    """Device-side integer age-bucket codes; mirrors ``_age_bucket_codes`` exactly.

    No host transfer: all comparisons/selects stay on the input device.
    """
    ok = origin_kind_t
    oi = origin_iteration_t
    out = torch.full_like(ok, _AGE_CODE["unknown"], dtype=torch.long)
    selfplay = ok == origin.ORIGIN_SELFPLAY
    external = ok == origin.ORIGIN_EXTERNAL
    valid_sp = selfplay & (oi >= 0)
    ages = torch.where(valid_sp, current_iteration - oi, torch.zeros_like(oi))
    ext = torch.full_like(out, _AGE_CODE["external"])
    out = torch.where(external, ext, out)
    out = torch.where(valid_sp & (ages <= 0), torch.full_like(out, _AGE_CODE["newest"]), out)
    out = torch.where(valid_sp & (ages == 1), torch.full_like(out, _AGE_CODE["age_1"]), out)
    out = torch.where(valid_sp & (ages == 2), torch.full_like(out, _AGE_CODE["age_2"]), out)
    out = torch.where(valid_sp & (ages == 3), torch.full_like(out, _AGE_CODE["age_3"]), out)
    out = torch.where(valid_sp & (ages >= 4), torch.full_like(out, _AGE_CODE["age_4_plus"]), out)
    return out


def group_ids_tensor(source_codes_t, age_codes_t, n_age):
    """Flat integer group id = source_code * n_age + age_bucket_code."""
    return source_codes_t.to(torch.long) * int(n_age) + age_codes_t.to(torch.long)


def diagnostics_active(recorder, per_example) -> bool:
    """The sole gate for per-batch diagnostic work.

    When disabled the trainer must do nothing beyond this branch check: no
    tensor construction, no device transfer, no codebook lookup.
    """
    return recorder is not None and per_example is not None



def _dir_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, name))
    return int(total)


def _write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)
