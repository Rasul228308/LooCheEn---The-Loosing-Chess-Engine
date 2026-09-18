"""Observed replay-provenance / replay-age instrumentation (P4 extension).

ADDITIVE OBSERVABILITY ONLY. This module never changes row selection, shard
sampling, the replay cap, source weights, curriculum limits, or ordering. It
records the counts that the loader/trainer already compute so that replay AGE
becomes OBSERVED instead of guessed.

Why it exists
-------------
P5 replay reporting could only state "per-row replay age: UNAVAILABLE" because
the loader returned aggregate row counts. The replay window is built by walking
back through ``datasets/iter<N>`` directories with a per-step retention ratio
``keep_ratio = 1 - (selection - insertion) * 0.25``, so each *shard group*
already carries a well-defined insertion iteration. Recording that per group
yields real per-age exposure for newly generated data.

Availability contract (never estimated, never inferred)
-------------------------------------------------------
``OBSERVED``
    The insertion iteration is corroborated by this run's own
    ``training_lifecycle.jsonl`` (the arm generated that directory), so the age
    is a recorded fact.
``LEGACY_AGE_UNAVAILABLE``
    The directory has no corroborating lifecycle row (legacy/foreign shards).
    Age is reported as ``null`` and is deliberately NOT inferred from the
    directory name or from file timestamps. Loaded/discarded counts are still
    reported because those are observed.
``NOT_APPLICABLE_EXTERNAL``
    External (human/opening-book) rows are not iteration-indexed by
    construction; they have no replay age.

Versioning
----------
``PROVENANCE_SCHEMA`` is the schema tag written into every record and into the
lifecycle row; ``PROVENANCE_VERSION`` is the algorithm version (bump when the
age/bucket semantics change).
"""

from __future__ import annotations

import json
import os

PROVENANCE_SCHEMA = "replay_provenance_v1"
PROVENANCE_VERSION = 1

# Exact age-bucket boundaries (iterations behind the current generation).
# ``None`` as an upper bound means "open ended".
AGE_BUCKETS = (
    (0, 0, "current"),
    (1, 2, "1-2"),
    (3, 5, "3-5"),
    (6, 10, "6-10"),
    (11, None, "11+"),
)
AGE_BUCKET_DEFINITION = "replay age = selection_iteration - insertion_iteration (iterations)"


def enabled() -> bool:
    """Default ON (like the P3C sampling ledger); opt out with ``=0``."""
    return os.environ.get("BETACHESS_REPLAY_PROVENANCE", "1") != "0"


def age_bucket(age) -> str | None:
    """Map an integer replay age to its bucket label (pure)."""
    if age is None:
        return None
    age = int(age)
    for lo, hi, label in AGE_BUCKETS:
        if age >= lo and (hi is None or age <= hi):
            return label
    return None


def classify_source(source_type: str) -> str:
    """Canonical current-generation / replay / external classification (pure)."""
    s = str(source_type or "").lower()
    if s in ("current_generation", "current", "current_generation_selfplay"):
        return "current_generation"
    if s in ("replay", "replay_selfplay"):
        return "replay"
    if s in ("external", "human", "book", "watkins", "lichess"):
        return "external"
    return "unknown"


def arm_iteration_provenance(cwd: str | None = None) -> dict:
    """Map iteration -> generator hash facts from this arm's lifecycle file.

    Read-only. Used to decide ``OBSERVED`` vs ``LEGACY_AGE_UNAVAILABLE``; a
    missing file (or a missing iteration row) means the run cannot corroborate
    the insertion directory, so the age stays unavailable rather than guessed.
    """
    path = os.path.join(cwd or os.getcwd(), "training_lifecycle.jsonl")
    out: dict[int, dict] = {}
    if not os.path.exists(path):
        return out
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                it = row.get("iteration")
                if it is None:
                    continue
                out[int(it)] = {
                    "selfplay_generator_hash": row.get("selfplay_generator_hash")
                    or row.get("trainer_input_hash"),
                    "candidate_output_hash": row.get("candidate_output_hash"),
                    "device": row.get("device"),
                }
    except OSError:
        return {}
    return out


class ReplayProvenanceRecorder:
    """Compact per-iteration replay-provenance recorder (one per iteration)."""

    def __init__(self, selection_iteration: int, cwd: str | None = None):
        self.selection_iteration = int(selection_iteration)
        self.cwd = cwd or os.getcwd()
        self._lifecycle = arm_iteration_provenance(self.cwd)
        self.groups: list[dict] = []
        self.missing_dirs: list[int] = []
        self.stop_reason: str | None = None
        self.stop_at_insertion: int | None = None
        self.replay_window_cap: int | None = None
        self.external: dict | None = None

    # -- observation hooks (called by the loader/trainer; pure bookkeeping) --
    def note_missing_dir(self, insertion_iteration: int) -> None:
        self.missing_dirs.append(int(insertion_iteration))

    def note_stop(self, insertion_iteration: int, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = str(reason)
            self.stop_at_insertion = int(insertion_iteration)

    def record_replay_group(
        self,
        *,
        insertion_iteration: int,
        keep_ratio: float,
        files_considered: int,
        files_selected: int,
        rows_loaded: int,
        rows_before_cap: int,
        rows_after_cap: int,
        replay_window_cap: int | None = None,
    ) -> dict:
        """Record one ``datasets/iter{K}`` replay group observed by the loader."""
        ins = int(insertion_iteration)
        age = self.selection_iteration - ins
        facts = self._lifecycle.get(ins)
        age_status = "OBSERVED" if facts is not None else "LEGACY_AGE_UNAVAILABLE"
        rows_entering_cap = int(rows_before_cap) + int(rows_loaded)
        row = {
            "schema": PROVENANCE_SCHEMA,
            "provenance_version": PROVENANCE_VERSION,
            "selection_iteration": self.selection_iteration,
            "insertion_iteration": ins,
            "source_type": "replay_selfplay",
            "source_class": classify_source("replay_selfplay"),
            "age_iterations": age if age_status == "OBSERVED" else None,
            "age_status": age_status,
            "age_bucket": age_bucket(age if age_status == "OBSERVED" else None),
            "effective_keep_ratio": round(float(keep_ratio), 6),
            "selection_weight": round(float(keep_ratio), 6),
            "files_considered": int(files_considered),
            "files_selected": int(files_selected),
            "eligible": int(files_considered) > 0,
            "selected": int(files_selected) > 0,
            "selection_reason": None if int(files_selected) > 0 else "no_files_selected",
            "rows_loaded": int(rows_loaded),
            "rows_entering_cap": rows_entering_cap,
            # Running total after the cap for THIS step, plus the additive delta
            # (``rows_retained_delta``) so per-age-bucket sums add up to the final
            # retained replay window without double counting.
            "rows_running_after_cap": int(rows_after_cap),
            "rows_retained_delta": max(0, int(rows_after_cap) - int(rows_before_cap)),
            "rows_discarded_by_cap": max(0, rows_entering_cap - int(rows_after_cap)),
            "generator_checkpoint_hash": (facts or {}).get("selfplay_generator_hash"),
            "generator_hash_status": "OBSERVED" if facts else "UNAVAILABLE",
            "replay_window_cap": (
                int(replay_window_cap) if replay_window_cap is not None else self.replay_window_cap
            ),
        }
        if replay_window_cap is not None:
            self.replay_window_cap = int(replay_window_cap)
        self.groups.append(row)
        return row

    def record_external(self, *, rows_loaded: int, source_labels=None) -> dict:
        """Record the external (non-iteration-indexed) portion of the window."""
        self.external = {
            "schema": PROVENANCE_SCHEMA,
            "provenance_version": PROVENANCE_VERSION,
            "selection_iteration": self.selection_iteration,
            "source_type": "external",
            "source_class": classify_source("external"),
            "age_iterations": None,
            "age_status": "NOT_APPLICABLE_EXTERNAL",
            "age_bucket": None,
            "rows_loaded": int(rows_loaded or 0),
            "source_labels": sorted(str(s) for s in (source_labels or [])),
        }
        return self.external

    # -- summary -----------------------------------------------------------
    def summarize(self, current_generation_rows: int | None = None) -> dict:
        """Compact per-iteration summary (what the lifecycle row carries)."""
        buckets: dict[str, dict] = {
            label: {
                "age_min": lo,
                "age_max": hi,
                "n_source_groups": 0,
                "rows_loaded": 0,
                "rows_entering_cap": 0,
                "rows_retained": 0,
                "rows_discarded_by_cap": 0,
            }
            for lo, hi, label in AGE_BUCKETS
        }
        unavailable = {
            "n_source_groups": 0,
            "rows_loaded": 0,
            "rows_entering_cap": 0,
            "rows_retained": 0,
            "rows_discarded_by_cap": 0,
        }
        for g in self.groups:
            label = g.get("age_bucket")
            target = buckets.get(label) if label else unavailable
            target["n_source_groups"] += 1
            for key in (
                "rows_loaded",
                "rows_entering_cap",
                "rows_retained_delta",
                "rows_discarded_by_cap",
            ):
                target["rows_retained" if key == "rows_retained_delta" else key] += int(
                    g.get(key) or 0
                )
        observed = [g for g in self.groups if g["age_status"] == "OBSERVED"]
        retained = self.groups[-1]["rows_running_after_cap"] if self.groups else 0
        if observed and len(observed) == len(self.groups):
            availability = "OBSERVED_AT_SHARD_GROUP_LEVEL"
        elif observed:
            availability = "PARTIAL"
        elif self.groups:
            availability = "LEGACY_AGE_UNAVAILABLE"
        else:
            availability = "UNAVAILABLE"
        return {
            "schema": PROVENANCE_SCHEMA,
            "provenance_version": PROVENANCE_VERSION,
            "age_bucket_definition": AGE_BUCKET_DEFINITION,
            "age_buckets": [label for _lo, _hi, label in AGE_BUCKETS],
            "selection_iteration": self.selection_iteration,
            "replay_window_cap": self.replay_window_cap,
            "n_source_groups": len(self.groups),
            "replay_rows_loaded_raw": sum(int(g["rows_loaded"]) for g in self.groups),
            "replay_rows_retained": int(retained),
            "age_buckets_detail": buckets,
            "legacy_age_unavailable": unavailable,
            "current_generation": {
                "source_class": classify_source("current_generation"),
                "insertion_iteration": self.selection_iteration,
                "age_iterations": 0,
                "age_status": "OBSERVED",
                "age_bucket": age_bucket(0),
                "rows": (
                    int(current_generation_rows) if current_generation_rows is not None else None
                ),
            },
            "external": self.external,
            "window_stop_reason": self.stop_reason,
            "window_stop_insertion_iteration": self.stop_at_insertion,
            "missing_replay_dirs": self.missing_dirs,
            "per_row_age_availability": availability,
            "note": (
                "Group-level provenance only: rows inside a datasets/iterK group share the "
                "insertion iteration, so age is exact per group and NOT duplicated per board "
                "tensor. rows_retained_after_cap is the observed capped-running delta."
            ),
        }


# ---------------------------------------------------------------------------
# process-global active recorder (one pipeline iteration runs in one process)
# ---------------------------------------------------------------------------

_ACTIVE: ReplayProvenanceRecorder | None = None


def begin(selection_iteration: int, cwd: str | None = None) -> ReplayProvenanceRecorder | None:
    """Start recording for one selection iteration (no-op when disabled)."""
    global _ACTIVE
    if not enabled():
        _ACTIVE = None
        return None
    _ACTIVE = ReplayProvenanceRecorder(selection_iteration, cwd=cwd)
    return _ACTIVE


def current() -> ReplayProvenanceRecorder | None:
    return _ACTIVE


def record_external_rows(external_cd, source_labels=None) -> dict | None:
    """Record the external portion of the window from a ColumnarData (best effort).

    External rows are not iteration-indexed, so they carry no age; the source
    labels are reported so the current/replay/external split is auditable.
    """
    rec = _ACTIVE
    if rec is None:
        return None
    try:
        rows = len(external_cd) if external_cd is not None else 0
    except Exception:
        rows = 0
    labels = list(source_labels or [])
    if not labels and external_cd is not None:
        try:
            import numpy as _np

            codes = getattr(external_cd, "sources", None)
            if codes is not None:
                from beta_chess.data_loader import SOURCE_CODE_TO_LABEL

                labels = sorted({SOURCE_CODE_TO_LABEL.get(int(c), "unknown") for c in _np.unique(codes)})
        except Exception:
            labels = []
    return rec.record_external(rows_loaded=rows, source_labels=labels)


def _output_path(recorder: ReplayProvenanceRecorder) -> str:
    return os.path.join(
        recorder.cwd,
        "datasets",
        f"iter{recorder.selection_iteration}",
        "_replay_provenance_sources.jsonl",
    )


def finish(
    selection_iteration: int | None = None, current_generation_rows: int | None = None
) -> dict | None:
    """Flush the recorder atomically and return the summary (never raises)."""
    global _ACTIVE
    rec = _ACTIVE
    _ACTIVE = None
    if rec is None:
        return None
    summary = None
    try:
        summary = rec.summarize(current_generation_rows=current_generation_rows)
        path = _output_path(rec)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for row in rec.groups:
                f.write(json.dumps(row, sort_keys=True, default=str) + "\n")
            if rec.external is not None:
                f.write(json.dumps(rec.external, sort_keys=True, default=str) + "\n")
        os.replace(tmp, path)
        summary["provenance_file"] = path.replace("\\", "/")
    except Exception as exc:  # pragma: no cover - observability must never break training
        if summary is None:
            return None
        summary["write_error"] = f"{type(exc).__name__}: {exc}"
    return summary
