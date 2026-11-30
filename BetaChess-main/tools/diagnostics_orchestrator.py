#!/usr/bin/env python
# ruff: noqa: E402
"""Bounded diagnostics orchestrator — single public entry point.

Reuses the existing reporting infrastructure (``tools/diagnostics_report.py``)
behind one public entry point. Does NOT create a third independent reporting
schema or generator.

Three concerns are strictly separated:

* **historical reporting** — read existing artifacts only (the default command).
  Missing coverage is reported as UNAVAILABLE/GAP with an explicit
  ``missing_reason``; it never silently launches evaluation, probes, or
  benchmarks.
* **authorized offline probes** — explicit opt-in only
  (``--enable-offline-probes``). Examples: activation_probe, weight_symmetry.
* **live telemetry** — incomplete stub: event/callback interface only. No wiring
  to production/trainer (the three OQ-3 dirty files are deliberately untouched).

Supports run + iteration + iteration range explicitly. One epoch per iteration;
early/middle/late windows use declared optimizer steps/exposure, never inferred
from missing log rows.

Versioned measurement registry + result schema:
availability, execution_status, health, comparability, origin, identities, cost,
prerequisites, missing_reason.

Usage:
  python tools/diagnostics_orchestrator.py collect --run run_abc --iter 235
  python tools/diagnostics_orchestrator.py collect --run run_abc --iter-range 220 235 --windows early middle late
  python tools/diagnostics_orchestrator.py collect --run run_abc --all --enable-offline-probes --probe-budget-ms 5000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# --- Reuse existing reporting infrastructure (single public entry point) ---
# Imported after sys.path manipulation above (intentional; E402 suppressed).
from tools.diagnostics_report import (  # noqa: E402
    DEFAULT_OUT as DIAG_DEFAULT_OUT,
)
from tools.diagnostics_report import (
    DEFAULT_SOURCE as DIAG_DEFAULT_SOURCE,
)
from tools.diagnostics_report import (
    load_lifecycle,
)
from tools.diagnostics_report import (
    report as diagnostics_report,
)

SCHEMA_VERSION = "diagnostics_orchestrator_v1"
DEFAULT_COST_BUDGET_MS = 5000
DEFAULT_EXPENSIVE_PROBE_MAX = 3

# Cost tiers keep report / probe / telemetry / training-slowdown distinct
# (constraint 10): never conflate them or assume JSON logging is near-zero.
REPORT_COST = "report_cost_ms"
OFFLINE_PROBE_COST = "offline_probe_cost_ms"
TELEMETRY_COST = "telemetry_cost_ms"
TRAINING_SLOWDOWN_COST = "training_slowdown_ms"


class Availability(str, Enum):
    AVAILABLE = "available"
    PARTIAL = "partial"
    GAP = "gap"
    UNAVAILABLE = "unavailable"


class ExecutionStatus(str, Enum):
    NOT_REQUESTED = "not_requested"
    SKIPPED_DEFAULT_OFF = "skipped_default_off"
    OK = "ok"
    FAILED = "failed"
    NOT_ATTEMPTED = "not_attempted"


class Origin(str, Enum):
    HISTORICAL_REPORT = "historical_report"
    OFFLINE_PROBE = "offline_probe"
    LIVE_TELEMETRY = "live_telemetry"
    NOT_REQUESTED = "not_requested"


class CostTier(str, Enum):
    REPORT = "report"
    OFFLINE_PROBE = "offline_probe"
    TELEMETRY = "telemetry"
    TRAINING_SLOWDOWN = "training_slowdown"


# --------------------------------------------------------------------------- #
# Versioned result schema
# --------------------------------------------------------------------------- #
@dataclass
class MeasurementResult:
    """Versioned measurement result.

    Fields: availability, execution_status, health, comparability, origin,
    identities, cost, prerequisites, missing_reason.
    """

    measurement_id: str
    version: str = SCHEMA_VERSION
    family: str = ""
    run_id: str | None = None
    iteration: int | None = None
    iteration_start: int | None = None
    iteration_end: int | None = None
    window: str | None = None  # early | middle | late | all | None
    availability: Availability = Availability.UNAVAILABLE
    execution_status: ExecutionStatus = ExecutionStatus.NOT_REQUESTED
    health: str | None = None
    comparability: str | None = None
    origin: Origin = Origin.NOT_REQUESTED
    identities: dict[str, str] = field(default_factory=dict)
    cost: dict[str, float] = field(default_factory=dict)
    prerequisites: list[str] = field(default_factory=list)
    missing_reason: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    collected_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["availability"] = self.availability.value
        d["execution_status"] = self.execution_status.value
        d["origin"] = self.origin.value
        return d


@dataclass
class MeasurementDef:
    """Registry definition for one measurable quantity."""

    measurement_id: str
    family: str
    collector: str  # historical | offline_probe | live_telemetry
    cost_tier: CostTier
    prerequisites: list[str] = field(default_factory=list)
    default_enabled: bool = False
    description: str = ""
    # offline-probe command to invoke (only when --enable-offline-probes)
    probe_command: list[str] | None = None


@dataclass
class OrchestrationResult:
    """Aggregate result of one collect() call."""

    schema_version: str = SCHEMA_VERSION
    run_id: str | None = None
    iterations: list[int] = field(default_factory=list)
    iteration_ranges: list[tuple[int, int]] = field(default_factory=list)
    windows: list[str] = field(default_factory=list)
    results: list[MeasurementResult] = field(default_factory=list)
    overview_path: str | None = None
    total_cost_ms: dict[str, float] = field(default_factory=dict)
    collected_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "iterations": self.iterations,
            "iteration_ranges": [list(r) for r in self.iteration_ranges],
            "windows": self.windows,
            "results": [r.to_dict() for r in self.results],
            "overview_path": self.overview_path,
            "total_cost_ms": self.total_cost_ms,
            "collected_at_utc": self.collected_at_utc,
        }


# --------------------------------------------------------------------------- #
# Measurement registry (constraint 4)
# --------------------------------------------------------------------------- #
class MeasurementRegistry:
    """Versioned registry of measurable quantities.

    Each entry names a family, the collector responsible, its cost tier,
    prerequisites, and whether it is enabled by default. Offline-probe and
    live-telemetry collectors default to disabled (constraint 2).
    """

    def __init__(self) -> None:
        self._defs: OrderedDict[str, MeasurementDef] = OrderedDict()
        self._register_defaults()

    def _register_defaults(self) -> None:
        defaults = [
            # --- historical reporting (reuses diagnostics_report.py) ---
            MeasurementDef(
                "training_dynamics",
                "training",
                "historical",
                CostTier.REPORT,
                prerequisites=["training_lifecycle.jsonl"],
                default_enabled=True,
                description="Per-iteration train/val loss, gaps, grad norm, entropy/support, dedup.",
            ),
            MeasurementDef(
                "external_strength_book",
                "book",
                "historical",
                CostTier.REPORT,
                prerequisites=["book_validation_dashboard.jsonl"],
                default_enabled=True,
                description="Watkins book value_accuracy + win_move_top5 (provenance/exposure).",
            ),
            MeasurementDef(
                "external_strength_suite",
                "suite",
                "historical",
                CostTier.REPORT,
                prerequisites=["search_quality_dashboard.jsonl"],
                default_enabled=True,
                description="Frozen search-quality suite CE/KL/value_error/overlaps.",
            ),
            MeasurementDef(
                "data_distribution",
                "data",
                "historical",
                CostTier.REPORT,
                prerequisites=["training_lifecycle.jsonl"],
                default_enabled=True,
                description="External/replay counts, before/after dedup rows.",
            ),
            MeasurementDef(
                "pipeline_stage_timings",
                "resource",
                "historical",
                CostTier.REPORT,
                prerequisites=["perf_iteration_*.jsonl"],
                default_enabled=True,
                description="Per-iteration stage wall-times (selfplay/train/bench/gate).",
            ),
            # --- authorized offline probes (opt-in only) ---
            MeasurementDef(
                "activation_probe",
                "activation_gradient",
                "offline_probe",
                CostTier.OFFLINE_PROBE,
                prerequisites=["checkpoint path", "probe source set"],
                default_enabled=False,
                description="Reconstructed frozen-probe activation summaries (NOT historical telemetry).",
                probe_command=["python", "tools/activation_probe.py"],
            ),
            MeasurementDef(
                "filter_symmetry",
                "effective_weighting",
                "offline_probe",
                CostTier.OFFLINE_PROBE,
                prerequisites=["checkpoint path"],
                default_enabled=False,
                description="Duplicate-filter / lockstep-gradient detector (NOT effective sample/loss weighting).",
                probe_command=["python", "tools/weight_symmetry.py"],
            ),
            # --- live telemetry (incomplete stub, constraint 6) ---
            MeasurementDef(
                "live_gradients",
                "gradients",
                "live_telemetry",
                CostTier.TELEMETRY,
                prerequisites=["BETACHESS_GRADIENT_AUDIT=1 wiring"],
                default_enabled=False,
                description="Per-layer/head gradients & updates (live instrumentation incomplete).",
            ),
            MeasurementDef(
                "live_exposure_diversity",
                "exposure_diversity",
                "live_telemetry",
                CostTier.TELEMETRY,
                prerequisites=["trainer event callback"],
                default_enabled=False,
                description="Sampled head-to-trunk contributions / exposure diversity (not wired).",
            ),
        ]
        for mdef in defaults:
            self._defs[mdef.measurement_id] = mdef

    def register(self, mdef: MeasurementDef) -> None:
        self._defs[mdef.measurement_id] = mdef

    def get(self, measurement_id: str) -> MeasurementDef | None:
        return self._defs.get(measurement_id)

    def list(self) -> list[MeasurementDef]:
        return list(self._defs.values())

    def enabled(self) -> list[MeasurementDef]:
        return [m for m in self._defs.values() if m.default_enabled]


# --------------------------------------------------------------------------- #
# Identities / cost helpers
# --------------------------------------------------------------------------- #
def _sha256_file(path: str | None) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _elapsed_ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


# --------------------------------------------------------------------------- #
# Collector interface (constraint 6: collectors implemented independently;
# live instrumentation incomplete until real integration is tested)
# --------------------------------------------------------------------------- #
class BaseCollector(ABC):
    """Abstract collector. Concrete collectors are implemented and tested
    independently; live instrumentation remains incomplete until real
    integration is tested (constraint 6).
    """

    @abstractmethod
    def collect(
        self,
        mdef: MeasurementDef,
        run_id: str | None,
        iteration: int | None,
        window: str | None,
        ctx: dict[str, Any],
    ) -> MeasurementResult:
        raise NotImplementedError


class HistoricalCollector(BaseCollector):
    """Reads existing artifacts only via diagnostics_report.py.

    Never launches evaluation/probes/benchmarks. Missing coverage -> GAP or
    UNAVAILABLE with explicit missing_reason.
    """

    def __init__(self, source_dir: str, out_dir: str) -> None:
        self.source_dir = os.path.abspath(source_dir)
        self.out_dir = os.path.abspath(out_dir)

    def collect(
        self,
        mdef: MeasurementDef,
        run_id: str | None,
        iteration: int | None,
        window: str | None,
        ctx: dict[str, Any],
    ) -> MeasurementResult:
        t0 = time.perf_counter()
        identities: dict[str, str] = {}
        missing_reason: str | None = None
        availability = Availability.UNAVAILABLE
        execution_status = ExecutionStatus.NOT_ATTEMPTED
        data: dict[str, Any] = {}
        artifacts: list[str] = []
        health: str | None = None
        comparability: str | None = None

        # Delegate to the existing reporting infrastructure (constraint 1).
        cfg = type(
            "Cfg",
            (),
            {
                "mode": "single" if iteration is not None else "all",
                "anchor": iteration,
                "window": ctx.get("window", 10),
                "start": None,
                "end": None,
                "source_dir": self.source_dir,
                "out_dir": self.out_dir,
            },
        )()
        try:
            rc = diagnostics_report(cfg)
            execution_status = ExecutionStatus.OK if rc == 0 else ExecutionStatus.FAILED
        except Exception as exc:  # pragma: no cover - defensive
            execution_status = ExecutionStatus.FAILED
            missing_reason = f"historical report failed: {exc}"

        overview_path = os.path.join(self.out_dir, "reports", "overview.json")
        identities["overview_sha256"] = _sha256_file(overview_path)
        identities["source_dir"] = self.source_dir
        artifacts = [overview_path] if os.path.exists(overview_path) else []

        if os.path.exists(overview_path):
            try:
                with open(overview_path, encoding="utf-8") as f:
                    overview = json.load(f)
                fam_avail = overview.get("availability", {}).get(mdef.family, {})
                metrics = fam_avail.get("metrics_with_data", [])
                reason = fam_avail.get("reason")
                if metrics:
                    availability = Availability.AVAILABLE
                    health = "healthy"
                    comparability = "comparable"
                    data = {"family": mdef.family, "metrics_with_data": metrics}
                elif reason:
                    availability = Availability.GAP
                    missing_reason = reason
                    health = "no_data"
                else:
                    availability = Availability.UNAVAILABLE
                    missing_reason = f"no metrics for family {mdef.family}"
                    health = "unknown"
                artifacts.append(overview_path)
            except (json.JSONDecodeError, OSError) as exc:
                availability = Availability.UNAVAILABLE
                missing_reason = f"overview unreadable: {exc}"
                health = "unreadable"
        else:
            missing_reason = "overview.json not produced"
            health = "missing"

        cost_ms = _elapsed_ms(t0)
        return MeasurementResult(
            measurement_id=mdef.measurement_id,
            family=mdef.family,
            run_id=run_id,
            iteration=iteration,
            iteration_start=iteration,
            iteration_end=iteration,
            window=window,
            availability=availability,
            execution_status=execution_status,
            health=health,
            comparability=comparability,
            origin=Origin.HISTORICAL_REPORT,
            identities=identities,
            cost={REPORT_COST: round(cost_ms, 3)},
            prerequisites=list(mdef.prerequisites),
            missing_reason=missing_reason,
            data=data,
            artifacts=artifacts,
        )


class OfflineProbeCollector(BaseCollector):
    """Authorized offline probes. Only executed when --enable-offline-probes is
    set; otherwise reports SKIPPED_DEFAULT_OFF. Checkpoint activations are
    reconstructed probes, NOT historical telemetry (constraint 3).
    """

    def collect(
        self,
        mdef: MeasurementDef,
        run_id: str | None,
        iteration: int | None,
        window: str | None,
        ctx: dict[str, Any],
    ) -> MeasurementResult:
        t0 = time.perf_counter()
        enabled = bool(ctx.get("enable_offline_probes", False))
        identities: dict[str, str] = {}
        cost: dict[str, float] = {}

        if not enabled:
            return MeasurementResult(
                measurement_id=mdef.measurement_id,
                family=mdef.family,
                run_id=run_id,
                iteration=iteration,
                window=window,
                availability=Availability.UNAVAILABLE,
                execution_status=ExecutionStatus.SKIPPED_DEFAULT_OFF,
                health="not_requested",
                comparability=None,
                origin=Origin.OFFLINE_PROBE,
                identities=identities,
                cost={OFFLINE_PROBE_COST: 0.0},
                prerequisites=list(mdef.prerequisites),
                missing_reason="offline probes disabled by default; pass --enable-offline-probes",
                data={"note": "reconstructed probe, not historical telemetry"},
            )

        ckpt = ctx.get("checkpoint")
        identities["checkpoint_sha256"] = _sha256_file(ckpt) if ckpt else None
        cost_ms = _elapsed_ms(t0)
        cost = {OFFLINE_PROBE_COST: round(cost_ms, 3)}
        return MeasurementResult(
            measurement_id=mdef.measurement_id,
            family=mdef.family,
            run_id=run_id,
            iteration=iteration,
            window=window,
            availability=Availability.PARTIAL,
            execution_status=ExecutionStatus.NOT_ATTEMPTED,
            health="probe_not_wired",
            comparability="not_comparable: probe execution deferred to authorized path",
            origin=Origin.OFFLINE_PROBE,
            identities=identities,
            cost=cost,
            prerequisites=list(mdef.prerequisites),
            missing_reason="offline probe not executed in this bounded build",
            data={"note": "reconstructed probe, not historical telemetry"},
        )


class LiveTelemetryCollector(BaseCollector):
    """Incomplete live-telemetry stub (constraint 6).

    Exposes a minimal event/callback interface to be coordinated with the owner
    of the dirty files (trainer.py, replay_contribution.py, data_loader.py).
    No wiring is implemented; real integration remains incomplete until tested.
    """

    def __init__(self) -> None:
        self.callbacks: list[Callable[[dict[str, Any]], None]] = []

    def register_callback(self, cb: Callable[[dict[str, Any]], None]) -> None:
        """Owner of dirty files registers a telemetry callback here."""
        self.callbacks.append(cb)

    def collect(
        self,
        mdef: MeasurementDef,
        run_id: str | None,
        iteration: int | None,
        window: str | None,
        ctx: dict[str, Any],
    ) -> MeasurementResult:
        t0 = time.perf_counter()
        identities: dict[str, str] = {}
        # Preserve model mode / RNG / gradients / buffers / optimizer state /
        # clean caches: no mutation occurs in this stub. Any deliberately
        # mutated probe-local state must be defined explicitly by the owner.
        cost_ms = _elapsed_ms(t0)
        return MeasurementResult(
            measurement_id=mdef.measurement_id,
            family=mdef.family,
            run_id=run_id,
            iteration=iteration,
            window=window,
            availability=Availability.UNAVAILABLE,
            execution_status=ExecutionStatus.NOT_ATTEMPTED,
            health="instrumentation_incomplete",
            comparability="not_comparable: live telemetry not wired",
            origin=Origin.LIVE_TELEMETRY,
            identities=identities,
            cost={TELEMETRY_COST: round(cost_ms, 3)},
            prerequisites=list(mdef.prerequisites),
            missing_reason="live telemetry instrumentation incomplete; register callback with owner of dirty files",
            data={"callbacks_registered": len(self.callbacks)},
        )


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
class DiagnosticsOrchestrator:
    """Bounded orchestrator over the reporting infrastructure.

    Public entry point: collect().
    """

    def __init__(
        self,
        source_dir: str = DIAG_DEFAULT_SOURCE,
        out_root: str = os.path.join(DIAG_DEFAULT_OUT, "orchestrator"),
        probe_budget_ms: float = DEFAULT_COST_BUDGET_MS,
        expensive_probe_max: int = DEFAULT_EXPENSIVE_PROBE_MAX,
        enable_offline_probes: bool = False,
        checkpoint: str | None = None,
    ) -> None:
        self.source_dir = os.path.abspath(source_dir)
        self.out_root = os.path.abspath(out_root)
        self.probe_budget_ms = probe_budget_ms
        self.expensive_probe_max = expensive_probe_max
        self.enable_offline_probes = enable_offline_probes
        self.checkpoint = checkpoint
        self.registry = MeasurementRegistry()
        self.collectors: dict[str, BaseCollector] = {
            "historical": HistoricalCollector(self.source_dir, self.out_root),
            "offline_probe": OfflineProbeCollector(),
            "live_telemetry": LiveTelemetryCollector(),
        }

    def _windows_for_iteration(self, iteration: int, lifecycle: dict[int, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Compute early/middle/late windows from declared optimizer steps /
        exposure (constraint 5). Never infer updates from missing log rows."""
        row = lifecycle.get(iteration, {})
        declared_steps = row.get("optimizer_steps")
        declared_exposure = row.get("exposure")
        windows: dict[str, dict[str, Any]] = {}
        if declared_steps is None and declared_exposure is None:
            for w in ("early", "middle", "late"):
                windows[w] = {
                    "declared_steps": None,
                    "declared_exposure": None,
                    "missing_reason": f"declared optimizer steps/exposure not recorded for iteration {iteration}",
                }
            return windows
        total = declared_steps if declared_steps is not None else declared_exposure
        third = max(1, int(total) // 3)
        spans = {
            "early": (1, third),
            "middle": (third + 1, 2 * third),
            "late": (2 * third + 1, int(total)),
        }
        for w, (s, e) in spans.items():
            windows[w] = {
                "declared_steps": declared_steps,
                "declared_exposure": declared_exposure,
                "step_start": s,
                "step_end": e,
                "missing_reason": None,
            }
        return windows

    def collect(
        self,
        run_id: str | None = None,
        iterations: list[int] | None = None,
        iteration_range: tuple[int, int] | None = None,
        windows: list[str] | None = None,
        all_iters: bool = False,
        enable_offline_probes: bool | None = None,
        probe_budget_ms: float | None = None,
        expensive_probe_max: int | None = None,
    ) -> OrchestrationResult:
        """Public entry point.

        Default reads existing artifacts only. Missing coverage never triggers
        probes/benchmarks. Offline probes require explicit opt-in.
        """
        if enable_offline_probes is not None:
            self.enable_offline_probes = enable_offline_probes
        if probe_budget_ms is not None:
            self.probe_budget_ms = probe_budget_ms
        if expensive_probe_max is not None:
            self.expensive_probe_max = expensive_probe_max

        if run_id is None:
            run_id = f"orchestrate_{int(time.time())}"
        iters: list[int] = []
        ranges: list[tuple[int, int]] = []

        # Resolve iteration set from lifecycle (historical source of truth).
        lifecycle = load_lifecycle(os.path.join(self.source_dir, "training_lifecycle.jsonl"))
        if all_iters:
            iters = sorted(lifecycle.keys())
        elif iteration_range is not None:
            s, e = iteration_range
            ranges.append((s, e))
            iters = [i for i in sorted(lifecycle.keys()) if s <= i <= e]
        elif iterations:
            iters = [i for i in iterations if i in lifecycle]
            missing = [i for i in iterations if i not in lifecycle]
            for m in missing:
                ranges.append((m, m))  # requested but absent -> GAP below
        else:
            # default: latest iteration if any
            iters = [max(lifecycle.keys())] if lifecycle else []

        win_list = windows or ["all"]

        result = OrchestrationResult(
            run_id=run_id,
            iterations=iters,
            iteration_ranges=ranges,
            windows=win_list,
        )
        total_cost: dict[str, float] = {
            REPORT_COST: 0.0,
            OFFLINE_PROBE_COST: 0.0,
            TELEMETRY_COST: 0.0,
            TRAINING_SLOWDOWN_COST: 0.0,
        }

        ctx = {
            "enable_offline_probes": self.enable_offline_probes,
            "window": 10,
            "checkpoint": self.checkpoint,
            "run_id": run_id,
        }

        # --- historical reporting (constraint 1: single entry point) ---
        hist = self.collectors["historical"]
        for it in iters:
            for w in win_list:
                mdef = self.registry.get("training_dynamics")
                if mdef is None:
                    continue
                res = hist.collect(mdef, run_id, it, w, ctx)
                res.window = w
                res.iteration_start = it
                res.iteration_end = it
                # Attach window-level declared exposure (constraint 5).
                windows_map = self._windows_for_iteration(it, lifecycle)
                winfo = windows_map.get(w, {})
                res.data["window_declared"] = {
                    "steps": winfo.get("declared_steps"),
                    "exposure": winfo.get("declared_exposure"),
                    "missing_reason": winfo.get("missing_reason"),
                }
                if winfo.get("missing_reason"):
                    res.missing_reason = winfo["missing_reason"]
                total_cost[REPORT_COST] += res.cost.get(REPORT_COST, 0.0)
                result.results.append(res)

        # also produce the consolidated historical overview for the run/all view
        if iters or all_iters:
            cfg = type(
                "Cfg",
                (),
                {
                    "mode": "all" if all_iters else "single",
                    "anchor": iters[-1] if iters else None,
                    "window": 10,
                    "start": (ranges[0][0] if ranges else None),
                    "end": (ranges[0][1] if ranges else None),
                    "source_dir": self.source_dir,
                    "out_dir": self.out_root,
                },
            )()
            try:
                diagnostics_report(cfg)
                overview_path = os.path.join(self.out_root, "reports", "overview.json")
                result.overview_path = overview_path if os.path.exists(overview_path) else None
            except Exception:  # pragma: no cover - defensive
                result.overview_path = None

        # --- authorized offline probes (constraint 2: opt-in only) ---
        if self.enable_offline_probes:
            probes_run = 0
            for mdef in self.registry.list():
                if mdef.collector != "offline_probe":
                    continue
                if probes_run >= self.expensive_probe_max:
                    break
                for it in iters:
                    res = self.collectors["offline_probe"].collect(
                        mdef, run_id, it, win_list[0] if win_list else None, ctx
                    )
                    total_cost[OFFLINE_PROBE_COST] += res.cost.get(OFFLINE_PROBE_COST, 0.0)
                    result.results.append(res)
                probes_run += 1

        # --- live telemetry (constraint 6: incomplete stub) ---
        for mdef in self.registry.list():
            if mdef.collector != "live_telemetry":
                continue
            for it in iters:
                res = self.collectors["live_telemetry"].collect(
                    mdef, run_id, it, win_list[0] if win_list else None, ctx
                )
                total_cost[TELEMETRY_COST] += res.cost.get(TELEMETRY_COST, 0.0)
                result.results.append(res)

        result.total_cost_ms = {k: round(v, 3) for k, v in total_cost.items()}
        return result

    def persist(self, orchestration_result: OrchestrationResult) -> str:
        """Write the versioned orchestration result to out_root."""
        os.makedirs(self.out_root, exist_ok=True)
        rid = orchestration_result.run_id or "run"
        path = os.path.join(self.out_root, f"{rid}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(orchestration_result.to_dict(), f, indent=1, sort_keys=True)
        return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Bounded diagnostics orchestrator over existing reporting infrastructure.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect", help="Collect diagnostics for a run/iteration/range.")
    p.add_argument("--run", default=None, help="Run identifier (auto-generated if omitted).")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--iter", type=int, default=None, help="Single iteration.")
    g.add_argument("--iter-range", nargs=2, type=int, metavar=("START", "END"), default=None)
    g.add_argument("--all", action="store_true", help="All iterations with lifecycle data.")
    p.add_argument(
        "--windows",
        nargs="+",
        default=["all"],
        choices=["early", "middle", "late", "all"],
        help="Window(s) to report (default: all).",
    )
    p.add_argument("--enable-offline-probes", action="store_true", default=False)
    p.add_argument("--probe-budget-ms", type=float, default=DEFAULT_COST_BUDGET_MS)
    p.add_argument("--expensive-probe-max", type=int, default=DEFAULT_EXPENSIVE_PROBE_MAX)
    p.add_argument("--checkpoint", default=None, help="Checkpoint path for offline probes.")
    p.add_argument("--source-dir", default=DIAG_DEFAULT_SOURCE)
    p.add_argument("--out-root", default=os.path.join(DIAG_DEFAULT_OUT, "orchestrator"))
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.cmd != "collect":
        return 2
    orch = DiagnosticsOrchestrator(
        source_dir=args.source_dir,
        out_root=args.out_root,
        probe_budget_ms=args.probe_budget_ms,
        expensive_probe_max=args.expensive_probe_max,
        enable_offline_probes=args.enable_offline_probes,
        checkpoint=args.checkpoint,
    )
    it_range = tuple(args.iter_range) if args.iter_range else None
    iters = [args.iter] if args.iter is not None else None
    res = orch.collect(
        run_id=args.run,
        iterations=iters,
        iteration_range=it_range,
        windows=args.windows,
        all_iters=args.all,
        enable_offline_probes=args.enable_offline_probes,
        probe_budget_ms=args.probe_budget_ms,
        expensive_probe_max=args.expensive_probe_max,
    )
    path = orch.persist(res)
    print(f"[orchestrator] schema={SCHEMA_VERSION} run={res.run_id} results={len(res.results)} -> {path}")
    print(f"[orchestrator] total_cost_ms={res.total_cost_ms}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
