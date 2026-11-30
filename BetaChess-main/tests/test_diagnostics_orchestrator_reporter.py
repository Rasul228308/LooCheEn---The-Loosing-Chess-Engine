"""Reporter tests for the bounded diagnostics orchestrator.

Scope: the orchestrator reuses the existing reporting infrastructure
(tools/diagnostics_report.py) behind a single public entry point. These tests
verify the bounded contract:

* default command reads existing artifacts only
* missing coverage is UNAVAILABLE/GAP with explicit missing_reason
* never silently launches evaluation/probes/benchmarks
* offline probes default to SKIPPED_DEFAULT_OFF
* live telemetry is NOT_ATTEMPTED (incomplete stub)
* versioned result schema fields are present
* cost tiers (report / probe / telemetry) are distinct

All tests are lightweight and use synthetic fixtures / monkeypatching. No
training, search evaluation, benchmarks, or production changes.
"""

from __future__ import annotations

import json
import os

import pytest

from tools.diagnostics_orchestrator import (
    OFFLINE_PROBE_COST,
    REPORT_COST,
    SCHEMA_VERSION,
    TELEMETRY_COST,
    Availability,
    DiagnosticsOrchestrator,
    ExecutionStatus,
    HistoricalCollector,
    MeasurementRegistry,
    MeasurementResult,
    Origin,
)

# Required result-schema fields (constraint 4).
REQUIRED_RESULT_FIELDS = {
    "measurement_id",
    "version",
    "family",
    "run_id",
    "iteration",
    "window",
    "availability",
    "execution_status",
    "health",
    "comparability",
    "origin",
    "identities",
    "cost",
    "prerequisites",
    "missing_reason",
    "data",
    "artifacts",
    "collected_at_utc",
}


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def tmp_run(tmp_path):
    source = tmp_path / "source"
    out = tmp_path / "out"
    source.mkdir()
    out.mkdir()
    return source, out


@pytest.fixture
def orch(tmp_run):
    source, out = tmp_run
    return DiagnosticsOrchestrator(source_dir=str(source), out_root=str(out), enable_offline_probes=False)


def _write_overview(out_dir, family_map):
    """Write a fake diagnostics_report overview.json for availability testing."""
    reports = os.path.join(out_dir, "reports")
    os.makedirs(reports, exist_ok=True)
    availability = {}
    for fam, metrics in family_map.items():
        availability[fam] = {
            "metrics_with_data": sorted(metrics),
            "reason": None if metrics else "no data for family",
        }
    availability["activation_gradient"] = {
        "metrics_with_data": [],
        "reason": "not available: no activations source wired",
    }
    availability["reliability"] = {
        "metrics_with_data": [],
        "reason": "not available: reliability source not wired",
    }
    report_obj = {
        "view": "single iter 5",
        "iters": [5],
        "families": {},
        "availability": availability,
        "source_dir": str(out_dir),
    }
    with open(os.path.join(reports, "overview.json"), "w", encoding="utf-8") as f:
        json.dump(report_obj, f, indent=1, sort_keys=True)


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def test_registry_has_expected_definitions():
    reg = MeasurementRegistry()
    ids = {m.measurement_id for m in reg.list()}
    expected = {
        "training_dynamics",
        "external_strength_book",
        "external_strength_suite",
        "data_distribution",
        "pipeline_stage_timings",
        "activation_probe",
        "filter_symmetry",
        "live_gradients",
        "live_exposure_diversity",
    }
    assert expected <= ids, f"missing definitions: {expected - ids}"
    # historical default-enabled; probes/telemetry default off
    enabled_ids = {m.measurement_id for m in reg.enabled()}
    assert "training_dynamics" in enabled_ids
    assert "activation_probe" not in enabled_ids
    assert "live_gradients" not in enabled_ids
    # cost tiers distinct
    book = reg.get("external_strength_book")
    act = reg.get("activation_probe")
    live = reg.get("live_gradients")
    assert book.cost_tier.value == "report"
    assert act.cost_tier.value == "offline_probe"
    assert live.cost_tier.value == "telemetry"


# --------------------------------------------------------------------------- #
# default reads existing artifacts only (constraint 2)
# --------------------------------------------------------------------------- #
def test_default_collect_reads_artifacts_only(orch):
    # No lifecycle file -> no iterations, no probes/benchmarks launched.
    res = orch.collect(run_id="run_x")
    assert res.run_id == "run_x"
    assert res.results == []  # nothing to report without lifecycle data
    # offline probes not requested -> no offline_probe results
    assert all(r.origin != Origin.OFFLINE_PROBE for r in res.results)
    assert all(r.origin != Origin.LIVE_TELEMETRY for r in res.results)


def test_offline_probes_skipped_by_default(orch):
    reg = orch.registry
    for mdef in reg.list():
        if mdef.collector == "offline_probe":
            res = orch.collectors["offline_probe"].collect(mdef, "run_x", 5, "all", {"enable_offline_probes": False})
            assert res.execution_status == ExecutionStatus.SKIPPED_DEFAULT_OFF
            assert res.origin == Origin.OFFLINE_PROBE
            assert res.cost.get(OFFLINE_PROBE_COST, 0.0) == 0.0
            assert "disabled by default" in (res.missing_reason or "")


def test_live_telemetry_not_attempted(orch):
    reg = orch.registry
    for mdef in reg.list():
        if mdef.collector == "live_telemetry":
            res = orch.collectors["live_telemetry"].collect(mdef, "run_x", 5, "all", {})
            assert res.execution_status == ExecutionStatus.NOT_ATTEMPTED
            assert res.origin == Origin.LIVE_TELEMETRY
            assert res.availability == Availability.UNAVAILABLE
            assert "incomplete" in (res.missing_reason or "")


# --------------------------------------------------------------------------- #
# historical collector availability + missing_reason
# --------------------------------------------------------------------------- #
def test_historical_available_when_metrics_present(orch, monkeypatch, tmp_run):
    source, out = tmp_run
    _write_overview(out, {"training": ["final_train_loss", "grad_norm_mean"]})
    monkeypatch.setattr("tools.diagnostics_orchestrator.diagnostics_report", lambda cfg: 0)
    coll = HistoricalCollector(str(source), str(out))
    mdef = orch.registry.get("training_dynamics")
    res = coll.collect(mdef, "run_x", 5, "all", {})
    assert res.availability == Availability.AVAILABLE
    assert res.execution_status == ExecutionStatus.OK
    assert res.origin == Origin.HISTORICAL_REPORT
    assert res.health == "healthy"
    assert res.comparability == "comparable"
    assert res.missing_reason is None
    assert set(res.data.keys()) >= {"family", "metrics_with_data"}
    # all required schema fields present
    assert set(res.to_dict().keys()) >= REQUIRED_RESULT_FIELDS
    # report cost tier distinct and > 0
    assert REPORT_COST in res.cost
    assert OFFLINE_PROBE_COST not in res.cost
    assert TELEMETRY_COST not in res.cost


def test_historical_gap_when_no_metrics(orch, monkeypatch, tmp_run):
    source, out = tmp_run
    _write_overview(out, {"training": []})
    monkeypatch.setattr("tools.diagnostics_orchestrator.diagnostics_report", lambda cfg: 0)
    coll = HistoricalCollector(str(source), str(out))
    mdef = orch.registry.get("training_dynamics")
    res = coll.collect(mdef, "run_x", 5, "all", {})
    assert res.availability == Availability.GAP
    assert res.missing_reason is not None
    assert res.execution_status == ExecutionStatus.OK
    assert res.origin == Origin.HISTORICAL_REPORT


def test_result_version_and_required_fields(orch):
    mdef = orch.registry.get("training_dynamics")
    res = MeasurementResult(
        measurement_id=mdef.measurement_id,
        family=mdef.family,
        run_id="run_x",
        iteration=5,
        availability=Availability.AVAILABLE,
        execution_status=ExecutionStatus.OK,
        origin=Origin.HISTORICAL_REPORT,
    )
    d = res.to_dict()
    assert d["version"] == SCHEMA_VERSION
    assert set(d.keys()) >= REQUIRED_RESULT_FIELDS
    assert d["availability"] == Availability.AVAILABLE.value
    assert d["execution_status"] == ExecutionStatus.OK.value
    assert d["origin"] == Origin.HISTORICAL_REPORT.value
