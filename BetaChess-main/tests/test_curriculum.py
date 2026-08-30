"""Curriculum phase-coverage tests.

Regression context: Phase 3 used end_iter=61 (half-open [35, 61)), so
iterations >= 61 fell through to global SOURCE_FRACTION_LIMITS (lichess
0.08 -> 0.50), doubling the replay window and optimizer steps and causing
the block-3 policy regression. Phase 3 is now open-ended (end_iter null)
and an uncovered iteration after curriculum start is a hard error.
"""

import json

import pytest

from beta_chess.curriculum import (
    CurriculumCoverageError,
    get_curriculum_fraction_limits,
    get_phase_config,
    _find_curriculum_phase,
)


@pytest.fixture()
def real_phases():
    with open("settings.json", "r", encoding="utf-8") as f:
        settings = json.load(f)
    phases = settings["data"]["curriculum_phases"]
    return phases


def _patch_phases(monkeypatch, phases, enabled=True):
    import config as config_mod

    d = config_mod.load_config().data
    monkeypatch.setattr(d, "curriculum_enabled", enabled, raising=False)
    monkeypatch.setattr(d, "curriculum_phases", phases, raising=False)


# --- Boundary matrix on the REAL settings.json schedule ----------------------

def test_boundary_34_is_phase2(real_phases, monkeypatch):
    _patch_phases(monkeypatch, real_phases)
    phase = _find_curriculum_phase(34)
    assert int(phase["start_iter"]) == 15


def test_boundary_35_enters_steady_state(real_phases, monkeypatch):
    _patch_phases(monkeypatch, real_phases)
    phase = _find_curriculum_phase(35)
    assert int(phase["start_iter"]) == 35


def test_boundary_60_still_steady_state(real_phases, monkeypatch):
    _patch_phases(monkeypatch, real_phases)
    phase = _find_curriculum_phase(60)
    assert int(phase["start_iter"]) == 35


def test_boundary_61_still_steady_state_regression(real_phases, monkeypatch):
    """THE regression test: iter 61 must be covered (was the gap)."""
    _patch_phases(monkeypatch, real_phases)
    phase = _find_curriculum_phase(61)
    assert phase is not None
    assert int(phase["start_iter"]) == 35
    assert phase.get("end_iter") is None  # open-ended


def test_boundary_62_still_steady_state(real_phases, monkeypatch):
    _patch_phases(monkeypatch, real_phases)
    assert _find_curriculum_phase(62) is not None


def test_boundary_10000_still_steady_state(real_phases, monkeypatch):
    _patch_phases(monkeypatch, real_phases)
    phase = _find_curriculum_phase(10000)
    assert phase is not None
    assert int(phase["start_iter"]) == 35


def test_limits_at_61_match_phase3_not_global(real_phases, monkeypatch):
    _patch_phases(monkeypatch, real_phases)
    limits = get_curriculum_fraction_limits(61)
    # Raw phase-3 decayed value at 61: 0.08 - 0.003*(61-35) ~= 0.002, but the
    # min_lichess_fraction floor (0.05) applies — still NOT the global 0.5.
    phase3 = real_phases[3]
    raw = float(phase3["max_lichess"]) - float(phase3["lichess_decay_per_iter"]) * (61 - 35)
    min_lichess = 0.05
    expected = max(raw, min_lichess)
    assert limits["lichess"] == pytest.approx(expected, abs=1e-9)
    assert limits["lichess"] < 0.10  # NOT the global 0.5 default


# --- Hard no-fallback invariant ----------------------------------------------

def test_gapped_schedule_raises_after_curriculum_start(monkeypatch):
    """A gap in phase coverage after curriculum start must raise, not fall back."""
    gapped = [
        {"start_iter": 0, "end_iter": 10, "max_lichess": 0.7},
        {"start_iter": 20, "end_iter": None, "max_lichess": 0.05},
    ]
    _patch_phases(monkeypatch, gapped)
    with pytest.raises(CurriculumCoverageError):
        get_curriculum_fraction_limits(15)


def test_gapped_schedule_find_phase_raises(monkeypatch):
    gapped = [
        {"start_iter": 0, "end_iter": 10, "max_lichess": 0.7},
        {"start_iter": 20, "end_iter": None, "max_lichess": 0.05},
    ]
    _patch_phases(monkeypatch, gapped)
    with pytest.raises(CurriculumCoverageError):
        _find_curriculum_phase(15)


def test_before_curriculum_start_falls_back(monkeypatch):
    """Global defaults are legitimate only BEFORE the curriculum begins."""
    gapped = [
        {"start_iter": 20, "end_iter": None, "max_lichess": 0.05},
    ]
    _patch_phases(monkeypatch, gapped)
    limits = get_curriculum_fraction_limits(10)
    assert limits == get_curriculum_fraction_limits(10)  # deterministic
    assert _find_curriculum_phase(10) is None  # allowed pre-start


def test_disabled_curriculum_falls_back(monkeypatch):
    _patch_phases(monkeypatch, [{"start_iter": 0, "end_iter": 5}], enabled=False)
    # Must not raise even for huge iterations when disabled.
    assert isinstance(get_curriculum_fraction_limits(999999), dict)


# --- Open-ended semantics -----------------------------------------------------

def test_open_ended_phase_object(real_phases, monkeypatch):
    _patch_phases(monkeypatch, real_phases)
    cfg = get_phase_config(61)
    assert cfg["phase_id"] == "steady_state"
    assert cfg["phase_end"] is None
    assert cfg["curriculum_lookup_iteration"] == 61
    assert cfg["fraction_limits"]["lichess"] <= 0.08


def test_phase_config_at_40(real_phases, monkeypatch):
    _patch_phases(monkeypatch, real_phases)
    cfg = get_phase_config(40)
    assert cfg["phase_id"] == "steady_state"
    assert cfg["phase_start"] == 35


# --- Forward-compat source slot ----------------------------------------------

def test_lichess_bot_source_code_reserved():
    from beta_chess.data_loader import SOURCE_CODES, SOURCE_CODE_TO_LABEL, _normalize_source
    assert SOURCE_CODES["lichess_bot"] == 8
    assert SOURCE_CODE_TO_LABEL[8] == "lichess_bot"
    assert _normalize_source("lichess_bot") == 8
    # No collision with existing codes.
    codes = list(SOURCE_CODES.values())
    assert len(codes) == len(set(codes))


def test_lichess_bot_weights_resolved():
    from beta_chess.data_loader import _source_weights
    pw, vw, mw = _source_weights("lichess_bot")
    assert pw > 0 and vw > 0 and mw == 0.0