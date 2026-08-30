"""BetaChess curriculum learning — phase-based data source scheduling."""

from config import load_config


class CurriculumCoverageError(RuntimeError):
    """Raised when an iteration at/after curriculum start matches no phase.

    This is a hard error by design: silently falling back to global
    SOURCE_FRACTION_LIMITS caused the iter-61 replay-composition
    discontinuity (lichess fraction 0.08 -> 0.50, unique rows 85k -> 184k).
    """


def _phase_covers(phase, iteration):
    """Open-ended phase support: end_iter may be null (= steady state)."""
    start = int(phase.get("start_iter", 0))
    end = phase.get("end_iter", None)
    if start <= iteration and (end is None or iteration < int(end)):
        return True
    return False


def _get_curriculum_globals():
    """Lazy-load curriculum config from cached config."""
    d = load_config().data
    limits = {
        "lichess": d.max_lichess_fraction,
        "book": d.max_book_fraction,
        "solved": d.max_solved_fraction,
        "legacy": d.max_legacy_fraction,
        "opening_book": d.max_opening_book_fraction,
    }
    return d.curriculum_enabled, d.curriculum_phases, limits, d.lichess_exhausted_floor


def get_curriculum_fraction_limits(iteration, lichess_exhausted=False):
    (
        CURRICULUM_ENABLED,
        CURRICULUM_PHASES,
        SOURCE_FRACTION_LIMITS,
        LICHESS_EXHAUSTED_FLOOR,
    ) = _get_curriculum_globals()
    if not CURRICULUM_ENABLED or not CURRICULUM_PHASES:
        return SOURCE_FRACTION_LIMITS

    iteration = int(iteration)
    for phase in CURRICULUM_PHASES:
        if _phase_covers(phase, iteration):
            start = int(phase.get("start_iter", 0))
            end = phase.get("end_iter", None)
            limits = {
                "lichess": float(phase.get("max_lichess", SOURCE_FRACTION_LIMITS.get("lichess", 0.2))),
                "book": float(phase.get("max_book", SOURCE_FRACTION_LIMITS.get("book", 0.1))),
                "solved": float(phase.get("max_solved", SOURCE_FRACTION_LIMITS.get("solved", 0.1))),
                "legacy": float(phase.get("max_legacy", SOURCE_FRACTION_LIMITS.get("legacy", 0.3))),
                "opening_book": float(
                    phase.get(
                        "max_opening_book",
                        SOURCE_FRACTION_LIMITS.get("opening_book", 0.05),
                    )
                ),
            }
            if "lichess_decay_per_iter" in phase:
                decay = float(phase["lichess_decay_per_iter"])
                limits["lichess"] = max(0.0, limits["lichess"] - decay * (iteration - start))
            min_lichess = load_config().data.min_lichess_fraction
            limits["lichess"] = max(limits["lichess"], float(min_lichess))
            if lichess_exhausted and limits["lichess"] > LICHESS_EXHAUSTED_FLOOR:
                limits["lichess"] = LICHESS_EXHAUSTED_FLOOR
                print(f"[Curriculum] iter {iteration}: lichess exhausted, floor={LICHESS_EXHAUSTED_FLOOR}")
            if end is None:
                print(f"[Curriculum] iter {iteration} phase {start}-steady: limits={limits}")
            else:
                print(f"[Curriculum] iter {iteration} phase {start}-{end}: limits={limits}")
            return limits

    # HARD INVARIANT: after the curriculum begins, an unmatched iteration is a
    # bug, not a fallback. Global limits apply only before the first phase.
    first_start = min(int(p.get("start_iter", 0)) for p in CURRICULUM_PHASES)
    if iteration >= first_start:
        raise CurriculumCoverageError(
            f"No curriculum phase covers iteration {iteration} "
            f"(curriculum starts at {first_start}). Fix settings.json "
            f"curriculum_phases — do not fall back to global limits."
        )
    return SOURCE_FRACTION_LIMITS


def _find_curriculum_phase(iteration):
    CURRICULUM_ENABLED, CURRICULUM_PHASES, _, _ = _get_curriculum_globals()
    if not CURRICULUM_ENABLED or not CURRICULUM_PHASES:
        return None
    iteration = int(iteration)
    for phase in CURRICULUM_PHASES:
        if _phase_covers(phase, iteration):
            return phase
    first_start = min(int(p.get("start_iter", 0)) for p in CURRICULUM_PHASES)
    if iteration >= first_start:
        raise CurriculumCoverageError(
            f"No curriculum phase covers iteration {iteration} "
            f"(curriculum starts at {first_start})."
        )
    return None


def get_phase_source_weights(iteration):
    phase = _find_curriculum_phase(iteration)
    if phase is None:
        return None
    override = phase.get("source_weights")
    if not override:
        return None
    result = {}
    for src, vals in override.items():
        if isinstance(vals, (list, tuple)) and len(vals) >= 3:
            result[src] = (float(vals[0]), float(vals[1]), float(vals[2]))
        elif isinstance(vals, dict):
            result[src] = (
                float(vals.get("policy", 1.0)),
                float(vals.get("value", 1.0)),
                float(vals.get("moves_left", 0.0)),
            )
    return result if result else None


def get_phase_batch_quotas(iteration):
    phase = _find_curriculum_phase(iteration)
    if phase is None:
        return None
    return phase.get("batch_quotas")


def get_phase_lichess_shards(iteration):
    phase = _find_curriculum_phase(iteration)
    if phase is None:
        return None
    return phase.get("lichess_shards_per_iter")


def get_phase_config(iteration):
    config = {
        "fraction_limits": get_curriculum_fraction_limits(iteration),
        "source_weights": get_phase_source_weights(iteration),
        "batch_quotas": get_phase_batch_quotas(iteration),
        "lichess_shards": get_phase_lichess_shards(iteration),
    }
    phase = _find_curriculum_phase(iteration)
    if phase:
        config["phase_id"] = phase.get("id", f"phase_start_{int(phase.get('start_iter', 0))}")
        config["phase_start"] = int(phase.get("start_iter", 0))
        config["phase_end"] = phase.get("end_iter", None)  # None = open-ended steady state
        config["curriculum_lookup_iteration"] = int(iteration)
    return config
