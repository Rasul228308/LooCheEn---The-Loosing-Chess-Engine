"""BetaChess curriculum learning — phase-based data source scheduling."""

from config import load_config


def _get_curriculum_globals():
    """Lazy-load curriculum config from cached config."""
    d = load_config().data
    return d.curriculum_enabled, d.curriculum_phases, d.source_fraction_limits, d.lichess_exhausted_floor


def _build_fraction_limits_dict(d):
    return {
        "lichess": d.max_lichess_fraction,
        "book": d.max_book_fraction,
        "solved": d.max_solved_fraction,
        "stockfish": d.max_stockfish_fraction,
        "legacy": d.max_legacy_fraction,
        "opening_book": d.max_opening_book_fraction,
    }


def get_curriculum_fraction_limits(iteration, lichess_exhausted=False):
    CURRICULUM_ENABLED, CURRICULUM_PHASES, SOURCE_FRACTION_LIMITS, LICHESS_EXHAUSTED_FLOOR = _get_curriculum_globals()
    if not CURRICULUM_ENABLED or not CURRICULUM_PHASES:
        return SOURCE_FRACTION_LIMITS

    iteration = int(iteration)
    for phase in CURRICULUM_PHASES:
        start = int(phase.get("start_iter", 0))
        end = int(phase.get("end_iter", 999999))
        if start <= iteration < end:
            limits = {
                "lichess": float(phase.get("max_lichess", SOURCE_FRACTION_LIMITS.get("lichess", 0.2))),
                "book": float(phase.get("max_book", SOURCE_FRACTION_LIMITS.get("book", 0.1))),
                "solved": float(phase.get("max_solved", SOURCE_FRACTION_LIMITS.get("solved", 0.1))),
                "stockfish": float(phase.get("max_stockfish", SOURCE_FRACTION_LIMITS.get("stockfish", 0.5))),
                "legacy": float(phase.get("max_legacy", SOURCE_FRACTION_LIMITS.get("legacy", 0.3))),
                "opening_book": float(phase.get("max_opening_book", SOURCE_FRACTION_LIMITS.get("opening_book", 0.05))),
            }
            if "lichess_decay_per_iter" in phase:
                decay = float(phase["lichess_decay_per_iter"])
                limits["lichess"] = max(0.0, limits["lichess"] - decay * (iteration - start))
            if "stockfish_decay_per_iter" in phase:
                decay = float(phase["stockfish_decay_per_iter"])
                limits["stockfish"] = max(0.0, limits["stockfish"] - decay * (iteration - start))
            if lichess_exhausted and limits["lichess"] > LICHESS_EXHAUSTED_FLOOR:
                limits["lichess"] = LICHESS_EXHAUSTED_FLOOR
                print(f"[Curriculum] iter {iteration}: lichess exhausted, floor={LICHESS_EXHAUSTED_FLOOR}")
            print(f"[Curriculum] iter {iteration} phase {start}-{end}: limits={limits}")
            return limits

    return SOURCE_FRACTION_LIMITS


def _find_curriculum_phase(iteration):
    CURRICULUM_ENABLED, CURRICULUM_PHASES, _, _ = _get_curriculum_globals()
    if not CURRICULUM_ENABLED or not CURRICULUM_PHASES:
        return None
    iteration = int(iteration)
    for phase in CURRICULUM_PHASES:
        start = int(phase.get("start_iter", 0))
        end = int(phase.get("end_iter", 999999))
        if start <= iteration < end:
            return phase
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


def get_phase_sf_config(iteration):
    phase = _find_curriculum_phase(iteration)
    if phase is None:
        return {}
    cfg = {}
    cfg["_phase_start"] = int(phase.get("start_iter", 0))
    if "stockfish_initial_games" in phase:
        cfg["initial_games"] = int(phase["stockfish_initial_games"])
    if "stockfish_decay_rate" in phase:
        cfg["decay_rate"] = float(phase["stockfish_decay_rate"])
    if "lichess_equiv" in phase:
        cfg["lichess_equiv"] = int(phase["lichess_equiv"])
    return cfg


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
        "sf_config": get_phase_sf_config(iteration),
        "lichess_shards": get_phase_lichess_shards(iteration),
    }
    phase = _find_curriculum_phase(iteration)
    if phase:
        config["phase_start"] = int(phase.get("start_iter", 0))
        config["phase_end"] = int(phase.get("end_iter", 999999))
    return config
