"""Per-row origin provenance (behavior-neutral, default-off).

Records *where* each training row came from so realized minibatch composition and
loss can be attributed by source and by self-play generation age:

    origin_kind       int8   SELFPLAY / EXTERNAL / BOOK / SOLVED / UNKNOWN_LEGACY
    origin_iteration  int32  self-play: generation iteration; others: sentinel

``replay_age`` is NEVER stored; it is derived at consumption time as
``current_training_iteration - origin_iteration`` for self-play rows only.

This module is intentionally dependency-light (no numpy/torch import at module
scope) so the loader/board/sampler can use it on hot paths. All tracking is
gated by :func:`enabled`; with tracking disabled the existing data path and the
existing 10-field batch tuple are unchanged apart from a constant branch.
"""

from __future__ import annotations

# origin_kind codes
ORIGIN_SELFPLAY = 0
ORIGIN_EXTERNAL = 1
ORIGIN_BOOK = 2
ORIGIN_SOLVED = 3
ORIGIN_UNKNOWN_LEGACY = 4

ORIGIN_KIND_NAMES = {
    ORIGIN_SELFPLAY: "selfplay",
    ORIGIN_EXTERNAL: "external",
    ORIGIN_BOOK: "book",
    ORIGIN_SOLVED: "solved",
    ORIGIN_UNKNOWN_LEGACY: "unknown_legacy",
}

# origin_iteration sentinels (int32-safe)
EXTERNAL_SENTINEL = -1
UNKNOWN_SENTINEL = -2

# Source codes from beta_chess.data_loader.SOURCE_CODES (kept in sync there).
_SOURCE_SELFPLAY = 0
_SOURCE_LICHESS = 1
_SOURCE_BOOK = 2
_SOURCE_SOLVED = 3
_SOURCE_LEGACY = 4
_SOURCE_OPENING_BOOK = 5
_SOURCE_HUMAN = 6
_SOURCE_UNKNOWN = 7
_SOURCE_LICHESS_BOT = 8

# Datasets index is iteration-local reuse identity only; it is not a persistent
# cross-iteration row id and is documented as such.

_ENABLED = False


def enabled() -> bool:
    return _ENABLED


def set_enabled(flag: bool) -> None:
    global _ENABLED
    _ENABLED = bool(flag)


def kind_from_source_code(code: int) -> int:
    """Map a loader source code to an origin_kind."""
    code = int(code)
    if code == _SOURCE_SELFPLAY:
        return ORIGIN_SELFPLAY
    if code in (_SOURCE_BOOK, _SOURCE_OPENING_BOOK):
        return ORIGIN_BOOK
    if code == _SOURCE_SOLVED:
        return ORIGIN_SOLVED
    if code in (_SOURCE_LEGACY, _SOURCE_UNKNOWN):
        return ORIGIN_UNKNOWN_LEGACY
    if code in (_SOURCE_LICHESS, _SOURCE_HUMAN, _SOURCE_LICHESS_BOT):
        return ORIGIN_EXTERNAL
    return ORIGIN_UNKNOWN_LEGACY


def default_iteration_for_kind(kind: int) -> int:
    k = int(kind)
    if k == ORIGIN_SELFPLAY:
        return 0
    if k == ORIGIN_EXTERNAL:
        return EXTERNAL_SENTINEL
    return UNKNOWN_SENTINEL


def is_selfplay(kind: int) -> bool:
    return int(kind) == ORIGIN_SELFPLAY


def replay_age(current_iteration: int, kind: int, origin_iteration: int):
    """Derive age in iterations for a self-play row, else None.

    Never returns a synthetic age for external/book/solved/unknown rows.
    """
    if not is_selfplay(kind):
        return None
    if int(origin_iteration) < 0:
        return None
    return int(current_iteration) - int(origin_iteration)


AGE_BUCKETS = ("newest", "age_1", "age_2", "age_3", "age_4_plus", "external", "unknown")


def age_bucket(age, kind: int) -> str:
    """Bucket a derived age (or a non-selfplay kind) into the schema buckets."""
    if not is_selfplay(kind):
        return "external" if int(kind) == ORIGIN_EXTERNAL else "unknown"
    if age is None:
        return "unknown"
    age = int(age)
    if age <= 0:
        return "newest"
    if age == 1:
        return "age_1"
    if age == 2:
        return "age_2"
    if age == 3:
        return "age_3"
    return "age_4_plus"


# Dedup survivor rule identifiers (provenance_resolution codes).
RESOLUTION_SINGLETON = 0
RESOLUTION_FRESHEST_SELFPLAY = 1
RESOLUTION_SOURCE_PRIORITY = 2
RESOLUTION_STABLE_TIEBREAK = 3

DEDUP_RULE_LEGACY_FIRST = "legacy_first"  # current behavior (default)
DEDUP_RULE_FRESHEST_SELFPLAY = "freshest_selfplay"

# Aggregate dedup collision counters (only populated when enabled).
_DEDUP_STATS = {
    "duplicate_rows_removed": 0,
    "collisions_multi_origin_iteration": 0,
    "legacy_survivor_not_freshest": 0,
}


def note_dedup(removed: int, multi_origin: int, legacy_not_freshest: int) -> None:
    if not _ENABLED:
        return
    _DEDUP_STATS["duplicate_rows_removed"] += int(removed)
    _DEDUP_STATS["collisions_multi_origin_iteration"] += int(multi_origin)
    _DEDUP_STATS["legacy_survivor_not_freshest"] += int(legacy_not_freshest)


def dedup_stats() -> dict:
    return dict(_DEDUP_STATS)


def reset_dedup_stats() -> None:
    for k in _DEDUP_STATS:
        _DEDUP_STATS[k] = 0
