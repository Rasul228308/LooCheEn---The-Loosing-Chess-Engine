"""Source gating for human-run pools (VALUE_V4W S1b).

The oracle (id 9) override is deliberately narrow: enabling it removes ONLY
``oracle`` from the forbidden set. ``book`` (id 2) and ``solved`` (id 3) stay
forbidden in every configuration; an accidental book/solved row fails closed.

The helpers are pure so the gate can be unit-tested without a trainer run.
"""
from __future__ import annotations

from beta_chess.data_loader import SOURCE_CODES

ALWAYS_FORBIDDEN = ("book", "solved")
OPTIONAL_FORBIDDEN = ("oracle",)


def resolve_forbidden_sources(*, allow_oracle: bool = False) -> tuple[str, ...]:
    """Forbidden source labels for one run.

    ``allow_oracle`` is the *only* switch; it never un-forbids book/solved.
    """
    if allow_oracle:
        return ALWAYS_FORBIDDEN
    return ALWAYS_FORBIDDEN + OPTIONAL_FORBIDDEN


def source_code_set(names) -> set[int]:
    """Map source labels to codes; unknown labels map to -1."""
    return {int(SOURCE_CODES.get(str(name), -1)) for name in names}


def forbidden_codes(present_sources, forbidden_names) -> list[int]:
    """Sorted source codes present in ``present_sources`` that are forbidden."""
    forbidden = source_code_set(forbidden_names)
    return sorted({int(code) for code in present_sources if int(code) in forbidden})


def assert_no_forbidden_sources(present_sources, forbidden_names) -> None:
    """Raise ``RuntimeError`` if a disallowed source is present (fail closed)."""
    bad = forbidden_codes(present_sources, forbidden_names)
    if bad:
        raise RuntimeError(f"forbidden sources present: {bad}")
