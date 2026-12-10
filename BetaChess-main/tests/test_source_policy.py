"""Narrow source gate for VALUE_V4W S1b."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from beta_chess.data_loader import SOURCE_CODES  # noqa: E402
from beta_chess.source_policy import (  # noqa: E402
    assert_no_forbidden_sources,
    resolve_forbidden_sources,
)


def test_book_and_solved_always_forbidden():
    for allow_oracle in (False, True):
        names = resolve_forbidden_sources(allow_oracle=allow_oracle)
        assert "book" in names
        assert "solved" in names
    assert "oracle" not in resolve_forbidden_sources(allow_oracle=True)
    assert "oracle" in resolve_forbidden_sources(allow_oracle=False)


def test_pool_with_book_or_solved_raises_even_when_oracle_allowed():
    allowed = resolve_forbidden_sources(allow_oracle=True)
    for bad in ("book", "solved"):
        with pytest.raises(RuntimeError, match="forbidden sources present"):
            assert_no_forbidden_sources(
                [SOURCE_CODES["human"], SOURCE_CODES[bad]], allowed
            )


def test_oracle_only_unforbidden_when_asked():
    oracle_row = [SOURCE_CODES["human"], SOURCE_CODES["oracle"]]
    with pytest.raises(RuntimeError):
        assert_no_forbidden_sources(
            oracle_row, resolve_forbidden_sources(allow_oracle=False)
        )
    assert_no_forbidden_sources(
        oracle_row, resolve_forbidden_sources(allow_oracle=True)
    )
