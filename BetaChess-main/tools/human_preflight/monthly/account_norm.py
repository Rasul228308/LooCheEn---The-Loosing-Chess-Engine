#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md.
"""Normalize Lichess account names for case-insensitive matching.

Lichess usernames are case-insensitive. PGN files keep the display spelling
while API metadata stores canonical lower-case IDs, so every account set and
account lookup must use one normalization rule. New builds casefold by
default; ``legacy_exact=True`` reproduces the historical exact-case behavior
for audit and hash-regression tests only.
"""
from __future__ import annotations


def normalize_account(name, *, legacy_exact: bool = False) -> str:
    """Return the comparison key for one Lichess account name."""
    text = '' if name is None else str(name)
    return text if legacy_exact else text.casefold()


def normalize_accounts(names, *, legacy_exact: bool = False) -> set[str]:
    """Return a set of comparison keys for an iterable of account names."""
    return {normalize_account(name, legacy_exact=legacy_exact) for name in names}


def account_in(name, normalized: set[str], *, legacy_exact: bool = False) -> bool:
    """Test one account name against an already normalized set."""
    return normalize_account(name, legacy_exact=legacy_exact) in normalized
