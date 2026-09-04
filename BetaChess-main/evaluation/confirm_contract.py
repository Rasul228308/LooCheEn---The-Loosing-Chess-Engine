#!/usr/bin/env python
"""Pre-registered Phase-3 confirmation contract (position-sampling A/B).

The parameters live in ``settings.json`` ``evaluation.confirm_*`` and are frozen
BEFORE the confirmation replicate runs. This module is the single reader that
maps them onto the declared one-sided non-inferiority test on the final direct
match (``sample40_final`` vs ``control_final``):

    H0: candidate Elo advantage  <= -margin_elo
    H1: candidate Elo advantage  >  -margin_elo

``abfull`` did NOT use this rule — it is a retrospective_descriptive record. The
contract applies prospectively to ``position_sampling_confirm_*`` only.
"""

import dataclasses


@dataclasses.dataclass(frozen=True)
class ConfirmContract:
    """Immutable Phase-3 decision contract resolved from configuration."""

    margin_elo: float
    alpha: float  # one-sided type-I error
    beta: float   # type-II error
    max_games: int
    declared_h0: str
    declared_h1: str

    @property
    def max_pairs(self) -> int:
        return max(1, int(self.max_games) // 2)


def load_confirm_contract(cfg=None) -> ConfirmContract:
    """Resolve the frozen contract from config (settings.json mirror)."""
    from config import load_config

    e = (cfg if cfg is not None else load_config()).evaluation
    return ConfirmContract(
        margin_elo=float(e.confirm_margin_elo),
        alpha=float(e.confirm_alpha),
        beta=float(e.confirm_beta),
        max_games=int(e.confirm_max_games),
        declared_h0=(f"candidate_elo_advantage <= {-float(e.confirm_margin_elo):.1f} "
                     f"(margin_elo={float(e.confirm_margin_elo):.1f})"),
        declared_h1=f"candidate_elo_advantage > {-float(e.confirm_margin_elo):.1f}",
    )
