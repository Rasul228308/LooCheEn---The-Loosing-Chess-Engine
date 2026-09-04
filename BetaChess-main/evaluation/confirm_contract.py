#!/usr/bin/env python
"""Pre-registered Phase-3 confirmation contract (position-sampling A/B).

Parameters live under ``settings.json experiments.position_sampling_confirmation``
and are parsed ONLY by explicit ``--confirm`` paths (``confirm_preflight``,
``--confirm prepare``, confirm eval). Ordinary pipeline startup and shadow SPRT
never read or validate this block, so a malformed contract cannot break a normal
run. Frozen BEFORE the confirmation replicate; ``abfull`` did NOT use this rule
(retrospective descriptive only).

One-sided non-inferiority on the final direct match (``sample40_final`` vs
``control_final``), point hypotheses for the sequential LLR:
    H0: candidate advantage = -margin_elo
    H1: candidate advantage = 0 Elo        (acceptance => support for non-inferiority at the margin)
Analysis unit: one complete color-swapped pair; split pairs are retained in the
likelihood (nine-cell agreement-mixture, see evaluation.pair_confirm).
"""

import dataclasses


@dataclasses.dataclass(frozen=True)
class ConfirmContract:
    """Immutable Phase-3 decision contract resolved from confirmation config."""

    margin_elo: float
    alpha: float  # one-sided type-I error
    beta: float   # type-II error
    max_games: int
    max_pairs: int
    draw_probability: float
    agreement_rho: float
    protocol: str
    reads: int
    evaluation_temperature: float
    temperature_plies: int
    post_bridge_selection: str
    declared_h0: str
    declared_h1: str
    protocol_name: str = "opening_bridge_paired_v1"

    def assert_budget_linked(self) -> None:
        """max_games = 4000 iff max_pairs = 2000 (2 games per complete pair)."""
        if not (
            int(self.max_pairs) == max(1, int(self.max_games) // 2)
            and int(self.max_games) == 2 * int(self.max_pairs)
        ):
            raise ValueError(
                f"confirmation budget must satisfy max_games == 2*max_pairs "
                f"(got max_games={self.max_games}, max_pairs={self.max_pairs})"
            )


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def load_confirm_contract(cfg=None) -> ConfirmContract:
    """Resolve + validate the confirmation contract (fail closed).

    Reachable only from explicit --confirm invocations. Raises ValueError when
    the namespaced block is absent, malformed, missing calibrated nuisance
    values (d/rho), or the budget/protocol assertions fail.
    """
    from config import load_config

    c = (cfg if cfg is not None else load_config())
    conf = c.experiments.position_sampling_confirmation if c.experiments else None
    if conf is None:
        raise ValueError(
            "experiments.position_sampling_confirmation block missing — "
            "confirmation contract required for --confirm mode"
        )
    _require(conf.protocol == "opening_bridge_paired_v1", f"unknown confirmation protocol {conf.protocol!r}")
    _require(conf.post_bridge_selection == "deterministic_argmax", "post-bridge selection must be deterministic_argmax")
    _require(conf.margin_elo > 0, "margin_elo must be > 0")
    _require(0 < conf.alpha < 1 and 0 < conf.beta < 1, "alpha/beta must be in (0,1)")
    _require(int(conf.max_games) > 0 and int(conf.max_pairs) > 0, "max_games/max_pairs must be positive")
    _require(int(conf.max_games) == 2 * int(conf.max_pairs), "max_games must equal 2*max_pairs")
    _require(conf.reads > 0, "reads must be > 0")
    _require(0 <= conf.evaluation_temperature <= 1, "evaluation_temperature must be in [0,1]")
    _require(int(conf.temperature_plies) >= 0, "temperature_plies must be >= 0")
    if conf.draw_probability is None or conf.agreement_rho is None:
        raise ValueError(
            "confirmation contract requires independently calibrated draw_probability and agreement_rho "
            "(run tools/confirm_preflight.py calibration first) — refusing to run uncalibrated"
        )
    _require(0 < conf.draw_probability < 1, "draw_probability must be in (0,1)")
    _require(0 <= conf.agreement_rho <= 1, "agreement_rho must be in [0,1]")
    return ConfirmContract(
        margin_elo=float(conf.margin_elo),
        alpha=float(conf.alpha),
        beta=float(conf.beta),
        max_games=int(conf.max_games),
        max_pairs=int(conf.max_pairs),
        draw_probability=float(conf.draw_probability),
        agreement_rho=float(conf.agreement_rho),
        protocol=conf.protocol,
        reads=int(conf.reads),
        evaluation_temperature=float(conf.evaluation_temperature),
        temperature_plies=int(conf.temperature_plies),
        post_bridge_selection=conf.post_bridge_selection,
        declared_h0=f"candidate advantage = -{float(conf.margin_elo):.1f} Elo (point hypothesis)",
        declared_h1="candidate advantage = 0.0 Elo (point hypothesis; acceptance supports non-inferiority "
                    f"at the {-float(conf.margin_elo):.1f}-Elo margin)",
    )
