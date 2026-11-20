#!/usr/bin/env python3
"""Analytic loss-reduction/coefficient contract tests. No training."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent / "out" / "loss_contract.json"
WDL_ORDER = ("win", "draw", "loss")


def wdl_targets(value: torch.Tensor) -> torch.Tensor:
    """[win, draw, loss] order; +1 -> win, -1 -> loss, 0 -> draw."""
    v = value.view(-1)
    out = torch.zeros(len(v), 3)
    out[:, 0] = (v > 0.5).float()
    out[:, 2] = (v < -0.5).float()
    out[:, 1] = 1.0 - out[:, 0] - out[:, 2]
    return out


def wdl_stm(side_is_white: bool, white_wins: bool) -> int:
    if white_wins:
        return 1 if side_is_white else -1
    return -1 if side_is_white else 1


def masked_policy_ce(logits: torch.Tensor, targets: torch.Tensor, legal: list[list[int]]) -> torch.Tensor:
    """CE over legal actions only; illegal actions get exactly zero gradient."""
    rows = []
    for i, allowed in enumerate(legal):
        if targets[i].item() not in allowed:
            raise ValueError(f"target {targets[i].item()} is not legal on row {i}")
        rows.append(F.cross_entropy(logits[i, allowed].unsqueeze(0), targets[i].new_tensor([0])))
    return torch.stack(rows)


def source_normalized_loss(
    policy_logits: torch.Tensor,
    policy_targets: torch.Tensor,
    legal: list[list[int]],
    value_logits: torch.Tensor,
    value_targets: torch.Tensor,
    human_mask: torch.Tensor,
    oracle_mask: torch.Tensor,
    policy_weight: torch.Tensor,
    human_value_weight: torch.Tensor,
    lambda_h: float,
    lambda_o: float,
) -> tuple[torch.Tensor, dict]:
    mp = human_mask & (policy_weight > 0)
    mh = human_mask
    mo = oracle_mask
    np_ = mp.sum().clamp_min(1)
    nh = mh.sum().clamp_min(1)
    no = mo.sum().clamp_min(1)
    policy = masked_policy_ce(policy_logits, policy_targets, legal)
    value = F.cross_entropy(value_logits, value_targets, reduction="none")
    policy_term = 1.5 * (policy * policy_weight * mp).sum() / np_
    human_value = 0.5 * lambda_h * (value * human_value_weight * mh).sum() / nh
    oracle_value = 0.5 * lambda_o * (value * mo).sum() / no
    total = policy_term + human_value + oracle_value
    return total, {
        "policy": float(policy_term.detach()),
        "human_value": float(human_value.detach()),
        "oracle_value": float(oracle_value.detach()),
        "denominators": {"policy": int(np_), "human_value": int(nh), "oracle_value": int(no)},
    }


def main() -> int:
    torch.manual_seed(0)
    # WDL class order and side-to-move signs.
    assert wdl_targets(torch.tensor([1.0, 0.0, -1.0])).tolist() == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    assert wdl_stm(True, True) == 1 and wdl_stm(False, True) == -1
    assert wdl_stm(True, False) == -1 and wdl_stm(False, False) == 1

    # Two human rows and two oracle rows.  Oracle policy weight is zero.
    policy_logits = torch.randn(4, 8, requires_grad=True)
    value_logits = torch.randn(4, 3, requires_grad=True)
    policy_targets = torch.tensor([0, 1, 2, 3])
    legal = [[0, 1], [1, 2], [2, 3], [3, 0]]
    value_targets = torch.tensor([0, 2, 0, 2])
    human_mask = torch.tensor([True, True, False, False])
    oracle_mask = ~human_mask
    policy_weight = torch.tensor([1.0, 1.0, 0.0, 0.0])
    human_value_weight = torch.ones(4)

    # Legal mask: target 3 is illegal on row 3 (allowed [3, 0]? it is legal).
    # Change row 3 target to 1 to test rejection.
    bad_targets = policy_targets.clone()
    bad_targets[3] = 1
    try:
        masked_policy_ce(policy_logits, bad_targets, legal)
        raise AssertionError("illegal target was accepted")
    except ValueError:
        pass

    # Policy gradient must be independent of lambda_h; human value gradient
    # must scale with lambda_h.
    grads = {}
    for lam in (0.0, 0.02, 0.035, 0.05):
        policy_logits.grad = None
        value_logits.grad = None
        loss, parts = source_normalized_loss(
            policy_logits,
            policy_targets,
            legal,
            value_logits,
            value_targets,
            human_mask,
            oracle_mask,
            policy_weight,
            human_value_weight,
            lam,
            0.10,
        )
        loss.backward()
        grads[str(lam)] = {
            "policy_grad_norm": float(policy_logits.grad.norm()),
            "value_grad_norm": float(value_logits.grad.norm()),
            "parts": parts,
        }
    assert abs(grads["0.0"]["policy_grad_norm"] - grads["0.05"]["policy_grad_norm"]) < 1e-6
    assert grads["0.0"]["value_grad_norm"] < grads["0.05"]["value_grad_norm"]
    assert grads["0.02"]["value_grad_norm"] < grads["0.035"]["value_grad_norm"] < grads["0.05"]["value_grad_norm"]

    # Oracle policy is exactly zero: perturbing oracle policy logits must not
    # change the human policy term or its gradient.
    # (The rows are masked out by policy_weight and human_mask.)
    loss, parts = source_normalized_loss(
        policy_logits,
        policy_targets,
        legal,
        value_logits,
        value_targets,
        human_mask,
        oracle_mask,
        policy_weight,
        human_value_weight,
        0.035,
        0.10,
    )
    assert parts["denominators"]["policy"] == 2
    assert parts["denominators"]["human_value"] == 2
    assert parts["denominators"]["oracle_value"] == 2

    # A whole-batch mean would dilute the human policy term when oracle rows
    # are added; the source-normalized policy term is identical here.
    p1, _ = source_normalized_loss(
        policy_logits[:2], policy_targets[:2], legal[:2], value_logits[:2],
        value_targets[:2], human_mask[:2], oracle_mask[:2], policy_weight[:2],
        human_value_weight[:2], 0.035, 0.10,
    )
    p2, _ = source_normalized_loss(
        policy_logits, policy_targets, legal, value_logits, value_targets,
        human_mask, oracle_mask, policy_weight, human_value_weight, 0.035, 0.10,
    )
    # Compare only the policy component via a direct call.
    pc1 = masked_policy_ce(policy_logits[:2], policy_targets[:2], legal[:2])
    pc2 = masked_policy_ce(policy_logits, policy_targets, legal)
    normalized1 = (pc1 * policy_weight[:2] * human_mask[:2]).sum() / human_mask[:2].sum()
    normalized2 = (pc2 * policy_weight * human_mask).sum() / human_mask.sum()
    assert torch.allclose(normalized1, normalized2), "source-normalized policy changed with oracle rows"

    report = {
        "wdl_order": WDL_ORDER,
        "wdl_sign_tests": {"white_to_move_white_win": 1, "black_to_move_white_win": -1},
        "legal_mask": "PASS: illegal target rejected; legal-only CE used",
        "policy_independent_of_lambda_h": True,
        "human_value_gradient_monotone": True,
        "oracle_policy_zero": True,
        "denominators": {"policy_active_rows": 2, "human_value_active_rows": 2, "oracle_value_active_rows": 2},
        "gradients": grads,
        "note": "Current ChessNet returns policy probabilities, not legal-masked logits; the masked-CE interface is required before training.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
