#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md; local values are explicit constants/CLI defaults.
"""Legal-masked policy CE and source-normalized contract loss.

The current ChessNet returns probabilities, not logits.  This wrapper uses
probability-conditioned CE: renormalize the model's probability mass over the
legal actions, then take -log(p_target / p_legal_mass).  When p=softmax(logits),
this equals CE over logits restricted to the legal set, without feeding
probabilities into a logits API.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent / "out" / "actual_loss.json"


def masked_policy_ce_from_probs(probs: torch.Tensor, target: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    if probs.ndim != 2 or legal.shape != probs.shape:
        raise ValueError("probs and legal must be [B, A]")
    if not torch.all(legal.sum(dim=1) > 0):
        raise ValueError("row has no legal action")
    if not torch.all(legal.gather(1, target.view(-1, 1)).bool()):
        raise ValueError("target is illegal")
    legal_mass = (probs * legal).sum(dim=1).clamp_min(1e-12)
    target_p = probs.gather(1, target.view(-1, 1)).squeeze(1)
    if torch.any(target_p <= 0):
        raise ValueError("target probability is zero; use logits for numerical stability")
    return -(target_p / legal_mass).log()


def wdl_target_from_stm(wdl_stm: torch.Tensor) -> torch.Tensor:
    """Map +1/0/-1 from side-to-move to class [win, draw, loss]."""
    v = wdl_stm.view(-1)
    cls = torch.ones(len(v), dtype=torch.long, device=v.device)
    cls[v > 0] = 0
    cls[v < 0] = 2
    return F.one_hot(cls, num_classes=3)


def contract_loss(
    policy_probs, target_move, legal_mask, value_logits, wdl_stm,
    human_mask, oracle_mask, policy_weight, human_value_weight,
    lambda_h=0.035, lambda_o=0.10,
):
    mp = human_mask & (policy_weight > 0)
    mh = human_mask
    mo = oracle_mask
    np_ = mp.sum().clamp_min(1)
    nh = mh.sum().clamp_min(1)
    no = mo.sum().clamp_min(1)
    pce = torch.zeros(policy_probs.shape[0], device=policy_probs.device)
    if bool(mp.any()):
        pce[mp] = masked_policy_ce_from_probs(policy_probs[mp], target_move[mp], legal_mask[mp])
    vce = F.cross_entropy(value_logits, wdl_target_from_stm(wdl_stm).float(), reduction="none")
    policy = 1.5 * (pce * policy_weight * mp).sum() / np_
    human_value = 0.5 * lambda_h * (vce * human_value_weight * mh).sum() / nh
    oracle_value = 0.5 * lambda_o * (vce * mo).sum() / no
    total = policy + human_value + oracle_value
    return total, {"policy": float(policy.detach()), "human_value": float(human_value.detach()), "oracle_value": float(oracle_value.detach()), "denominators": {"policy": int(np_), "human_value": int(nh), "oracle_value": int(no)}}


def main():
    torch.manual_seed(0)
    # 4 rows, 8 actions, legal subsets.
    logits = torch.randn(4, 8, requires_grad=True)
    probs = torch.softmax(logits, dim=1)
    target = torch.tensor([0, 1, 2, 3])
    legal = torch.zeros(4, 8, dtype=torch.bool)
    for i, allowed in enumerate([[0, 1], [1, 2], [2, 3], [3, 0]]):
        legal[i, allowed] = True
    got = masked_policy_ce_from_probs(probs, target, legal)
    rows = []
    for i, allowed in enumerate(legal):
        allowed_idx = allowed.nonzero().flatten()
        local = (allowed_idx == target[i]).nonzero().flatten()[0]
        rows.append(F.cross_entropy(logits[i, allowed_idx].unsqueeze(0), local.unsqueeze(0)))
    expected = torch.stack(rows)
    assert torch.allclose(got, expected, atol=1e-6), (got, expected)

    # Forced move: one legal action -> zero CE.
    forced = torch.tensor([[0.2, 0.8]])
    forced_legal = torch.tensor([[False, True]])
    assert float(masked_policy_ce_from_probs(forced, torch.tensor([1]), forced_legal)) < 1e-12
    # Illegal target and zero legal mass fail closed.
    try:
        masked_policy_ce_from_probs(probs, target, torch.zeros_like(legal))
        raise AssertionError("zero legal mass accepted")
    except ValueError:
        pass
    try:
        bad = target.clone(); bad[0] = 7
        masked_policy_ce_from_probs(probs, bad, legal)
        raise AssertionError("illegal target accepted")
    except ValueError:
        pass

    # WDL order/sign.
    t = wdl_target_from_stm(torch.tensor([1, 0, -1]))
    assert t.tolist() == [[1,0,0],[0,1,0],[0,0,1]], t

    # Human value suppression: policy gradient unchanged, value gradient rises.
    value_logits = torch.randn(4, 3, requires_grad=True)
    wdl = torch.tensor([1.0, -1.0, 1.0, -1.0])
    human = torch.tensor([True, True, False, False])
    oracle = ~human
    pw = torch.tensor([1.0, 1.0, 0.0, 0.0])
    hv = torch.ones(4)
    grads = {}
    for lam in (0.0, 0.02, 0.035, 0.05):
        logits.grad = None; value_logits.grad = None
        loss, parts = contract_loss(torch.softmax(logits, 1), target, legal, value_logits, wdl, human, oracle, pw, hv, lam, 0.10)
        loss.backward()
        grads[str(lam)] = {"policy_grad": float(logits.grad.norm()), "value_grad": float(value_logits.grad.norm()), "parts": parts}
    assert abs(grads["0.0"]["policy_grad"] - grads["0.05"]["policy_grad"]) < 1e-6
    assert grads["0.0"]["value_grad"] < grads["0.02"]["value_grad"] < grads["0.035"]["value_grad"] < grads["0.05"]["value_grad"]

    # Oracle rows have no policy target and must not enter policy CE.
    oracle_target = target.clone()
    oracle_target[2] = 7  # illegal, but oracle policy weight is zero
    oracle_legal = legal.clone()
    oracle_legal[2] = False
    loss, parts = contract_loss(
        torch.softmax(logits, 1), oracle_target, oracle_legal, value_logits, wdl,
        human, oracle, pw, hv, 0.035, 0.10,
    )
    assert parts["denominators"]["policy"] == 2
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Adding oracle rows does not change the source-normalized policy term.
    l1 = contract_loss(torch.softmax(logits[:2], 1), target[:2], legal[:2], value_logits[:2], wdl[:2], human[:2], oracle[:2], pw[:2], hv[:2], 0.035, 0.10)[1]["policy"]
    l2 = contract_loss(torch.softmax(logits, 1), target, legal, value_logits, wdl, human, oracle, pw, hv, 0.035, 0.10)[1]["policy"]
    assert abs(l1 - l2) < 1e-6

    report = {
        "status": "PASS",
        "policy_loss": "probability-conditioned legal-masked CE; renormalizes legal mass",
        "wdl_order": ["win", "draw", "loss"],
        "wdl_stm_mapping": {"white_to_move_win": 0, "draw": 1, "black_to_move_loss": 2},
        "forced_move_ce_zero": True,
        "illegal_target_rejected": True,
        "zero_legal_mass_rejected": True,
        "policy_independent_of_lambda_h": True,
        "human_value_gradient_monotone": True,
        "oracle_policy_zero_by_mask": True,
        "denominators": {"policy_active_rows": 2, "human_value_active_rows": 2, "oracle_value_active_rows": 2},
        "gradients": grads,
        "integration_note": "Current ChessNet returns softmax probabilities. This wrapper is compatible without changing search/checkpoint output; a logits-returning forward would be numerically stronger but requires a coordinated architecture/search change.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
