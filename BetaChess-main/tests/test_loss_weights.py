"""VALUE_V4W S1c: oracle policy masking never NaNs, zero policy gradient."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from beta_chess.loss import ChessLoss  # noqa: E402


def _csr(rows):
    indices, probs, ptr = [], [], [0]
    for row in rows:
        for index, prob in row:
            indices.append(index)
            probs.append(prob)
        ptr.append(len(indices))
    return (
        torch.tensor(indices, dtype=torch.long),
        torch.tensor(probs, dtype=torch.float32),
        torch.tensor(ptr, dtype=torch.long),
    )


def test_mixed_batch_finite_loss_with_empty_oracle_targets():
    torch.manual_seed(0)
    n = 8
    logits = torch.randn(n, 4672, requires_grad=True)
    log_probs = torch.log_softmax(logits, dim=1)
    value_pred = torch.softmax(torch.randn(n, 3, requires_grad=True), dim=1)
    target_value = torch.tensor([1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 1.0, -1.0])
    # Rows 0-3 are oracle (no policy target); rows 4-7 are human.
    rows = [[(0, 1.0)], [(1, 1.0)], [], [], [(2, 1.0)], [(3, 1.0)], [(4, 1.0)], [(5, 1.0)]]
    target_policy = _csr(rows)
    policy_weight = torch.tensor([0, 0, 0, 0, 0.25, 0.25, 0.25, 0.25])
    value_weight = torch.tensor([3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0])
    loss, policy_part, value_part, _ml = ChessLoss()(
        target_value,
        value_pred,
        target_policy,
        log_probs,
        policy_weight,
        value_weight,
        return_parts=True,
    )
    loss.backward()
    assert bool(torch.isfinite(loss))
    assert bool(torch.isfinite(policy_part))
    assert float(policy_part.detach()) > 0.0  # human rows still learn policy


def test_oracle_only_batch_has_exactly_zero_policy_gradient():
    torch.manual_seed(1)
    n = 4
    logits = torch.randn(n, 4672, requires_grad=True)
    log_probs = torch.log_softmax(logits, dim=1)
    value_pred = torch.softmax(torch.randn(n, 3, requires_grad=True), dim=1)
    target_value = torch.tensor([1.0, -1.0, 1.0, -1.0])
    target_policy = _csr([[] for _ in range(n)])
    loss = ChessLoss()(
        target_value,
        value_pred,
        target_policy,
        log_probs,
        torch.zeros(n),
        torch.full((n,), 3.0),
    )
    loss.backward()
    assert bool(torch.isfinite(loss))
    # Zero weight prunes the policy branch: no gradient (== exactly zero).
    assert logits.grad is None or float(logits.grad.abs().max()) == 0.0
