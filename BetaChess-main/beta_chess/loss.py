"""BetaChess loss functions — WDL value head + policy cross-entropy + moves-left."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from encoding import MOVE_REPRESENTATION_SIZE


def scalar_value_to_wdl(value):
    value = value.view(-1)
    target = torch.empty((value.shape[0], 3), device=value.device, dtype=torch.float32)
    target[:, 0] = (value > 0.5).float()
    target[:, 2] = (value < -0.5).float()
    target[:, 1] = 1.0 - target[:, 0] - target[:, 2]
    return target


def wdl_to_q(value_output):
    if value_output.ndim == 1:
        value_output = value_output.view(1, -1)
    if value_output.shape[-1] == 3:
        return value_output[..., 0] - value_output[..., 2]
    return value_output.view(-1)


def _get_loss_defaults():
    """Lazy-load loss weights from the cached config."""
    from config import load_config

    t = load_config().training
    return (t.policy_loss_weight, t.value_loss_weight, t.q_loss_weight, t.moves_left_loss_weight)


def get_q_loss_weight(iteration):
    _, _, Q_LOSS_WEIGHT, _ = _get_loss_defaults()
    if iteration <= 3:
        return min(0.1, Q_LOSS_WEIGHT)
    elif iteration <= 8:
        return min(0.25, Q_LOSS_WEIGHT)
    elif iteration <= 15:
        return min(0.4, Q_LOSS_WEIGHT)
    else:
        return Q_LOSS_WEIGHT


def sparse_policy_ce(target_policy, policy_pred):
    """Sparse policy cross-entropy: -(Σ π(a) log p(a)) over the target support.

    ``target_policy`` is the CSR triple (indices (Σk,) int64, probs (Σk,) f32,
    row_ptr (B+1,) int64). The dense path computes the same objective over the
    full (B, 4672) matrix; entries with π = 0 contribute exactly 0, so this is
    mathematically identical and numerically equal within floating-point
    summation order (~1e-6). The gather happens BEFORE the log, so no full
    N x 4672 log tensor is allocated per step. Rows with k = 0 contribute 0.
    """
    indices, probs, row_ptr = target_policy
    batch = len(policy_pred)
    k = row_ptr[1:] - row_ptr[:-1]
    row_ce = torch.zeros(batch, device=policy_pred.device, dtype=policy_pred.dtype)
    if int(k.sum()) == 0:
        return row_ce
    row_ids = torch.repeat_interleave(torch.arange(batch, device=row_ptr.device), k)
    flat_idx = row_ids * MOVE_REPRESENTATION_SIZE + indices
    gathered = policy_pred.reshape(-1)[flat_idx].clamp_min(1e-8).log()
    return row_ce.index_add_(0, row_ids, -(gathered * probs))


def dense_policy_ce(target_policy, policy_pred):
    """Dense policy cross-entropy (compat path for tests/standalone use)."""
    return -(target_policy.float() * policy_pred.clamp_min(1e-8).log()).sum(dim=1)


class ChessLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        target_value,
        value_pred,
        target_policy,
        policy_pred,
        policy_weight=None,
        value_weight=None,
        target_moves_left=None,
        moves_left_pred=None,
        moves_left_weight=None,
        return_parts=False,
        return_per_example=False,
    ):
        POLICY_LOSS_WEIGHT, VALUE_LOSS_WEIGHT, _, MOVES_LEFT_LOSS_WEIGHT = _get_loss_defaults()

        value_pred = value_pred.clamp_min(1e-8)

        # Policy targets are a CSR sparse triple on the train path; a dense
        # (B, 4672) tensor is accepted for direct/test calls.
        if isinstance(target_policy, (tuple, list)):
            policy_error = sparse_policy_ce(target_policy, policy_pred)
        else:
            policy_error = dense_policy_ce(target_policy, policy_pred)
        target_wdl = scalar_value_to_wdl(target_value.float())
        value_error = -(target_wdl * value_pred.log()).sum(dim=1)
        policy_weight = torch.ones_like(policy_error) if policy_weight is None else policy_weight.float().view(-1)
        value_weight = torch.ones_like(value_error) if value_weight is None else value_weight.float().view(-1)

        policy_component = POLICY_LOSS_WEIGHT * policy_weight * policy_error
        value_component = VALUE_LOSS_WEIGHT * value_weight * value_error

        moves_left_component = torch.zeros_like(policy_error)
        if target_moves_left is not None and moves_left_pred is not None:
            valid = ~torch.isnan(target_moves_left)
            if valid.any():
                ml_error = F.smooth_l1_loss(
                    moves_left_pred.view(-1)[valid],
                    target_moves_left.view(-1)[valid],
                    reduction="none",
                )
                w = (
                    moves_left_weight.float().view(-1)
                    if moves_left_weight is not None
                    else torch.ones_like(policy_error)
                )
                moves_left_component[valid] = MOVES_LEFT_LOSS_WEIGHT * w[valid] * ml_error

        total_error = (policy_component + value_component + moves_left_component).mean()
        if return_parts:
            parts = (
                total_error,
                policy_component.mean(),
                value_component.mean(),
                moves_left_component.mean(),
            )
            if return_per_example:
                # Detached per-example components for diagnostics only. The
                # returned scalar parts (and total_error, hence backprop) are
                # unchanged; these tensors never carry grad.
                per_example = {
                    "total": (policy_component + value_component + moves_left_component).detach(),
                    "policy": policy_component.detach(),
                    "value": value_component.detach(),
                    "moves_left": moves_left_component.detach(),
                }
                return (*parts, per_example)
            return parts
        return total_error
