"""BetaChess loss functions — WDL value head + policy cross-entropy + moves-left."""

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    ):
        POLICY_LOSS_WEIGHT, VALUE_LOSS_WEIGHT, _, MOVES_LEFT_LOSS_WEIGHT = _get_loss_defaults()

        policy_pred = policy_pred.clamp_min(1e-8)
        value_pred = value_pred.clamp_min(1e-8)

        policy_error = -(target_policy.float() * policy_pred.log()).sum(dim=1)
        target_wdl = scalar_value_to_wdl(target_value.float())
        value_error = -(target_wdl * value_pred.log()).sum(dim=1)
        policy_weight = torch.ones_like(policy_error) if policy_weight is None else policy_weight.float().view(-1)
        value_weight = torch.ones_like(value_error) if value_weight is None else value_weight.float().view(-1)

        policy_component = POLICY_LOSS_WEIGHT * policy_weight * policy_error
        value_component = VALUE_LOSS_WEIGHT * value_weight * value_error

        if target_moves_left is not None and moves_left_pred is not None:
            valid = ~torch.isnan(target_moves_left)
            if valid.any():
                ml_error = F.smooth_l1_loss(
                    moves_left_pred.view(-1)[valid],
                    target_moves_left.view(-1)[valid],
                    reduction="none",
                )
                if moves_left_weight is None:
                    moves_left_weight = torch.ones_like(ml_error)
                else:
                    moves_left_weight = moves_left_weight.float().view(-1)[valid]
                moves_left_component = MOVES_LEFT_LOSS_WEIGHT * moves_left_weight * ml_error
            else:
                moves_left_component = torch.zeros(1, device=value_pred.device)
        else:
            moves_left_component = torch.zeros(1, device=value_pred.device)

        total_error = (policy_component + value_component + moves_left_component).mean()
        if return_parts:
            return (
                total_error,
                policy_component.mean(),
                value_component.mean(),
                moves_left_component.mean(),
            )
        return total_error
