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
    """Sparse policy cross-entropy: -(Σ π(a) lp(a)) over the target support.

    ``target_policy`` is the CSR triple (indices (Σk,) int64, probs (Σk,) f32,
    row_ptr (B+1,) int64). ``policy_pred`` is the policy head's log-probabilities
    (log_softmax over 4672), so this is a direct gather -(Σ π lp) with no clamp
    and no log: the gradient is the bounded softmax-onehot and the CE is exact
    for near-zero targets (no 18.42 clamp floor). The dense path computes the
    same objective over the full (B, 4672) matrix; entries with π = 0 contribute
    exactly 0. Rows with k = 0 contribute 0.
    """
    indices, probs, row_ptr = target_policy
    batch = len(policy_pred)
    k = row_ptr[1:] - row_ptr[:-1]
    row_ce = torch.zeros(batch, device=policy_pred.device, dtype=policy_pred.dtype)
    if int(k.sum()) == 0:
        return row_ce
    row_ids = torch.repeat_interleave(torch.arange(batch, device=row_ptr.device), k)
    flat_idx = row_ids * MOVE_REPRESENTATION_SIZE + indices
    gathered = policy_pred.reshape(-1)[flat_idx]
    return row_ce.index_add_(0, row_ids, -(gathered * probs))


def _legal_log_partition(policy_pred, legal_indices, legal_row_ptr):
    """Per-row log of the legal-action probability mass (CSR).

    ``policy_pred`` is the policy head's log-probabilities (log_softmax over
    4672 actions). The legal-masked CE renormalizes over the legal set, so the
    correction term is ``log(Σ_legal p)`` = logsumexp of the legal log-probs.
    Because log_softmax outputs are all <= 0, ``lp.exp()`` cannot overflow and
    underflow only drops negligible mass, so the direct sum is stable.
    ``legal_indices`` (Σm,) and ``legal_row_ptr`` (B+1,) describe each row's
    legal set. Rows with an empty set contribute 0 (plain CE). Returns (B,).
    """
    batch = len(policy_pred)
    lengths = legal_row_ptr[1:] - legal_row_ptr[:-1]
    out = torch.zeros(batch, device=policy_pred.device, dtype=policy_pred.dtype)
    if int(lengths.sum()) == 0:
        return out
    flat = policy_pred.reshape(-1)
    row_ids = torch.repeat_interleave(torch.arange(batch, device=legal_row_ptr.device), lengths)
    p_legal = flat[row_ids * MOVE_REPRESENTATION_SIZE + legal_indices].exp()
    sums = out.index_add_(0, row_ids, p_legal)
    return torch.where(lengths > 0, sums.clamp_min(1e-8).log(), out)


def legal_masked_policy_ce(target_policy, policy_pred, legal_indices, legal_row_ptr):
    """Legal-masked policy CE: -log(p(played)/Σ_legal p).

    = -log p(played) + log Σ_legal p. Rows whose legal set is empty contribute
    only the plain sparse CE (no renormalization), which keeps self-play/legacy
    dense-target rows unchanged.
    """
    base = sparse_policy_ce(target_policy, policy_pred)
    return base + _legal_log_partition(policy_pred, legal_indices, legal_row_ptr)


def _legal_masked_logp(policy_logp, legal_indices, legal_row_ptr):
    """Dense legal-masked log-softmax rebuilt from head log-probabilities.

    Illegal entries get a large negative sentinel; legal entries are
    renormalised by the legal-set log-partition. Rows with an empty legal
    set stay at the sentinel (callers mask them out).
    """
    policy_logp = policy_logp.float()
    batch = policy_logp.shape[0]
    lengths = legal_row_ptr[1:] - legal_row_ptr[:-1]
    out = torch.full_like(policy_logp, -1e9)
    if int(lengths.sum()) == 0:
        return out
    row_ids = torch.repeat_interleave(
        torch.arange(batch, device=legal_row_ptr.device), lengths
    )
    flat = policy_logp.reshape(-1)
    vals = flat[row_ids * MOVE_REPRESENTATION_SIZE + legal_indices]
    sums = torch.zeros(batch, device=policy_logp.device, dtype=policy_logp.dtype)
    sums = sums.index_add_(0, row_ids, vals.exp())
    log_z = torch.where(
        lengths > 0,
        sums.clamp_min(1e-8).log(),
        torch.zeros_like(sums),
    )
    out[row_ids, legal_indices] = vals - log_z[row_ids]
    return out


def legal_masked_kl(student_logp, teacher_logp, legal_indices, legal_row_ptr,
                    row_mask=None):
    """KL(teacher || student) over each row's legal action set.

    Both inputs are policy-head log-probabilities. Each side is renormalised
    over the legal set before the KL sum, so illegal logits cannot contribute.
    ``row_mask`` (bool, (B,)) zeroes rows that carry no teacher target
    (e.g. non-oracle rows).
    """
    student = _legal_masked_logp(student_logp, legal_indices, legal_row_ptr)
    teacher = _legal_masked_logp(teacher_logp, legal_indices, legal_row_ptr)
    p = teacher.exp()
    kl = (p * (teacher - student)).sum(dim=1)
    if row_mask is not None:
        row_mask = row_mask.to(device=kl.device, dtype=kl.dtype)
        kl = kl * row_mask
    return kl


def dense_policy_ce(target_policy, policy_pred):
    """Dense policy cross-entropy (compat path for tests/standalone use).

    ``policy_pred`` is log-probabilities, so this is a direct -(π·lp) sum.
    """
    return -(target_policy.float() * policy_pred).sum(dim=1)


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
        legal_indices=None,
        legal_row_ptr=None,
        legal_masked=False,
        legal_mass_lambda=0.0,
    ):
        POLICY_LOSS_WEIGHT, VALUE_LOSS_WEIGHT, _, MOVES_LEFT_LOSS_WEIGHT = _get_loss_defaults()

        value_pred = value_pred.clamp_min(1e-8)

        # Policy targets are a CSR sparse triple on the train path; a dense
        # (B, 4672) tensor is accepted for direct/test calls.
        if isinstance(target_policy, (tuple, list)):
            policy_error = sparse_policy_ce(target_policy, policy_pred)
            if legal_masked and legal_indices is not None and legal_row_ptr is not None:
                policy_error = legal_masked_policy_ce(
                    target_policy, policy_pred, legal_indices, legal_row_ptr
                )
                # Legal-masked CE has exactly zero gradient on illegal logits
                # (-log p_played and +log Z cancel), so illegal mass is
                # unconstrained and drifts downward under the trunk/BN update.
                # This auxiliary term -lambda * log(sum_legal p) adds back
                # +lambda * p_illegal gradient on illegal logits. lambda = 1
                # recovers plain CE's illegal-mass pressure; lambda = 0 is the
                # prior (unconstrained) behaviour. Registered as a proposed
                # number, not approved.
                if legal_mass_lambda:
                    policy_error = policy_error - legal_mass_lambda * _legal_log_partition(
                        policy_pred, legal_indices, legal_row_ptr
                    )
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
