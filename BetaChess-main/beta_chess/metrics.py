"""Shared policy metrics over the stored CSR legal masks.

Definition (not a tunable number):

- ``legal_count`` is the number of legal actions in the stored legal mask.
- A row is **forced** when ``legal_count <= 1``.
- ``top-k`` only counts a row when ``legal_count > k``.

The model policy head returns log-probabilities, so every function here
consumes log-probabilities directly.  Nothing in this module touches the
training loss.
"""

from __future__ import annotations

import numpy as np
import torch

FORCED_MAX_LEGAL = 1

LEGAL_BUCKETS = (
    ("2", 2, 2),
    ("3-4", 3, 4),
    ("5-8", 5, 8),
    ("9+", 9, None),
)


def legal_count(legal_row_ptr):
    """Per-row legal-action count from a stored CSR legal mask."""
    if isinstance(legal_row_ptr, torch.Tensor):
        return (legal_row_ptr[1:] - legal_row_ptr[:-1]).clamp_min(0).to(torch.long)
    ptr = np.asarray(legal_row_ptr)
    return np.diff(ptr).astype(np.int64, copy=False)


def decision_mask(legal_row_ptr):
    """Rows where a policy decision exists (``legal_count > 1``)."""
    return legal_count(legal_row_ptr) > FORCED_MAX_LEGAL


def topk_eligible_mask(legal_row_ptr, k):
    """Rows where top-k is informative (``legal_count > k``)."""
    return legal_count(legal_row_ptr) > int(k)


def legal_bucket_mask(legal_counts, lo, hi):
    """Mask for one legal-count bucket (``hi=None`` means open-ended)."""
    counts = np.asarray(legal_counts)
    if hi is None:
        return counts >= int(lo)
    return (counts >= int(lo)) & (counts <= int(hi))


def random_baseline_topk(legal_counts, k):
    """Uniform-random accuracy of top-k over the legal set."""
    counts = np.asarray(legal_counts)
    eligible = counts > int(k)
    if not eligible.any():
        return None
    return float(np.mean(np.minimum(int(k), counts[eligible]) / counts[eligible]))


@torch.no_grad()
def policy_row_metrics(logp, played, legal_indices, legal_row_ptr, ks=(1, 5)):
    """Per-row legal-normalised policy metrics from log-probabilities.

    ``logp`` is ``(B, A)`` log-probabilities, ``played`` the played action
    index per row, and ``legal_indices``/``legal_row_ptr`` the CSR legal mask.
    Returns NumPy arrays: legal_count, ce_masked, rank, legal_mass, and
    ``top{k}_hit`` for each k.  Top-k hits already apply the
    ``legal_count > k`` rule.
    """
    if not isinstance(logp, torch.Tensor):
        logp = torch.as_tensor(logp)
    device = logp.device
    batch = int(logp.shape[0])
    if batch == 0:
        empty = np.zeros(0, dtype=np.int64)
        out = {
            "legal_count": empty,
            "ce_masked": np.zeros(0, dtype=np.float32),
            "rank": empty,
            "legal_mass": np.zeros(0, dtype=np.float32),
        }
        for k in ks:
            out[f"top{k}_hit"] = np.zeros(0, dtype=bool)
        return out

    counts = legal_count(legal_row_ptr)
    if not isinstance(counts, torch.Tensor):
        counts = torch.as_tensor(counts, device=device, dtype=torch.long)
    else:
        counts = counts.to(device)
    ptr = torch.as_tensor(legal_row_ptr, device=device, dtype=torch.long)
    indices = torch.as_tensor(legal_indices, device=device, dtype=torch.long)
    played_t = torch.as_tensor(played, device=device, dtype=torch.long).reshape(-1)
    n_legal = int(ptr[-1].item())
    indices = indices[:n_legal]

    row_ids = torch.repeat_interleave(torch.arange(batch, device=device), counts)
    flat = logp.reshape(-1)
    legal_lp = flat[row_ids * logp.shape[1] + indices] if row_ids.numel() else flat[:0]

    neg_inf = torch.full((batch,), float("-inf"), device=device, dtype=logp.dtype)
    if row_ids.numel():
        seg_max = neg_inf.scatter_reduce(0, row_ids, legal_lp, reduce="amax", include_self=False)
        seg_sum = torch.zeros(batch, device=device, dtype=logp.dtype).index_add_(
            0, row_ids, torch.exp(legal_lp - seg_max[row_ids])
        )
        logz = seg_max + torch.log(seg_sum.clamp_min(1e-30))
    else:
        logz = torch.zeros(batch, device=device, dtype=logp.dtype)

    valid = counts > 0
    logz = torch.where(valid, logz, torch.zeros_like(logz))
    played_lp = flat[torch.arange(batch, device=device) * logp.shape[1] + played_t]
    ce = -(played_lp - logz)
    ce = torch.where(valid, ce, torch.full_like(ce, float("nan")))

    rank = torch.ones(batch, device=device, dtype=torch.long)
    if row_ids.numel():
        worse = (legal_lp > played_lp[row_ids]).to(torch.long)
        rank = rank.index_add_(0, row_ids, worse)

    out = {
        "legal_count": counts.cpu().numpy(),
        "ce_masked": ce.cpu().numpy(),
        "rank": rank.cpu().numpy(),
        "legal_mass": torch.where(valid, torch.exp(logz), torch.zeros_like(logz)).cpu().numpy(),
    }
    for k in ks:
        eligible = counts > int(k)
        out[f"top{k}_hit"] = ((rank <= int(k)) & eligible).cpu().numpy()
    return out


def aggregate_policy_rows(row_metrics, mask):
    """Aggregate per-row metrics for one stratum.

    All-rows fields keep forced rows (legacy continuity); decision-only fields
    exclude them and apply the ``legal_count > k`` rule for top-k.
    """
    mask = np.asarray(mask, dtype=bool)
    counts = np.asarray(row_metrics["legal_count"])
    ce = np.asarray(row_metrics["ce_masked"], dtype=np.float64)
    rank = np.asarray(row_metrics["rank"])
    legal_mass = np.asarray(row_metrics["legal_mass"], dtype=np.float64)

    n = int(mask.sum())
    decision = mask & (counts > 1)
    top5 = mask & (counts > 5)
    n_dec = int(decision.sum())
    n_top5 = int(top5.sum())
    out = {
        "n_rows": n,
        "n_decision": n_dec,
        "n_top5_eligible": n_top5,
        "policy_ce_all_rows": _mean(ce[mask]),
        "policy_ce_decision": _mean(ce[decision]),
        "top1_all_rows": _mean(rank[mask] <= 1),
        "top5_all_rows": _mean(rank[mask] <= 5),
        "top1_decision": _mean(rank[decision] <= 1),
        "top5_decision": _mean(rank[top5] <= 5),
        "random_top1_decision": _mean(1.0 / counts[decision]) if n_dec else None,
        "random_top5_decision": _mean(5.0 / counts[top5]) if n_top5 else None,
        "legal_mass_mean": _mean(legal_mass[mask]),
    }
    return out


def _mean(values):
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()) if values.size else None
