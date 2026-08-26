"""Activation/weight/gradient diagnostics for ChessNet.

Used by both the live training instrumentation (diagnostics.log_activations)
and the static activation_analysis.py script. All functions are read-only
with respect to model weights.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn as nn

_EPS = 1e-12


def activation_stats(act: torch.Tensor) -> dict:
    """Per-activation-tensor metrics: mean/std, dead %, participation ratio.

    dead_pct is the fraction of scalar activations that are exactly zero.
    participation_ratio = (sum(s_i))**2 / sum(s_i**2) over the singular values
    of the centered B x F activation matrix; ~1 means a collapsed/overutilized
    representation, large means a high-dimensional one.
    """
    flat = act.detach().float()
    dead_pct = 100.0 * float((flat == 0).float().mean())
    x = flat.reshape(flat.size(0), -1)
    x = x - x.mean(dim=0, keepdim=True)
    try:
        # Cap SVD rows: a full 2048-row activation matrix per layer is costly.
        if x.size(0) > 256:
            idx = torch.linspace(0, x.size(0) - 1, 256).long()
            x_svd = x.index_select(0, idx)
        else:
            x_svd = x
        s = torch.linalg.svdvals(x_svd)
        participation_ratio = float((s.sum() ** 2) / (s.square().sum() + _EPS))
    except Exception:
        participation_ratio = float("nan")
    return {
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "dead_pct": dead_pct,
        "participation_ratio": participation_ratio,
        "shape": list(flat.shape),
    }


def weight_norm(module: nn.Module) -> float:
    """L2 norm of a module's weight tensor (0.0 when the module has none)."""
    w = getattr(module, "weight", None)
    return float(w.detach().float().norm().item()) if w is not None else 0.0


def grad_norm(module: nn.Module) -> float:
    """L2 norm of a module's gradient (0.0 when no gradient exists)."""
    w = getattr(module, "weight", None)
    if w is None or w.grad is None:
        return 0.0
    return float(w.grad.detach().float().norm().item())


def dead_filters(net: nn.Module, threshold: float = 1e-6) -> dict:
    """Per-conv2d fraction of filters whose weight L2 norm is ~0."""
    out = {}
    for name, mod in net.named_modules():
        if isinstance(mod, nn.Conv2d):
            w = mod.weight.detach().float()
            norms = w.view(w.size(0), -1).norm(dim=1)
            out[name] = 100.0 * float((norms < threshold).float().mean())
    return out


def param_norms(net: nn.Module) -> dict:
    """Per-module weight L2 norms, keyed by module path."""
    return {name: weight_norm(mod) for name, mod in net.named_modules() if getattr(mod, "weight", None) is not None}


def register_activation_hooks(net: nn.Module):
    """Attach forward hooks capturing every conv/linear/bn activation.

    Returns (handles, store) where store[name] is the latest activation.
    """
    store: dict[str, torch.Tensor] = {}

    def _make(name: str):
        def _hook(_mod, _inp, out):
            store[name] = out

        return _hook

    handles = []
    for name, mod in net.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            handles.append(mod.register_forward_hook(_make(name)))
    return handles, store


def sample_layer_stats(net: nn.Module, states: torch.Tensor, device) -> dict:
    """Run one eval-mode forward on `states` and return per-layer activation stats."""
    net = net.eval()
    hooks, store = register_activation_hooks(net)
    with torch.no_grad():
        net(states.to(device))
    stats = {name: activation_stats(act) for name, act in store.items()}
    for h in hooks:
        h.remove()
    net.train()
    return stats


def grads_by_layer(net: nn.Module, states: torch.Tensor, device) -> dict:
    """Backward one batch and return per-module weight gradient L2 norms.

    Loss is a plain summed MSE on value + policy so gradients are well-defined
    regardless of the configured loss weights.
    """
    net = net.train()
    net.zero_grad()
    policy_pred, value_pred, moves_left_pred = net(states.to(device))
    loss = policy_pred.square().mean() + value_pred.square().mean() + moves_left_pred.square().mean()
    loss.backward()
    norms = {name: grad_norm(mod) for name, mod in net.named_modules() if getattr(mod, "weight", None) is not None}
    net.zero_grad()
    return norms


def _pairwise_sim_stats(sim, threshold, top_k):
    """Duplicate/redundant-pair stats from a pairwise cosine matrix."""
    n = sim.size(0)
    if n < 2:
        return {
            "n_channels": n,
            "duplicate_pairs": 0,
            "dup_pct": 0.0,
            "max_sim": float(sim.max().item()) if n else float("nan"),
            "top_pairs": [],
        }
    iu = torch.triu_indices(n, n, offset=1)
    vals = sim[iu[0], iu[1]]
    dup_mask = vals > threshold
    n_pairs = int(vals.numel())
    n_dup = int(dup_mask.sum())
    k = min(top_k, n_pairs)
    top_vals, top_idx = torch.topk(vals, k)
    top_pairs = [
        [int(iu[0][j].item()), int(iu[1][j].item()), round(float(top_vals[j].item()), 4)]
        for j in range(k)
    ]
    return {
        "n_channels": n,
        "duplicate_pairs": n_dup,
        "dup_pct": round(100.0 * n_dup / max(1, n_pairs), 2),
        "max_sim": round(float(vals.max().item()), 4),
        "top_pairs": top_pairs,
    }


def filter_cosine_similarity(net: nn.Module, threshold: float = 0.95, top_k: int = 5) -> dict:
    """Per-conv2d layer: pairwise filter weight cosine similarity.

    Flags near-duplicate filters (sim > ``threshold``) with counts and the
    top most-similar pairs — the "duplicate neuron" detector.
    """
    out = {}
    for name, mod in net.named_modules():
        if isinstance(mod, nn.Conv2d):
            w = mod.weight.detach().float().view(mod.weight.size(0), -1)
            norms = w.norm(dim=1).clamp_min(_EPS)
            sim = (w / norms[:, None]) @ (w / norms[:, None]).T
            out[name] = _pairwise_sim_stats(sim, threshold, top_k)
    return out


def _per_channel_grads(net: nn.Module, states: torch.Tensor, device):
    """Backward one batch; return per-conv2d per-channel gradient vectors."""
    net = net.train()
    net.zero_grad()
    policy_pred, value_pred, moves_left_pred = net(states.to(device))
    loss = policy_pred.square().mean() + value_pred.square().mean() + moves_left_pred.square().mean()
    loss.backward()
    grads = {}
    for name, mod in net.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.weight.grad is not None:
            grads[name] = mod.weight.grad.detach().float().view(mod.weight.size(0), -1)
    net.zero_grad()
    return grads


def channel_grad_similarity(
    net: nn.Module, states: torch.Tensor, device, threshold: float = 0.95, top_k: int = 5
) -> dict:
    """Per-conv2d layer: per-channel gradient cosine across a batch.

    Channels whose gradients are near-parallel get pushed together every
    step ("lockstep" / redundant channels). Flags pairs with sim > threshold.
    """
    out = {}
    for name, g in _per_channel_grads(net, states, device).items():
        norms = g.norm(dim=1).clamp_min(_EPS)
        sim = (g / norms[:, None]) @ (g / norms[:, None]).T
        out[name] = _pairwise_sim_stats(sim, threshold, top_k)
    return out


def channel_grad_degeneracy(net: nn.Module, states: torch.Tensor, device) -> dict:
    """Per-conv2d layer: gradient degeneracy — dying vs redundant channels.

    ``zero_norm_channels`` = channels with ~zero gradient norm (dying);
    ``max_pairwise_corr`` near 1.0 = a fully-correlated (redundant) set.
    """
    out = {}
    for name, g in _per_channel_grads(net, states, device).items():
        norms = g.norm(dim=1)
        norm_mean = float(norms.mean().item())
        norm_min = float(norms.min().item())
        zero_n = int((norms < 1e-8).sum().item())
        if g.size(0) >= 2:
            g_n = g / norms.clamp_min(_EPS)[:, None]
            corr = (g_n @ g_n.T).abs().fill_diagonal_(0.0)
            max_corr = float(corr.max().item())
        else:
            max_corr = float("nan")
        out[name] = {
            "n_channels": int(g.size(0)),
            "zero_norm_channels": zero_n,
            "grad_norm_mean": round(norm_mean, 6),
            "grad_norm_min": round(norm_min, 6),
            "max_pairwise_corr": round(max_corr, 4),
        }
    return out


def write_activation_jsonl(path: str, iteration: int, epoch: int, step: int, stats: dict) -> None:
    """Append one epoch's layer stats to an activations.jsonl file."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    row = {"iteration": iteration, "epoch": epoch, "step": step, "layers": stats}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
