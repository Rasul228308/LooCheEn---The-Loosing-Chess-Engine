"""Observational gradient-finiteness audit (P3B instrumentation, default OFF).

Diagnostic-only. When enabled via ``BETACHESS_GRADIENT_AUDIT=1`` the training
loop records one durable JSONL row per optimizer attempt; it never changes
optimizer behavior, clipping, GradScaler, or settings.json. It exists to
explain the 38/60 non-finite ``grad_norm_mean``/``grad_norm_max`` lifecycle
records observed in the sample40 monitored continuation without assuming the
cause.

Policy on non-finite gradients in THIS pass: log faithfully. The audit does
not coerce, sanitize, skip, or halt. The step-outcome field reports what the
existing optimizer/GradScaler path demonstrably did (parameters changed vs
unchanged between the pre-step snapshot and post-step values); it does not
invent a skip.

Design doc: experiments/sample40_continuation_monitor60/analysis_review/
03_gradient_audit_design/P3B_design.md
"""

from __future__ import annotations

import json
import os
import time


def enabled() -> bool:
    return os.environ.get("BETACHESS_GRADIENT_AUDIT") == "1"


def output_path() -> str:
    return os.environ.get("BETACHESS_GRADIENT_AUDIT_OUT") or "gradient_audit.jsonl"


def scan_named_grads(parameters) -> dict:
    """Scan parameter grads for non-finite values + per-layer finite max |grad|.

    ``parameters`` is an iterable of ``(name, Parameter)`` (use
    ``module.named_parameters()``). Pure torch read; does not mutate grads.
    """
    import torch

    nonfinite_names = []
    nonfinite_total = 0
    per_layer_max_abs = {}
    per_layer_l2 = {}
    per_layer_zero_frac = {}
    per_layer_nonfinite = {}
    total_grad_tensors = 0
    for name, p in parameters:
        g = p.grad
        if g is None:
            continue
        total_grad_tensors += 1
        ag = g.detach().abs()
        finite = torch.isfinite(ag)
        n_nonfinite = int((~finite).sum().item())
        if n_nonfinite:
            nonfinite_total += n_nonfinite
            nonfinite_names.append(name)
        per_layer_nonfinite[name] = n_nonfinite
        per_layer_zero_frac[name] = round(float((ag == 0).float().mean().item()), 8)
        per_layer_l2[name] = round(float(g.detach().float().norm().item()), 8)
        n_finite = int(finite.sum().item())
        if n_finite:
            per_layer_max_abs[name] = float(ag[finite].max().item())
    return {
        "grad_tensors_present": total_grad_tensors,
        "nonfinite_tensor_count": len(nonfinite_names),
        "nonfinite_element_total": nonfinite_total,
        "nonfinite_names": nonfinite_names,
        "per_layer_max_abs_finite": {
            k: round(v, 8) for k, v in per_layer_max_abs.items()
        },
        "per_layer_l2_norm": per_layer_l2,
        "per_layer_zero_frac": per_layer_zero_frac,
        "per_layer_nonfinite_count": per_layer_nonfinite,
    }


def postclip_global_norm(parameters) -> float | None:
    """Global L2 norm of the CURRENT (post-clip) gradients."""
    import torch

    parts = [p.grad.detach().reshape(-1) for p in parameters if p.grad is not None]
    if not parts:
        return None
    return float(torch.cat(parts).norm().item())


def params_all_finite(parameters) -> bool:
    import torch

    flat = torch.cat([p.detach().reshape(-1) for p in parameters])
    return bool(torch.isfinite(flat).all().item())


def params_snapshot(parameters):
    """Detached CPU copies of a small subset (first/last block) for skip detection."""
    items = list(parameters)
    if not items:
        return []
    pick = items[:1] + (items[-1:] if len(items) > 1 else [])
    return [p.detach().to("cpu").clone() for _name, p in pick]


def params_changed(snapshot, parameters) -> bool:
    """True when any snapshot block differs from the live parameter values."""
    import torch

    live = list(parameters)
    if len(snapshot) == 0 or len(live) == 0:
        return False
    idx = [0]
    if len(live) > 1 and len(snapshot) > 1:
        idx.append(len(live) - 1)
    for j in idx:
        name, p = live[j]
        snap = snapshot[min(j, len(snapshot) - 1)]
        if not torch.equal(p.detach().to("cpu"), snap):
            return True
    return False


def append_record(path: str, record: dict) -> None:
    """Append one durable JSONL row (single-process trainer; open/flush per row)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        f.flush()


def build_step_record(
    iteration,
    epoch,
    batch_index,
    optimizer_steps,
    amp_enabled,
    scale_before,
    scale_after,
    unscale_called,
    preclip_total_norm,
    postclip_total_norm,
    grad_scan,
    snapshot,
    parameters,
    loss_finite,
    out_path,
) -> dict:
    """Assemble one audit row; does not write it (caller appends)."""
    named = list(parameters)  # generators must not be consumed twice
    params = [p for _name, p in named]
    changed = params_changed(snapshot, named)
    return {
        "schema": "gradient_audit_v1",
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "iteration": int(iteration),
        "epoch": int(epoch),
        "batch_index": int(batch_index),
        "optimizer_steps": int(optimizer_steps),
        "amp_enabled": bool(amp_enabled),
        "scale_before": (
            round(float(scale_before), 6) if scale_before is not None else None
        ),
        "scale_after": (
            round(float(scale_after), 6) if scale_after is not None else None
        ),
        "unscale_called": bool(unscale_called),
        "preclip_total_norm": (
            round(float(preclip_total_norm), 6)
            if preclip_total_norm is not None
            else None
        ),
        "postclip_total_norm": (
            round(float(postclip_total_norm), 6)
            if postclip_total_norm is not None
            else None
        ),
        "nonfinite_grad_tensors": int(grad_scan.get("nonfinite_tensor_count") or 0),
        "nonfinite_grad_elements": int(grad_scan.get("nonfinite_element_total") or 0),
        "nonfinite_names": list(grad_scan.get("nonfinite_names") or []),
        "per_layer_max_abs_finite": grad_scan.get("per_layer_max_abs_finite") or {},
        "step_outcome": "applied" if changed else "parameters_unchanged",
        "step_applied_inferred": bool(changed),
        "post_step_params_finite": bool(params_all_finite(params)),
        "loss_finite": bool(loss_finite),
        "audit_out": os.path.abspath(out_path).replace("\\", "/"),
    }
