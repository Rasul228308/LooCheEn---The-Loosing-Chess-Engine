#!/usr/bin/env python
"""Architecture/config verification report (read-only).

Answers with evidence: what architecture is actually instantiated for the active
config, and what architecture is actually stored in a checkpoint. Distinguishes:

  - dataclass default   (what code uses if settings.json omits a value)
  - resolved active cfg (settings.json + runtime overrides via load_config)
  - checkpoint arch     (saved ``model_config`` + state-dict shapes)
  - loaded runtime model (param count implied by the checkpoint state dict)

Writes diagnostics/reports/architecture_report.{json,md}. Read-only: never
modifies settings, checkpoints, or production state.

Usage:
  python tools/architecture_report.py [--checkpoint model_data/current_net_b8c128_iter236.pth.tar]
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_CHECKPOINT = os.path.join(
    ROOT, "model_data", "current_net_b8c128_iter236.pth.tar"
)
DEFAULT_OUT = os.path.join(ROOT, "diagnostics", "reports", "architecture_report")

ARCH_FIELDS = (
    "num_residual_blocks",
    "conv_channels",
    "se_channels",
    "policy_channels",
    "value_fc_size",
    "moves_left_fc_size",
    "input_channels",
)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataclass_defaults():
    """Fallback values used when settings.json omits a training key."""
    from config import TrainingSettings

    out = {}
    for f in dataclasses.fields(TrainingSettings):
        if f.default is not dataclasses.MISSING:
            out[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            out[f.name] = f.default_factory()  # type: ignore[misc]
    return out


def active_config_values():
    from config import load_config

    t = load_config().training
    return {k: getattr(t, k) for k in ARCH_FIELDS if hasattr(t, k)}


def param_count_from_shapes(state_dict) -> int:
    return int(sum(v.numel() for v in state_dict.values() if hasattr(v, "numel")))


def state_dict_summary(state_dict) -> dict:
    import re

    blocks = sorted(
        {
            int(m.group(1))
            for k in state_dict
            for m in [re.search(r"res_blocks\.(\d+)\.", k)]
            if m
        }
    )
    first = {}
    for key in list(state_dict)[:6]:
        shape = getattr(state_dict[key], "shape", None)
        first[key] = list(shape) if shape is not None else None
    return {
        "n_tensors": len(state_dict),
        "residual_blocks_seen": len(blocks),
        "first_tensor_shapes": first,
    }


def compare(active: dict, ckpt_cfg: dict) -> dict:
    keys = [k for k in ARCH_FIELDS if k in active or k in ckpt_cfg]
    diffs = {
        k: {"active": active.get(k), "checkpoint": ckpt_cfg.get(k)}
        for k in keys
        if active.get(k) != ckpt_cfg.get(k)
    }
    return {"compatible": not diffs, "differences": diffs}


def build_report(checkpoint_path: str) -> dict:
    import torch

    import encoding

    report = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "git_sha": _git_sha(),
        "dataclass_defaults": dataclass_defaults(),
        "resolved_active_config": active_config_values(),
        "encoding": {
            "input_channels": getattr(encoding, "INPUT_CHANNELS", None),
            "move_representation_size": getattr(
                encoding, "MOVE_REPRESENTATION_SIZE", None
            ),
        },
    }
    if not os.path.exists(checkpoint_path):
        report["checkpoint"] = {"path": checkpoint_path, "status": "MISSING"}
        return report
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    ckpt_cfg = (ck.get("model_config") if isinstance(ck, dict) else None) or {}
    report["checkpoint"] = {
        "path": os.path.abspath(checkpoint_path).replace("\\", "/"),
        "sha256": _sha256(checkpoint_path),
        "size_bytes": os.path.getsize(checkpoint_path),
        "top_level_keys": sorted(ck.keys()) if isinstance(ck, dict) else None,
        "model_config": ckpt_cfg,
        "total_trainable_parameters": param_count_from_shapes(state),
        "state_dict_summary": state_dict_summary(state),
    }
    report["compatibility"] = compare(report["resolved_active_config"], ckpt_cfg)
    return report


def _git_sha():
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def write_report(report: dict, out_base: str) -> None:
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    with open(out_base + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, sort_keys=True, default=str)
    lines = [
        "# Architecture / configuration report",
        "",
        f"- generated: {report['generated_at_utc']}",
        f"- git sha: {report['git_sha']}",
        "",
        "## Resolved active config (settings.json + overrides)",
        "",
    ]
    for k, v in report["resolved_active_config"].items():
        lines.append(f"- {k}: {v}")
    lines += ["", "## Dataclass defaults (fallback only)", ""]
    for k in ARCH_FIELDS:
        if k in report["dataclass_defaults"]:
            lines.append(f"- {k}: {report['dataclass_defaults'][k]}")
    ck = report.get("checkpoint", {})
    lines += [
        "",
        "## Checkpoint",
        "",
        f"- path: {ck.get('path')}",
        f"- sha256: {ck.get('sha256')}",
        f"- size: {ck.get('size_bytes')} bytes",
        f"- total parameters: {ck.get('total_trainable_parameters')}",
        f"- model_config: {json.dumps(ck.get('model_config'), sort_keys=True)}",
    ]
    comp = report.get("compatibility")
    if comp:
        lines += ["", "## Compatibility", "", f"- compatible: {comp['compatible']}"]
        for k, d in comp.get("differences", {}).items():
            lines.append(f"- {k}: active={d['active']} checkpoint={d['checkpoint']}")
    with open(out_base + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    report = build_report(args.checkpoint)
    write_report(report, args.out)
    ck = report.get("checkpoint", {})
    print(f"[architecture] active={report['resolved_active_config']}")
    print(
        f"[architecture] checkpoint params={ck.get('total_trainable_parameters')} "
        f"compatible={report.get('compatibility', {}).get('compatible')}"
    )
    print(f"[architecture] wrote {args.out}.json/.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
