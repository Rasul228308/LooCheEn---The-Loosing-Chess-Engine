#!/usr/bin/env python
"""Replay / data-exposure measurement (read-only).

Quantifies what the loader actually exposed per iteration: replay rows loaded,
external rows, dedup efficiency, source mix, observed self-play selection, and a
coarse replay-window proxy. Per-row replay AGE is NOT recorded by the loader and
is reported UNAVAILABLE (requires loader instrumentation) rather than estimated.

Usage:
  python tools/replay_data_report.py --source-dir <arm root> --out diagnostics/reports/replay_data_report
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def _jsonl(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue


def summarize_rows(lifecycle_rows, ledger_agg=None):
    """Pure per-iteration data-exposure summary from lifecycle rows."""
    out = []
    for r in sorted(lifecycle_rows, key=lambda x: x.get("iteration", 0)):
        it = r.get("iteration")
        total = r.get("total_rows_before_dedup")
        uniq = r.get("unique_rows_after_dedup")
        ext = r.get("external_data_count")
        replay = r.get("replay_rows_loaded")
        entry = {
            "iteration": it,
            "total_rows_before_dedup": total,
            "unique_rows_after_dedup": uniq,
            "unique_fraction": round(uniq / total, 4) if total else None,
            "external_data_count": ext,
            "replay_rows_loaded": replay,
            "external_fraction_of_loaded": (
                round(ext / (ext + replay), 4)
                if (ext is not None and replay is not None and (ext + replay) > 0)
                else None
            ),
            "replay_to_external_ratio": (
                round(replay / ext, 4)
                if (ext not in (None, 0) and replay is not None)
                else None
            ),
            "source_histogram": r.get("source_histogram"),
        }
        if ledger_agg and it in ledger_agg:
            a = ledger_agg[it]
            entry["ledger_selected_positions"] = a["selected"]
            entry["ledger_stored_positions"] = a["stored"]
            entry["ledger_observed_retention"] = (
                round(a["selected"] / a["stored"], 4) if a["stored"] else None
            )
        out.append(entry)
    return out


def load_ledger_agg(source_dir):
    from tools.generate_diagnostics import _load_sampling_ledger

    return _load_sampling_ledger(source_dir)


def replay_window_proxy(source_dir):
    """Coarse: how many iteration replay dirs exist and their span."""
    dirs = sorted(
        int(m.group(1))
        for p in glob.glob(os.path.join(source_dir, "datasets", "iter*"))
        for m in [re.search(r"iter(\d+)$", p)]
        if m
    )
    return {
        "n_replay_dirs": len(dirs),
        "first": dirs[0] if dirs else None,
        "last": dirs[-1] if dirs else None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "diagnostics", "reports", "replay_data_report"),
    )
    args = ap.parse_args(argv)

    lifecycle = list(_jsonl(os.path.join(args.source_dir, "training_lifecycle.jsonl")))
    ledger = load_ledger_agg(args.source_dir)
    rows = summarize_rows(lifecycle, ledger)
    report = {
        "schema": "replay_data_report_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "source_dir": os.path.abspath(args.source_dir).replace("\\", "/"),
        "n_iterations": len(rows),
        "per_iteration": rows,
        "replay_window_proxy": replay_window_proxy(args.source_dir),
        "replay_age_distribution": {
            "status": "UNAVAILABLE",
            "reason": "loader records aggregate replay_rows_loaded only; per-row age is not "
            "captured. Requires loader instrumentation in a future run.",
        },
        "notes": [
            "Descriptive data-exposure measurement; not a strength or adoption signal.",
            "unique_fraction and external_fraction are computed from recorded counts only.",
        ],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, sort_keys=True, default=str)
    lines = [
        "# Replay / data-exposure report",
        "",
        f"- source: {report['source_dir']}",
        f"- iterations: {len(rows)}",
        f"- replay-window proxy: {report['replay_window_proxy']}",
        f"- per-row replay age: UNAVAILABLE ({report['replay_age_distribution']['reason']})",
        "",
        "| iteration | unique frac | external frac | replay:external | ledger retention |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['iteration']} | {r['unique_fraction']} | {r['external_fraction_of_loaded']} "
            f"| {r['replay_to_external_ratio']} | {r.get('ledger_observed_retention')} |"
        )
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[replay] {len(rows)} iterations -> {args.out}.json/.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
