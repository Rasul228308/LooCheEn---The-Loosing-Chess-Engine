"""Pool arena runs that used different opening sets (different seeds).

`evaluation/arena_tournament.py --combine` requires identical openings, so this
script merges the raw game records instead: pairs are keyed by (input file,
opening) so colour-swapped pairs stay together. Reports the pooled pairing plus
the king-available / no-king-available tables. Numbers and method:
`docs/NUMERICAL_DECISIONS.md`, "Full run 5 (full5-lite B)".

Usage:
  PYTHONPATH=. python tools/full5_arena_pool.py --candidate full5 \
      --baseline full4 --anchor full4 --seed 235 \
      --input diagnostics/logs/full5_arena_vs_full4_s235.json \
      --input diagnostics/logs/full5_arena_vs_full4_s236.json \
      --out diagnostics/logs/full5_arena_pooled.json
"""

import argparse
import json
from pathlib import Path

from evaluation.arena_tournament import bootstrap_elo, summarize_pairing


def load(paths):
    records = []
    models = {}
    for i, path in enumerate(paths):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        models.update(payload["models"])
        for pairing in payload["pairings"]:
            for rec in pairing["game_results"]:
                rec = dict(rec)
                rec["opening"] = i * 1000 + int(rec["opening"])
                records.append(rec)
    return records, models


def table(records, candidate, baseline, anchor, seed):
    out = summarize_pairing(records, candidate, baseline)
    out["bootstrap_elo_ci"] = bootstrap_elo(
        records, anchor=anchor, n_boot=1000, seed=seed
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--anchor", default=None)
    parser.add_argument("--seed", type=int, default=235)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    records, models = load(args.input)
    anchor = args.anchor or args.baseline
    result = {"models": models}
    for mask, rows in (
        ("all", records),
        ("king_available", [r for r in records if r["king_promotion_available"]]),
        ("no_king_available", [r for r in records if not r["king_promotion_available"]]),
    ):
        if not rows:
            continue
        result[mask] = table(rows, args.candidate, args.baseline, anchor, args.seed)

    out = Path(args.out)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for mask in ("all", "king_available", "no_king_available"):
        t = result.get(mask)
        if t is None:
            continue
        boot = t["bootstrap_elo_ci"].get(args.candidate) or {}
        ci = boot.get("ci95") or [None, None]
        print(
            f"{mask:18s} games={t['games']:3d} "
            f"W/D/L={t['wins']}/{t['draws']}/{t['losses']} "
            f"rate={t['candidate_score_rate']:.4f} elo={t['elo_estimate']:+.1f} "
            f"boot_elo_ci95=[{ci[0]}, {ci[1]}]"
        )
    print("wrote", out)


if __name__ == "__main__":
    main()
