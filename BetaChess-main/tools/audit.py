"""Phase 4+5 audit orchestrator — runs the full diagnostics suite for one
iteration/checkpoint and writes diagnostics/iterN/ (figures + audit.json).

Manual:  python tools/audit.py --iter 13
         python tools/audit.py --iter 13 --sprt        (session-end SPRT at reads 200)
The per-iteration pipeline hook (metrics.enabled) covers the quick metrics;
this tool adds the weight-symmetry / reliability / error-slice / tiny-overfit
suite and (optionally) the decisive SPRT anchor runs.
"""

import argparse
import importlib
import json
import os
import sys

import evaluation.metrics as metrics


def _run_tool(module, argv):
    mod = importlib.import_module(module)
    old_argv = sys.argv
    sys.argv = argv
    try:
        return mod.main()
    finally:
        sys.argv = old_argv


def main():
    parser = argparse.ArgumentParser(description="Phase 4+5 diagnostics audit for one iteration.")
    parser.add_argument("--iter", type=int, required=True)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--holdout-dir", default="datasets/holdout")
    parser.add_argument("--make-holdout", action="store_true", help="build the holdout first if missing")
    parser.add_argument("--sprt", action="store_true", help="session-end SPRT vs anchors at sprt_reads (200)")
    parser.add_argument("--skip-tiny", action="store_true")
    parser.add_argument("--skip-weight-symmetry", action="store_true")
    args = parser.parse_args()

    from config import load_config

    cfg = load_config()

    if args.ckpt is None:
        prefix = f"current_net_b{cfg.training.num_residual_blocks}c{cfg.training.conv_channels}"
        args.ckpt = f"model_data/{prefix}_iter{args.iter}.pth.tar"
    out_dir = args.out or f"diagnostics/iter{args.iter}"
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(args.ckpt):
        print(f"[audit] checkpoint not found: {args.ckpt}")
        return 1

    if args.make_holdout and not os.path.isdir(args.holdout_dir):
        from tools.make_holdout import make_holdout

        ok = make_holdout(args.holdout_dir, cfg.metrics.holdout_lichess_rows, cfg.metrics.holdout_selfplay_rows)
        if not ok:
            print("[audit] holdout build failed")
            return 1

    audit = {"iteration": args.iter, "ckpt": args.ckpt, "out": out_dir, "steps": {}}

    print(f"\n=== [audit] iter{args.iter} : {args.ckpt} ===")

    print("\n-- metrics (holdout + anchors) --")
    try:
        row = metrics.run_iteration_metrics(args.iter, args.ckpt, cfg, sprt=args.sprt)
        audit["steps"]["metrics"] = row
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(row, f, indent=2)
        with open("poc_metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        print(f"  row: {row}")
    except Exception as exc:
        print(f"  metrics failed: {exc}")
        audit["steps"]["metrics"] = {"error": str(exc)}

    if not args.skip_weight_symmetry:
        print("\n-- weight symmetry --")
        try:
            _run_tool(
                "tools.weight_symmetry",
                ["weight_symmetry.py", "--ckpt", args.ckpt, "--holdout-dir", args.holdout_dir, "--out", out_dir],
            )
            audit["steps"]["weight_symmetry"] = "ok"
        except Exception as exc:
            print(f"  weight_symmetry failed: {exc}")
            audit["steps"]["weight_symmetry"] = {"error": str(exc)}

    print("\n-- reliability --")
    try:
        _run_tool(
            "tools.reliability",
            ["reliability.py", "--ckpt", args.ckpt, "--holdout-dir", args.holdout_dir, "--out", out_dir],
        )
        audit["steps"]["reliability"] = "ok"
    except Exception as exc:
        print(f"  reliability failed: {exc}")
        audit["steps"]["reliability"] = {"error": str(exc)}

    print("\n-- error slices --")
    try:
        _run_tool(
            "tools.error_slices",
            ["error_slices.py", "--ckpt", args.ckpt, "--holdout-dir", args.holdout_dir, "--out", out_dir],
        )
        audit["steps"]["error_slices"] = "ok"
    except Exception as exc:
        print(f"  error_slices failed: {exc}")
        audit["steps"]["error_slices"] = {"error": str(exc)}

    if not args.skip_tiny:
        print("\n-- tiny overfit --")
        try:
            rc = _run_tool(
                "tools.tiny_overfit",
                ["tiny_overfit.py", "--ckpt", args.ckpt, "--holdout-dir", args.holdout_dir],
            )
            audit["steps"]["tiny_overfit"] = "pass" if rc == 0 else "fail"
        except Exception as exc:
            print(f"  tiny_overfit failed: {exc}")
            audit["steps"]["tiny_overfit"] = {"error": str(exc)}

    with open(os.path.join(out_dir, "audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    print(f"\n[audit] done -> {os.path.join(out_dir, 'audit.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
