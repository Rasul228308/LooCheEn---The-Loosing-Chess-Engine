"""Offline source-mixture ablations (no self-play, no pipeline runs).

Step 3 of the 2026-08-29 regression diagnosis. From ONE frozen starting
checkpoint, same fixed row budget, same epoch budget, same seed, three
training runs on pre-built pools:

    A: external_only  — current external/Lichess pool only
    B: selfplay_only  — the current self-play window only
    C: mixture        — production replication (selfplay + replay +
                        external with curriculum fraction limits)

Each ablated net is then evaluated on the frozen search-quality suite
(reads 400, D1BD3E4E reference) and the frozen holdout (per-source
breakdown). Results appended to ablation_results.jsonl.

    python -m tools.ablate_mixtures --start-ckpt model_data/current_net_b8c128_iter38.pth.tar
"""

import argparse
import contextlib
import copy
import json
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from beta_chess import get_device
from beta_chess.checkpoint import load_model_checkpoint, save_model_checkpoint
from beta_chess.data_loader import (
    _cap_columnar,
    _concat_columnar,
    _iter_shard_files,
    _load_training_shard,
    apply_source_fraction_limits_columnar,
    load_external_training_rows,
    load_some_previous_games,
)
from beta_chess.model import ChessNet
from beta_chess.trainer import train
from config import load_config
from tools.benchmark_search_quality import holdout_diagnostic, score_candidate

OUT_DEFAULT = "ablation_results.jsonl"
ABLATION_DIR = "model_data/ablation"
FAKE_ITERATION = 999  # the trainer's own save path lands far outside the live namespace


def _selfplay_window_cd(iteration):
    d = f"datasets/iter{iteration}"
    parts = []
    for path in _iter_shard_files(d):
        try:
            cd = _load_training_shard(path, "selfplay")
            if cd is None or len(cd) == 0:
                continue
            parts.append(cd)
        except Exception as exc:
            print(f"[ablate] skip {path}: {exc}")
    return _concat_columnar(parts) if parts else None


def build_mixture_cd(iteration, max_rows):
    """Replicate the production pool: selfplay window + replay + external
    with curriculum fraction limits (the trainer's own mixing code path —
    the mixture ablation must match production exactly)."""
    selfplay_cd = _selfplay_window_cd(iteration)
    parts = [selfplay_cd] if selfplay_cd is not None else []
    replay_cd = load_some_previous_games(iteration - 1)
    if replay_cd is not None and len(replay_cd) > 0:
        parts.append(replay_cd)
    cd = _concat_columnar(parts) if parts else None
    if cd is None:
        return None
    cd = _cap_columnar(cd, max_rows)
    external_cd, lichess_exhausted = load_external_training_rows()
    if external_cd is not None and len(external_cd) > 0:
        cd = _concat_columnar([cd, external_cd])
        from beta_chess.curriculum import get_curriculum_fraction_limits

        limits = get_curriculum_fraction_limits(iteration, lichess_exhausted)
        cd = apply_source_fraction_limits_columnar(cd, fraction_limits=limits)
        cd = _cap_columnar(cd, max_rows)
    return cd


def build_external_cd(max_rows):
    cd, _ = load_external_training_rows()
    return _cap_columnar(cd, max_rows) if cd is not None else None


def _suite_summary(candidate_path, rows_path, suite_file):
    """Per-sub-suite means for ONE candidate from its dashboard rows."""
    from tools.benchmark_search_quality import sha1_of

    with open(suite_file, encoding="utf-8") as f:
        suite = json.load(f)
    sub_of = {p["fen"]: p["sub_suite"] for p in suite["positions"]}
    h = sha1_of(candidate_path)
    agg = {}
    if os.path.exists(rows_path):
        with open(rows_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("candidate_checkpoint_hash") != h:
                    continue
                agg.setdefault(sub_of.get(r["fen"]), []).append(r)
    out = {}
    for sub, rs in agg.items():
        out[sub] = {
            k: round(sum(x[k] for x in rs) / len(rs), 4)
            for k in ("policy_ce", "policy_kl", "top1_overlap", "top5_overlap",
                      "action_regret", "value_error", "legal_policy_mass")
            if all(x[k] == x[k] for x in rs)
        }
    return out


def run_ablation(name, pool_cd, start_ckpt, base_cfg, seed, max_rows, epochs, suite, lr=None):
    cfg = copy.deepcopy(base_cfg)
    cfg.runtime.max_train_positions = max_rows
    cfg.runtime.augment_symmetry = False
    cfg.training.num_epochs = epochs
    cfg.training.patience = epochs  # no early stop before the fixed budget
    if lr is not None:
        cfg.training.learning_rate = lr
    if name == "mixture":
        cfg.runtime.ablation_pool = None  # trainer reproduces production mixing
    else:
        cfg.runtime.ablation_pool = name

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = ChessNet().to(get_device())
    if not load_model_checkpoint(net, start_ckpt, strict=True):
        raise SystemExit(f"missing start checkpoint {start_ckpt}")
    net.train()

    best_path, train_metrics = train(net, pool_cd, iteration=FAKE_ITERATION, cfg=cfg)

    os.makedirs(ABLATION_DIR, exist_ok=True)
    out_path = os.path.join(ABLATION_DIR, f"{name}.pth.tar")
    if best_path is not None and os.path.abspath(best_path) != os.path.abspath(out_path):
        shutil.copy2(best_path, out_path)
        with contextlib.suppress(OSError):
            os.remove(best_path)
    else:
        save_model_checkpoint(net, out_path)

    rows_path = suite + ".ablated.jsonl"
    score_candidate(out_path, suite_file=suite, out=rows_path)
    suite_summary = _suite_summary(out_path, rows_path, suite)
    holdout = holdout_diagnostic(out_path)
    row = {
        "ablation": name,
        "start_ckpt": start_ckpt,
        "seed": seed,
        "max_rows": max_rows,
        "epochs": epochs,
        "pool_rows": len(pool_cd) if pool_cd is not None else 0,
        "train_metrics": train_metrics,
        "suite": suite_summary,
        "holdout": holdout,
    }
    with open(OUT_DEFAULT, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    print(
        f"[ablate] {name}: pool={row['pool_rows']} rows, final_train_loss="
        f"{train_metrics and train_metrics.get('final_train_loss')}, "
        f"suite_policy_kl={suite_summary.get('policy_distribution', {}).get('policy_kl')}"
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-ckpt", default="model_data/current_net_b8c128_iter38.pth.tar")
    parser.add_argument("--iteration", type=int, default=37, help="self-play window for B/C")
    parser.add_argument("--max-rows", type=int, default=120_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--suite", default="search_quality_suite.json")
    parser.add_argument("--only", default=None, help="comma list: external_only,selfplay_only,mixture")
    parser.add_argument("--step4", action="store_true",
                        help="update-ratio/LR sanity test (Step 4): same mixture pool, "
                        "same seed — lr1x/24e, lr0.5x/24e, lr1x/6e")
    args = parser.parse_args()

    base_cfg = copy.deepcopy(load_config())
    base_cfg.runtime.force_num_workers = 0
    base_cfg.runtime.max_train_positions = args.max_rows

    if args.step4:
        mixture = build_mixture_cd(args.iteration, args.max_rows)
        if mixture is None:
            raise SystemExit("[ablate] step4: mixture pool empty")
        variants = [
            ("update_ratio_lr1x_24e", 24, None),
            ("update_ratio_lr05x_24e", 24, 0.001),
            ("update_ratio_lr1x_6e", 6, None),
        ]
        for name, epochs, lr in variants:
            run_ablation(name, mixture, args.start_ckpt, base_cfg, args.seed,
                         args.max_rows, epochs, args.suite, lr=lr)
        return

    pools = {
        "external_only": build_external_cd(args.max_rows),
        "selfplay_only": _selfplay_window_cd(args.iteration),
        "mixture": build_mixture_cd(args.iteration, args.max_rows),
    }
    for name, cd in pools.items():
        if cd is None:
            print(f"[ablate] {name}: pool empty — skipping")
            pools[name] = None

    names = [n.strip() for n in (args.only or "external_only,selfplay_only,mixture").split(",")]
    for name in names:
        cd = pools.get(name)
        if cd is None:
            continue
        run_ablation(name, cd, args.start_ckpt, base_cfg, args.seed, args.max_rows, args.epochs, args.suite)


if __name__ == "__main__":
    main()
