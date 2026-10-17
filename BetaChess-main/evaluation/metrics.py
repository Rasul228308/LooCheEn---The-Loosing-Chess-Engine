"""Phase 4 metrics runner — frozen holdout + anchor-comparison metrics.

Tracking-only (no gate interaction). Two modes:

- ``quick`` (per-iteration, pipeline hook when ``metrics.enabled``): policy
  CE/top-1 and value Brier/corr/sign-acc on the frozen holdout, the
  value-zeroed delta (candidate vs its value-zeroed twin), and score vs the
  best-5/best-20 anchor checkpoints at ``quick_reads``.
- ``sprt`` (session-end / manual via tools/audit.py): SPRT vs the
  previous-best anchor at ``sprt_reads`` (reads-50 arenas are all-draws and
  SPRT LLR cannot move; reads >= 200 give decisive games).

Anchors are promoted checkpoints tracked in ``model_data/anchors.json``
(appended on promotion by the pipeline hook).
"""

import json
import os

import numpy as np
import torch

from beta_chess import (
    SOURCE_CODE_TO_LABEL,
    SOURCE_CODES,
    ChessNet,
    _concat_columnar,
    _iter_shard_files,
    _load_training_shard,
    _slice_columnar,
    get_device,
    load_model_checkpoint,
)
from evaluation import benchmark
from evaluation.arena import evaluate_candidate_checkpoints, evaluate_candidate_sprt_checkpoints
from storage_paths import resolve_asset_path, storage_config_active

ANCHORS_PATH = "model_data/anchors.json"


def load_holdout_rows(holdout_dir, source=None):
    """Load holdout shards as a single ColumnarData (None when empty).

    The file prefix (``lichess_`` / ``selfplay_``) is authoritative for the
    source tag, so the value metrics can slice the lichess-outcome rows.
    """
    if storage_config_active():
        holdout_dir = resolve_asset_path(holdout_dir)
    shards = []
    for path in _iter_shard_files(holdout_dir):
        name = os.path.basename(path)
        fallback = "lichess" if name.startswith("lichess_") else "selfplay"
        if source is not None and fallback != source:
            continue
        try:
            cd = _load_training_shard(path, fallback)
            if cd is None or len(cd) == 0:
                continue
            # Prefix is authoritative: force the code (usually a no-op since
            # the loader already normalized the stored labels).
            cd.sources[:] = SOURCE_CODES[fallback]
            shards.append(cd)
        except Exception as exc:
            print(f"[metrics] skip holdout shard {path}: {exc}")
    return _concat_columnar(shards)


def _net_from_checkpoint(path):
    device = get_device()
    net = ChessNet()
    net.to(device)
    net.eval()
    if not load_model_checkpoint(net, path, strict=True):
        raise RuntimeError(f"Could not load {path}")
    return net


def _state_batches(cd, batch):
    for i in range(0, len(cd), batch):
        chunk = cd.states[i : i + batch]
        yield torch.from_numpy(np.ascontiguousarray(chunk.transpose(0, 3, 1, 2)))


def _row_entropy_support(cd):
    """Per-row target entropy + support over the CSR triple (vectorized)."""
    probs = cd.policy_probs
    row_ptr = cd.policy_row_ptr
    support = np.diff(row_ptr)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(probs > 0.0, probs * np.log(probs), 0.0)
    entropy = -np.add.reduceat(logs, row_ptr[:-1])
    return entropy, support


def _per_row_policy_stats(net, cd, device, batch=256):
    """Per-row policy diagnostics: CE, KL(target||pred), legal mass, argmax
    pred/target, top-5 hit. One batched net pass — the per-source slicing
    happens on the returned arrays (source-stratified holdout matrix).
    """
    from beta_chess.loss import sparse_policy_ce
    from encoding import MOVE_REPRESENTATION_SIZE

    ces, kls, masses, preds, targets, top5_hits = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(cd), batch):
            j = min(i + batch, len(cd))
            states = cd.states[i:j]
            s, e = int(cd.policy_row_ptr[i]), int(cd.policy_row_ptr[j])
            indices = torch.from_numpy(cd.policy_indices[s:e]).to(device)
            probs = torch.from_numpy(cd.policy_probs[s:e]).float().to(device)
            row_ptr = torch.from_numpy(cd.policy_row_ptr[i : j + 1] - cd.policy_row_ptr[i]).to(device)
            policy, _, _ = net(
                torch.from_numpy(np.ascontiguousarray(states.transpose(0, 3, 1, 2))).to(device)
            )
            ces.append(sparse_policy_ce((indices, probs, row_ptr), policy).cpu().numpy())
            k_t = row_ptr[1:] - row_ptr[:-1]
            k = k_t.cpu().numpy()
            n_rows_b = j - i
            row_ids = torch.repeat_interleave(torch.arange(n_rows_b, device=row_ptr.device), k_t)
            flat = row_ids * MOVE_REPRESENTATION_SIZE + indices
            logp_g = policy.log_softmax(1).reshape(-1)[flat].clamp_min(-60.0)
            cross = torch.zeros(n_rows_b, device=device, dtype=logp_g.dtype)
            cross.index_add_(0, row_ids, probs * logp_g)
            with np.errstate(divide="ignore", invalid="ignore"):
                h = -(probs * probs.clamp_min(1e-12).log())
            h_sum = torch.zeros(n_rows_b, device=device, dtype=h.dtype)
            h_sum.index_add_(0, row_ids, h)
            kls.append((-(cross + h_sum)).cpu().numpy())
            mass = torch.zeros(n_rows_b, device=device, dtype=logp_g.dtype)
            mass.index_add_(0, row_ids, torch.exp(logp_g))
            masses.append(mass.cpu().numpy())
            preds.append(policy.cpu().numpy().argmax(1))
            top5 = policy.topk(5, dim=1).indices.cpu().numpy()
            targets_row = np.full(n_rows_b, -1, dtype=np.int64)
            top5_hit = np.zeros(n_rows_b, dtype=bool)
            seg_start = 0
            for r in range(n_rows_b):
                if k[r] > 0:
                    seg = slice(seg_start, seg_start + int(k[r]))
                    max_i = int(indices[seg][probs[seg].argmax()])
                    targets_row[r] = max_i
                    top5_hit[r] = bool(max_i in top5[r])
                seg_start += int(k[r])
            targets.append(targets_row)
            top5_hits.append(top5_hit)
    return {
        "ce": np.concatenate(ces),
        "kl": np.concatenate(kls),
        "legal_mass": np.concatenate(masses),
        "preds": np.concatenate(preds),
        "targets": np.concatenate(targets),
        "top5_hits": np.concatenate(top5_hits),
    }


def _source_masks(cd):
    """{label: row mask} over the codes present in cd.sources."""
    masks = {}
    for code in np.unique(cd.sources):
        label = SOURCE_CODE_TO_LABEL.get(int(code), str(int(code)))
        masks[label] = cd.sources == code
    return masks


def _agg_policy(mask, stats, entropy, support, weights):
    n = int(mask.sum())
    if n == 0:
        return {
            "n_rows": 0, "policy_loss": None, "policy_top1": None, "policy_top5": None,
            "policy_kl": None, "legal_policy_mass": None,
            "target_entropy_mean": None, "target_support_mean": None, "mean_policy_weight": None,
        }
    valid = mask & (stats["targets"] >= 0)
    n_valid = int(valid.sum())
    return {
        "n_rows": n,
        "policy_loss": round(float(np.mean(stats["ce"][mask])), 6),
        "policy_top1": round(float(np.mean(stats["preds"][valid] == stats["targets"][valid])), 4) if n_valid else None,
        "policy_top5": round(float(np.mean(stats["top5_hits"][mask])), 4),
        "policy_kl": round(float(np.mean(stats["kl"][mask])), 6),
        "legal_policy_mass": round(float(np.mean(stats["legal_mass"][mask])), 6),
        "target_entropy_mean": round(float(np.mean(entropy[mask])), 6),
        "target_support_mean": round(float(np.mean(support[mask])), 6),
        "mean_policy_weight": round(float(np.mean(weights[mask])), 6),
    }


def holdout_policy_metrics(net, cd, device, batch=256):
    """Policy CE/top-1/top-5/KL-to-target/legal-mass vs the recorded targets,
    totals + per-source breakdown (source-stratified diagnostic matrix).

    Targets are the CSR sparse triple; CE uses the same gather/segment-sum
    as the training loss (sparse_policy_ce); top-1 compares the predicted
    argmax against the max-mass target index; KL = KL(target || pred);
    legal mass = predicted probability on the target support.
    """
    stats = _per_row_policy_stats(net, cd, device, batch=batch)
    entropy, support = _row_entropy_support(cd)
    masks = {"all": np.ones(len(cd), dtype=bool), **_source_masks(cd)}
    out = {key: _agg_policy(idx, stats, entropy, support, cd.policy_weights) for key, idx in masks.items()}
    return {
        "n_rows": int(len(cd)),
        "policy_loss_holdout": out["all"]["policy_loss"],
        "policy_top1_holdout": out["all"]["policy_top1"],
        "policy_top5_holdout": out["all"]["policy_top5"],
        "policy_kl_holdout": out["all"]["policy_kl"],
        "legal_policy_mass": out["all"]["legal_policy_mass"],
        "by_source": {k: v for k, v in out.items() if k != "all"},
    }


def holdout_value_metrics(net, cd, device, batch=256):
    """Brier + Pearson corr + sign-acc on the lichess-outcome slice,
    totals + per-source breakdown.

    q = value[:,0] - value[:,2]; y = clipped outcome target.
    """
    qs, ys = [], []
    with torch.no_grad():
        for i in range(0, len(cd), batch):
            states = cd.states[i : i + batch]
            vals = cd.values[i : i + batch]
            _, value, _ = net(
                torch.from_numpy(np.ascontiguousarray(states.transpose(0, 3, 1, 2))).to(device)
            )
            qs.append((value[:, 0] - value[:, 2]).cpu().numpy())
            ys.append(np.clip(vals, -1.0, 1.0))
    q = np.concatenate(qs)
    y = np.concatenate(ys)

    def _agg(idx):
        n = int(idx.sum())
        if n == 0:
            return {"n_rows": 0, "value_brier": None, "value_corr": None, "value_sign_acc": None}
        qi, yi = q[idx], y[idx]
        return {
            "n_rows": n,
            "value_brier": round(float(np.mean((qi - yi) ** 2)), 4),
            "value_corr": round(float(np.corrcoef(qi, yi)[0, 1]), 4) if n > 1 else 0.0,
            "value_sign_acc": round(float(np.mean(np.sign(qi) == np.sign(yi))), 4),
        }

    masks = {"all": np.ones(len(q), dtype=bool), **_source_masks(cd)}
    per = {key: _agg(idx) for key, idx in masks.items()}
    return {
        "value_brier_holdout": per["all"]["value_brier"],
        "value_corr_holdout": per["all"]["value_corr"],
        "value_sign_acc_holdout": per["all"]["value_sign_acc"],
        "by_source": {k: v for k, v in per.items() if k != "all"},
    }


def load_anchors(path=ANCHORS_PATH):
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            print(f"[metrics] corrupt anchors file at {path}; reinitializing")
    return {"history": []}


def update_anchors_on_promotion(iteration, candidate_path, path=ANCHORS_PATH):
    """Record a promotion so best-N-back anchors can be resolved later."""
    anchors = load_anchors(path)
    anchors.setdefault("history", []).append({"iteration": iteration, "path": candidate_path})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(anchors, f, indent=2)
    print(f"[metrics] anchors updated: iteration {iteration} -> {candidate_path}")


def anchor_paths(iteration, spacings, path=ANCHORS_PATH):
    """Resolve {prev, bestN...} anchor paths from the promotion history.

    prev = most recent promotion strictly before ``iteration``; bestN = most
    recent promotion at or before ``iteration - N`` (None when unavailable —
    the runner then skips that anchor).
    """
    history = load_anchors(path).get("history", [])
    out = {}
    prev = next((rec["path"] for rec in reversed(history) if rec["iteration"] < iteration), None)
    if prev is not None:
        out["prev"] = prev
    for n in spacings:
        pick = next((rec["path"] for rec in reversed(history) if rec["iteration"] <= iteration - n), None)
        if pick is not None:
            out[n] = pick
    return out


def quick_anchor_scores(candidate_path, anchors, num_reads=50, num_games=20, iteration=0):
    """Score vs each anchor via the arena harness at quick reads."""
    out = {}
    for spacing, path in anchors.items():
        try:
            r = evaluate_candidate_checkpoints(
                candidate_path,
                path,
                num_games=num_games,
                num_reads=num_reads,
                verbose=False,
                iteration=iteration,
            )
            out[spacing] = round(float(r["candidate_score_rate"]), 3)
        except Exception as exc:
            print(f"[metrics] quick score vs anchor {spacing} failed: {exc}")
    return out


def sprt_anchor_scores(candidate_path, anchors, num_reads=200, min_games=20, max_games=60, iteration=0):
    """SPRT vs each anchor at decisive reads (session-end runs).

    Uses the evaluation config's Elo hypotheses (sprt_elo0/1) and records
    the new pair-complete ``outcome`` (accept_h1 / accept_h0 / inconclusive).
    """
    from config import load_config

    e = load_config().evaluation
    out = {}
    for spacing, path in anchors.items():
        try:
            r = evaluate_candidate_sprt_checkpoints(
                candidate_path,
                path,
                min_games=min_games,
                max_games=max_games,
                num_reads=num_reads,
                elo0=e.sprt_elo0,
                elo1=e.sprt_elo1,
                verbose=False,
                iteration=iteration,
            )
            out[spacing] = {
                "sprt_stop_reason": r.get("sprt_stop_reason"),
                "outcome": r.get("outcome"),
                "games": r.get("games"),
                "score_rate": round(float(r.get("candidate_score_rate", 0.0)), 3),
            }
        except Exception as exc:
            print(f"[metrics] SPRT vs anchor {spacing} failed: {exc}")
    return out


def value_zeroed_delta(candidate_path, num_games=20, num_reads=50):
    """Candidate score rate vs its value-zeroed twin (isolates value-head gain)."""
    r = benchmark.play_matchup(
        {
            "a": candidate_path,
            "b": f"zeroed:{candidate_path}",
            "games": num_games,
            "reads": num_reads,
            "max_fullmoves": 120,
        }
    )
    return round(float(r["score_rate"]), 3)


def run_iteration_metrics(iteration, candidate_path, cfg=None, sprt=False):
    """Compute the metrics row (fields mirror the poc_metrics.jsonl schema)."""
    if cfg is None:
        from config import load_config

        cfg = load_config()
    m = cfg.metrics
    device = get_device()
    row = {"iteration": iteration}

    rows = load_holdout_rows(m.holdout_dir)
    lichess_mask = rows.sources == SOURCE_CODES["lichess"] if rows is not None else None
    has_lichess = lichess_mask is not None and lichess_mask.any()
    lichess_rows = _slice_columnar(rows, np.flatnonzero(lichess_mask)) if has_lichess else None
    if rows is None or len(rows) == 0:
        print(f"[metrics] no holdout rows in {m.holdout_dir}; skipping holdout metrics")
    else:
        net = _net_from_checkpoint(candidate_path)
        row.update(holdout_policy_metrics(net, rows, device))
        if lichess_rows is not None:
            row.update(holdout_value_metrics(net, lichess_rows, device))
        else:
            print("[metrics] no lichess-outcome rows in holdout; skipping value metrics")
        del net

    anchors = anchor_paths(iteration, m.anchor_back_spacings)
    if sprt:
        scores = sprt_anchor_scores(
            candidate_path,
            {k: v for k, v in anchors.items() if k != "prev"},
            num_reads=m.sprt_reads,
            min_games=m.sprt_min_games,
            max_games=m.sprt_max_games,
            iteration=iteration,
        )
        prev = sprt_anchor_scores(
            candidate_path,
            {"prev": anchors["prev"]} if anchors.get("prev") else {},
            num_reads=m.sprt_reads,
            min_games=m.sprt_min_games,
            max_games=m.sprt_max_games,
            iteration=iteration,
        )
        if prev.get("prev"):
            row["sprt_result"] = prev["prev"]["sprt_stop_reason"]
            row["sprt_games"] = prev["prev"]["games"]
            row["score_vs_prev"] = prev["prev"]["score_rate"]
        for spacing, s in scores.items():
            row[f"sprt_result_best{spacing}"] = s["sprt_stop_reason"]
            row[f"sprt_games_best{spacing}"] = s["games"]
            row[f"score_vs_best{spacing}"] = s["score_rate"]
    else:
        quick = quick_anchor_scores(
            candidate_path,
            {k: v for k, v in anchors.items() if k != "prev"},
            num_reads=m.quick_reads,
            num_games=m.quick_games,
            iteration=iteration,
        )
        if anchors.get("prev"):
            quick["prev"] = quick_anchor_scores(
                candidate_path,
                {"prev": anchors["prev"]},
                num_reads=m.quick_reads,
                num_games=m.quick_games,
                iteration=iteration,
            ).get("prev")
        for spacing, score in quick.items():
            key = "score_vs_prev" if spacing == "prev" else f"score_vs_best{spacing}"
            row[key] = score

    try:
        row["value_zeroed_delta"] = value_zeroed_delta(candidate_path, m.quick_games, m.quick_reads)
    except Exception as exc:
        print(f"[metrics] value-zeroed matchup failed: {exc}")

    return row
