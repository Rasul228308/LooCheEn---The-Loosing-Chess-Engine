"""Sparse-vs-dense policy CE parity gate (C1.1 follow-up acceptance check).

Loads a real training shard through the production BoardData + collate path,
then evaluates sparse_policy_ce vs dense_policy_ce on identical policy_pred
(fixed-seed net) on CUDA. Acceptance: max |Δrow_loss| <= 1e-5.

Run:  python tools/loss_parity.py [shard_path]
"""

import glob
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from beta_chess.data_loader import BoardData, _load_training_shard, collate_sparse_batch  # noqa: E402
from beta_chess.loss import ChessLoss, dense_policy_ce, sparse_policy_ce  # noqa: E402
from beta_chess.trainer import get_device  # noqa: E402


def build_batch(board_data, rows, device):
    """One real batch through the production collate path."""
    batch = [board_data[i] for i in rows]
    tuple_batch = collate_sparse_batch(batch)
    moved = []
    for t in tuple_batch:
        moved.append(t.to(device) if torch.is_tensor(t) else t)
    return moved


def main():
    device = get_device()
    print(f"device: {device}")

    shards = sorted(glob.glob("datasets/iter19/*.npz"))
    if len(sys.argv) > 1:
        shards = [sys.argv[1]]
    if not shards:
        print("no shards found; pass a shard path")
        return 1

    cd = _load_training_shard(shards[0], "selfplay")
    print(f"shard: {shards[0]} ({len(cd)} rows)")
    board_data = BoardData.from_columns(cd)
    n = len(board_data)
    rng = np.random.default_rng(0)
    batch_rows = sorted(rng.choice(n, size=min(256, n), replace=False).tolist())

    (
        state,
        policy_indices,
        policy_probs,
        policy_row_ptr,
        value,
        q_value,
        policy_weight,
        value_weight,
        _sources,
        moves_left,
    ) = build_batch(board_data, batch_rows, device)

    # Fixed-seed "net output": softmaxed realistic logits.
    torch.manual_seed(0)
    logits = torch.randn(len(batch_rows), 4672, device=device) * 2.0
    policy_pred = torch.softmax(logits, dim=1)

    # Reconstruct the dense target from the triple (the equivalence under test).
    dense = torch.zeros(len(batch_rows), 4672, device=device)
    row_ids = torch.repeat_interleave(
        torch.arange(len(batch_rows), device=device),
        (policy_row_ptr[1:] - policy_row_ptr[:-1]),
    )
    dense[row_ids, policy_indices] = policy_probs

    sparse_ce = sparse_policy_ce((policy_indices, policy_probs, policy_row_ptr), policy_pred)
    dense_ce = dense_policy_ce(dense, policy_pred)

    delta = (sparse_ce - dense_ce).abs()
    print(f"rows: {len(batch_rows)}, nnz: {int((policy_row_ptr[1:] - policy_row_ptr[:-1]).sum())}")
    print(f"max |sparse - dense| = {delta.max().item():.3e}  (acceptance <= 1e-5)")
    print(f"mean sparse={sparse_ce.mean().item():.6f}  mean dense={dense_ce.mean().item():.6f}")

    # Full-loss parity through ChessLoss's dual path (dispatch by type).
    criterion = ChessLoss().to(device)
    q_loss_weight = 0.4
    val = (1.0 - q_loss_weight) * value + q_loss_weight * q_value
    value_pred = torch.softmax(torch.randn(len(batch_rows), 3, device=device), dim=1)
    total_sparse = criterion(
        val, value_pred,
        (policy_indices, policy_probs, policy_row_ptr), policy_pred,
        policy_weight=policy_weight, value_weight=value_weight,
    )
    total_dense = criterion(
        val, value_pred, dense, policy_pred,
        policy_weight=policy_weight, value_weight=value_weight,
    )
    d_total = abs(total_sparse.item() - total_dense.item())
    print(f"ChessLoss total: sparse={total_sparse.item():.8f} dense={total_dense.item():.8f} |Δ|={d_total:.3e}")

    ok = delta.max().item() <= 1e-5 and d_total <= 1e-5
    print("PARITY:", "PASS" if ok else "FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
