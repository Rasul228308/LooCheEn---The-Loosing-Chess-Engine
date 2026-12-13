"""KL-anchor tests for the V4W loop policy drift guard."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from beta_chess.checkpoint import load_model_checkpoint  # noqa: E402
from beta_chess.loss import legal_masked_kl  # noqa: E402
from beta_chess.model import ChessNet  # noqa: E402
from encoding import INPUT_CHANNELS, MOVE_REPRESENTATION_SIZE  # noqa: E402

V2B = ROOT / "diagnostics/human_only_run/value_pilots/sfv_v2b/model_data/sfv_v2b_seg02_iter1.pth.tar"


def _csr(rows, moves_per_row=5):
    legal = torch.arange(moves_per_row, dtype=torch.long).repeat(rows)
    ptr = torch.arange(0, rows + 1, dtype=torch.long) * moves_per_row
    return legal, ptr


def _logp(rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.log_softmax(
        torch.randn(rows, MOVE_REPRESENTATION_SIZE, generator=g), dim=1)


def test_identical_policy_kl_near_zero():
    rows = 2
    logp = _logp(rows)
    legal, ptr = _csr(rows)
    mask = torch.tensor([True, True])
    kl = legal_masked_kl(logp, logp.clone(), legal, ptr, row_mask=mask)
    assert torch.all(kl < 1e-6), kl


def test_kl_positive_and_finite_after_change():
    rows = 2
    teacher = _logp(rows, seed=1)
    student = _logp(rows, seed=2)
    legal, ptr = _csr(rows)
    kl = legal_masked_kl(student, teacher, legal, ptr,
                         row_mask=torch.tensor([True, True]))
    assert torch.isfinite(kl).all()
    assert torch.all(kl > 0)


def test_kl_legal_mask_ignores_illegal_moves():
    rows = 1
    teacher = _logp(rows, seed=3)
    student = teacher.clone()
    student[0, 5:] = 50.0  # outside the legal subset
    legal, ptr = _csr(rows, moves_per_row=5)
    kl = legal_masked_kl(student, teacher, legal, ptr,
                         row_mask=torch.tensor([True]))
    assert kl.item() < 1e-6


def test_kl_gradient_only_teacher_rows():
    rows = 3
    teacher = _logp(rows, seed=4)
    student = _logp(rows, seed=5).requires_grad_(True)
    legal, ptr = _csr(rows)
    mask = torch.tensor([True, False, False])
    kl = legal_masked_kl(student, teacher, legal, ptr, row_mask=mask)
    kl.sum().backward()
    g = student.grad
    assert g[0].abs().sum() > 0
    assert g[1].abs().sum() == 0
    assert g[2].abs().sum() == 0


@pytest.mark.skipif(not V2B.exists(), reason="V2b checkpoint missing")
def test_v2b_teacher_loads_and_self_kl_near_zero():
    net = ChessNet()
    assert load_model_checkpoint(net, str(V2B), strict=True)
    net.eval()
    x = torch.randn(2, INPUT_CHANNELS, 8, 8)
    with torch.no_grad():
        p1, _, _ = net(x)
        p2, _, _ = net(x)
    legal, ptr = _csr(2)
    kl = legal_masked_kl(p1, p2, legal, ptr,
                         row_mask=torch.tensor([True, True]))
    assert torch.all(kl < 1e-6), kl


def test_mixed_loss_finite_with_kl_term():
    rows = 4
    teacher = _logp(rows, seed=6)
    student = _logp(rows, seed=7).requires_grad_(True)
    legal, ptr = _csr(rows)
    mask = torch.tensor([False, True, False, True])
    kl = legal_masked_kl(student, teacher, legal, ptr, row_mask=mask)
    loss = student.sum() * 1e-6 + 0.3 * kl[mask].mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(student.grad).all()


def test_kl_zero_before_step_and_positive_after_optimizer_step():
    torch.manual_seed(0)
    net = ChessNet()
    net.eval()
    x = torch.randn(2, INPUT_CHANNELS, 8, 8)
    with torch.no_grad():
        teacher, _, _ = net(x)
        student0, _, _ = net(x)
    legal, ptr = _csr(2)
    mask = torch.tensor([True, True])
    kl0 = legal_masked_kl(student0, teacher, legal, ptr, row_mask=mask)
    assert torch.all(kl0 < 1e-4)

    opt = torch.optim.SGD(net.parameters(), lr=2.0)
    p, _, _ = net(x)
    # Step on a non-KL objective so the student drifts away from the teacher.
    loss = -(p[:, 0] - p[:, 1]).mean()
    loss.backward()
    opt.step()
    net.eval()
    with torch.no_grad():
        p2, _, _ = net(x)
    kl1 = legal_masked_kl(p2, teacher, legal, ptr, row_mask=mask)
    assert torch.isfinite(kl1).all()
    assert kl1.sum() > 1e-6


def test_grad_norms_human_only_zero_oracle_nonzero():
    rows = 2
    teacher = _logp(rows, seed=8)
    legal, ptr = _csr(rows)

    human_student = _logp(rows, seed=9).requires_grad_(True)
    legal_masked_kl(human_student, teacher, legal, ptr,
                    row_mask=torch.tensor([False, False])).sum().backward()
    human_norm = (0.0 if human_student.grad is None
                  else human_student.grad.abs().sum().item())

    oracle_student = _logp(rows, seed=9).requires_grad_(True)
    legal_masked_kl(oracle_student, teacher, legal, ptr,
                    row_mask=torch.tensor([True, True])).sum().backward()
    oracle_norm = oracle_student.grad.abs().sum().item()

    assert human_norm == 0
    assert oracle_norm > 0
