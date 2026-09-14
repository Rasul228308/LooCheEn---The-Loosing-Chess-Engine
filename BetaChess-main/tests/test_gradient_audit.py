"""P3B gradient-finiteness audit tests (CPU-safe + optional CUDA AMP leg)."""

import json

import pytest
import torch

from beta_chess import gradient_audit as ga


def _tiny_net():
    return torch.nn.Sequential(
        torch.nn.Linear(6, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2)
    )


def _one_step(net, x, y, scaler, optimizer, nan_weight=False, nan_loss=False):
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(net(x), y)
    if nan_loss:
        loss = loss * float("nan")
    scaler.scale(loss).backward()
    if nan_weight:
        with torch.no_grad():
            for name, p in net.named_parameters():
                if "0.weight" in name:
                    p.grad[0, 0] = float("nan")
                    break
    return loss


class TestScanTests:
    def test_scan_attributes_nonfinite_to_named_parameter(self):
        net = _tiny_net()
        x = torch.randn(8, 6)
        y = torch.randn(8, 2)
        loss = torch.nn.functional.mse_loss(net(x), y)
        loss.backward()
        with torch.no_grad():
            for name, p in net.named_parameters():
                if "0.weight" in name:
                    p.grad[0, 0] = float("inf")
                    break
        scan = ga.scan_named_grads(net.named_parameters())
        assert scan["nonfinite_tensor_count"] == 1
        assert scan["nonfinite_names"] == ["0.weight"]
        assert scan["nonfinite_element_total"] >= 1
        assert scan["per_layer_max_abs_finite"] is not None
        assert "0.weight" in scan["per_layer_l2_norm"]
        assert scan["per_layer_nonfinite_count"]["0.weight"] >= 1
        assert 0.0 <= scan["per_layer_zero_frac"]["0.weight"] <= 1.0

    def test_finite_grads_scan_clean(self):
        net = _tiny_net()
        loss = torch.nn.functional.mse_loss(net(torch.randn(4, 6)), torch.randn(4, 2))
        loss.backward()
        scan = ga.scan_named_grads(net.named_parameters())
        assert scan["nonfinite_tensor_count"] == 0
        assert scan["nonfinite_names"] == []
        assert all(v > 0 for v in scan["per_layer_max_abs_finite"].values())


class TestOffBehaviorTests:
    def test_disabled_by_default(self):
        assert ga.enabled() is False


class TestRecordTests:
    def test_append_safe_and_joinable(self, tmp_path):
        out = str(tmp_path / "audit.jsonl")
        net = _tiny_net()
        for i in range(3):
            rec = {
                "schema": "gradient_audit_v1",
                "iteration": i,
                "optimizer_steps": i,
                "epoch": 0,
                "batch_index": i,
                "amp_enabled": False,
                "scale_before": None,
                "scale_after": None,
                "unscale_called": False,
                "preclip_total_norm": 1.0,
                "postclip_total_norm": 1.0,
                "nonfinite_grad_tensors": 0,
                "nonfinite_names": [],
                "step_outcome": "applied",
                "step_applied_inferred": True,
                "post_step_params_finite": ga.params_all_finite(net.parameters()),
                "loss_finite": True,
                "audit_out": out,
            }
            ga.append_record(out, rec)
        with open(out, encoding="utf-8") as fh:
            lines = [json.loads(line) for line in fh if line.strip()]
        assert len(lines) == 3
        assert all(line["schema"] == "gradient_audit_v1" for line in lines)
        assert all("iteration" in line and "optimizer_steps" in line for line in lines)

    def test_finite_step_record_reports_applied(self):
        net = _tiny_net()
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        _one_step(net, torch.randn(8, 6), torch.randn(8, 2), scaler, opt)
        scaler.unscale_(opt)
        pre = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        snap = ga.params_snapshot(net.named_parameters())
        scaler.step(opt)
        scaler.update()
        rec = ga.build_step_record(
            iteration=1,
            epoch=0,
            batch_index=1,
            optimizer_steps=0,
            amp_enabled=scaler.is_enabled(),
            scale_before=None,
            scale_after=None,
            unscale_called=True,
            preclip_total_norm=pre,
            postclip_total_norm=ga.postclip_global_norm(net.parameters()),
            grad_scan=ga.scan_named_grads(net.named_parameters()),
            snapshot=snap,
            parameters=net.named_parameters(),
            loss_finite=True,
            out_path="x.jsonl",
        )
        assert rec["nonfinite_grad_tensors"] == 0
        assert rec["post_step_params_finite"] is True
        assert rec["step_applied_inferred"] is True

    def test_injected_nan_grad_skips_cuda_amp_step_and_keeps_params_finite(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available; AMP skip semantics require CUDA")
        net = _tiny_net().cuda()
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        x, y = torch.randn(8, 6, device="cuda"), torch.randn(8, 2, device="cuda")
        # Inject BEFORE unscale_: unscale_ is what records found-inf for the
        # GradScaler skip; injecting after it would bypass detection (and the
        # audit must mirror the real trainer ordering).
        _one_step(net, x, y, scaler, opt, nan_weight=True)
        scaler.unscale_(opt)
        snap = ga.params_snapshot(net.named_parameters())
        pre = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        scan = ga.scan_named_grads(net.named_parameters())
        assert scan["nonfinite_tensor_count"] >= 1
        scaler.step(opt)
        scaler.update()
        assert ga.params_changed(snap, net.named_parameters()) is False  # skipped
        assert ga.params_all_finite(net.parameters()) is True
        rec = ga.build_step_record(
            iteration=0,
            epoch=0,
            batch_index=0,
            optimizer_steps=0,
            amp_enabled=scaler.is_enabled(),
            scale_before=float(scaler.get_scale()),
            scale_after=float(scaler.get_scale()),
            unscale_called=True,
            preclip_total_norm=pre,
            postclip_total_norm=ga.postclip_global_norm(net.parameters()),
            grad_scan=scan,
            snapshot=snap,
            parameters=net.named_parameters(),
            loss_finite=True,
            out_path="x.jsonl",
        )
        assert rec["nonfinite_grad_tensors"] >= 1
        assert rec["step_applied_inferred"] is False

    def test_injected_nan_loss_record_never_claims_finite(self):
        net = _tiny_net()
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        _one_step(net, torch.randn(8, 6), torch.randn(8, 2), scaler, opt, nan_loss=True)
        scaler.unscale_(opt)
        pre = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        scan = ga.scan_named_grads(net.named_parameters())
        snap = ga.params_snapshot(net.named_parameters())
        scaler.step(opt)
        scaler.update()
        rec = ga.build_step_record(
            iteration=0,
            epoch=0,
            batch_index=0,
            optimizer_steps=0,
            amp_enabled=scaler.is_enabled(),
            scale_before=None,
            scale_after=None,
            unscale_called=True,
            preclip_total_norm=pre,
            postclip_total_norm=ga.postclip_global_norm(net.parameters()),
            grad_scan=scan,
            snapshot=snap,
            parameters=net.named_parameters(),
            loss_finite=False,
            out_path="x.jsonl",
        )
        assert rec["loss_finite"] is False
        # CPU has no GradScaler protection: the audit must FLAG the applied
        # non-finite step rather than hiding it or claiming success.
        assert rec["nonfinite_grad_tensors"] >= 1
        assert rec["post_step_params_finite"] is False
        assert rec["step_applied_inferred"] is True
