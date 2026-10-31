"""Focused tests for the self-play device policy."""

import numpy as np
import pytest
import torch

from beta_chess.trainer import resolve_device, verify_model_device
from search.native_search import _make_infer


def test_auto_selects_cuda_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda:0")


def test_auto_selects_cpu_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")


def test_cpu_is_explicit_even_when_cuda_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("cpu") == torch.device("cpu")


def test_cuda_requires_availability(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA device requested"):
        resolve_device("cuda")


def test_cuda_index_requires_existing_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert resolve_device("cuda") == torch.device("cuda:0")
    assert resolve_device("cuda:0") == torch.device("cuda:0")
    with pytest.raises(RuntimeError, match="only 1 CUDA device"):
        resolve_device("cuda:1")


def test_unsupported_device_policy_rejected():
    with pytest.raises(ValueError, match="Unsupported device policy"):
        resolve_device("mps")


def test_verify_model_device_accepts_expected_device():
    net = torch.nn.Linear(2, 2)
    assert verify_model_device(net, "cpu") == torch.device("cpu")


def test_verify_model_device_rejects_wrong_placement():
    net = torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="expected cuda:0"):
        verify_model_device(net, "cuda")


class _DummyNet(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.fail = fail
        self.seen_device = None

    def forward(self, x):
        self.seen_device = x.device
        if self.fail:
            raise RuntimeError("CUDA out of memory")
        priors = torch.zeros((x.shape[0], 4672), device=x.device)
        value = torch.zeros((x.shape[0], 1), device=x.device)
        moves_left = torch.zeros((x.shape[0], 1), device=x.device)
        return priors, value, moves_left


def test_inference_inputs_follow_model_device():
    net = _DummyNet()
    infer = _make_infer(net)
    flat = np.zeros(16 * 8 * 8, dtype=np.float32)
    infer(flat, 1)
    assert net.seen_device == torch.device("cpu")


def test_runtime_inference_error_is_not_fallen_back():
    net = _DummyNet(fail=True)
    infer = _make_infer(net)
    flat = np.zeros(16 * 8 * 8, dtype=np.float32)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        infer(flat, 1)
