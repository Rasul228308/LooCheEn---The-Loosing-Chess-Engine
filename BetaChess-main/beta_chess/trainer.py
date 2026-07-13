"""BetaChess trainer — model compilation, smoothing helpers."""

import torch

from encoding import INPUT_CHANNELS


def compile_model(net, mode="reduce-overhead"):
    """Compile a ChessNet. Returns compiled module or original on failure."""
    if not hasattr(torch, "compile"):
        print("torch.compile is unavailable in this PyTorch build; keeping eager model")
        return net
    try:
        compiled = torch.compile(net, mode=mode)
    except Exception as exc:
        print(f"torch.compile failed during setup: {exc}; keeping eager model")
        return net
    try:
        with torch.inference_mode():
            dummy = torch.randn(1, INPUT_CHANNELS, 8, 8, device=next(net.parameters()).device)
            compiled(dummy)
    except Exception as exc:
        print(f"compiled model failed warm-up; falling back to eager: {exc}")
        return net
    return compiled


def _ema_smooth(data, alpha=0.9):
    smoothed = []
    if not data:
        return smoothed
    s = data[0]
    for x in data:
        s = alpha * s + (1.0 - alpha) * x
        smoothed.append(s)
    return smoothed
