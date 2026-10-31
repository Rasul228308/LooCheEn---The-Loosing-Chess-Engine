import json
import statistics
import time

import torch

from beta_chess.model import ChessNet

torch.manual_seed(0)
net = ChessNet().eval().cuda()

out = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda}

# --- pure forward + D2H (emulates the infer callback payload) ---------------
for batch in (1, 4, 16, 64):
    x = torch.randn(batch, 16, 8, 8, device="cuda")
    for _ in range(10):
        with torch.inference_mode():
            net(x)
    torch.cuda.synchronize()
    walls = []
    fwd_ev = []
    for _ in range(30):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            priors, value, _ = net(x)
        end.record()
        # D2H exactly like _make_infer: priors then q/value, both force sync
        priors.detach().cpu().numpy()
        value.detach().cpu().numpy()
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t0) * 1000.0)
        fwd_ev.append(start.elapsed_time(end))
    out[f"cuda_b{batch}"] = {
        "wall_median_ms": round(statistics.median(walls), 3),
        "wall_min_ms": round(min(walls), 3),
        "event_median_ms": round(statistics.median(fwd_ev), 3),
        "per_sample_ms": round(statistics.median(walls) / batch, 3),
        "samples_per_s": round(1000.0 * batch / statistics.median(walls), 1),
    }

# --- CPU forward reference ---------------------------------------------------
net_cpu = ChessNet().eval()
net_cpu.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
x_cpu = torch.randn(16, 16, 8, 8)
for _ in range(5):
    with torch.inference_mode():
        net_cpu(x_cpu)
walls = []
for _ in range(20):
    t0 = time.perf_counter()
    with torch.inference_mode():
        net_cpu(x_cpu)
    walls.append((time.perf_counter() - t0) * 1000.0)
out["cpu_b16"] = {"wall_median_ms": round(statistics.median(walls), 3), "threads": torch.get_num_threads()}

# --- launch overhead ---------------------------------------------------------
one = torch.zeros(1, device="cuda")
for _ in range(20):
    one.add_(1)
torch.cuda.synchronize()
sync_ms = []
for _ in range(200):
    t0 = time.perf_counter()
    one.add_(1)
    torch.cuda.synchronize()
    sync_ms.append((time.perf_counter() - t0) * 1000.0)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(200):
    one.add_(1)
torch.cuda.synchronize()
batched_ms = (time.perf_counter() - t0) * 1000.0
out["launch"] = {
    "sync_per_op_median_ms": round(statistics.median(sync_ms), 4),
    "async_200_ops_total_ms": round(batched_ms, 3),
    "async_per_op_ms": round(batched_ms / 200.0, 4),
}

print(json.dumps(out, indent=1))
