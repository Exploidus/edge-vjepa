"""Latency and VRAM benchmark for Action-Conditioned Edge V-JEPA latent planning.

Times ``EdgeVJEPA.plan_mpc`` (one planning call = one ranking of K candidates) with random inputs, and
reports mean/p50/p99 per call. Random weights and inputs are fine for timing; accuracy is measured by
``edge_vjepa.train`` / ``edge_vjepa.serve``. Always record the hardware line printed first.
"""

from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import torch

from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig


def system_info() -> str:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    return (
        f"torch {torch.__version__} | {platform.system()} {platform.release()} | {platform.machine()} | "
        f"cpu threads={torch.get_num_threads()} | {gpu}"
    )


def bench_inference(device_str: str, batch_size: int, use_fp16: bool, iters: int = 100) -> None:
    device = torch.device(device_str)
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    ctx_frames = (cfg.t_patches // 2) * cfg.tubelet_size
    fut_frames = cfg.num_frames - ctx_frames
    ctx_v = torch.randn(1, ctx_frames, cfg.in_channels, cfg.img_size, cfg.img_size, device=device)
    ctx_s = torch.randn(1, ctx_frames, cfg.state_dim, device=device)
    goal_v = torch.randn(1, fut_frames, cfg.in_channels, cfg.img_size, cfg.img_size, device=device)
    goal_s = torch.randn(1, fut_frames, cfg.state_dim, device=device)
    cands = torch.randn(batch_size, fut_frames, cfg.action_dim, device=device)
    amp = use_fp16 and device.type == "cuda"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    lat_ms = []
    with torch.no_grad():
        for _ in range(15):
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
                model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(iters):
            t0 = time.perf_counter()
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
                model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands)  # returns an int: already synchronised
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    p50, p99 = np.percentile(lat_ms, [50, 99])
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    prec = "fp16" if amp else "fp32"
    print(
        f"plan_mpc ({device_str}, {prec}, candidates={batch_size}, {n_params:.1f}M params): "
        f"mean={np.mean(lat_ms):.2f} ms p50={p50:.2f} ms p99={p99:.2f} ms | peak_vram={vram_mb:.1f} MB"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    print(system_info())
    bench_inference("cpu", batch_size=16, use_fp16=False, iters=min(args.iters, 50))
    if torch.cuda.is_available():
        bench_inference("cuda", batch_size=16, use_fp16=False, iters=args.iters)
        bench_inference("cuda", batch_size=16, use_fp16=True, iters=args.iters)
        bench_inference("cuda", batch_size=1, use_fp16=False, iters=args.iters)


if __name__ == "__main__":
    main()
