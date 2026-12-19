"""Latency and VRAM benchmark for Action-Conditioned Edge V-JEPA."""

from __future__ import annotations

import argparse
import time

import torch

from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig


def bench_inference(device_str: str, batch_size: int, use_fp16: bool, iters: int = 100) -> None:
    device = torch.device(device_str)
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).to(device).eval()

    ctx_frames = (cfg.t_patches // 2) * cfg.tubelet_size
    fut_frames = cfg.num_frames - ctx_frames
    ctx_v = torch.randn(1, ctx_frames, cfg.in_channels, cfg.img_size, cfg.img_size, device=device)
    ctx_s = torch.randn(1, ctx_frames, cfg.state_dim, device=device)
    goal_v = torch.randn(1, fut_frames, cfg.in_channels, cfg.img_size, cfg.img_size, device=device)
    goal_s = torch.randn(1, fut_frames, cfg.state_dim, device=device)
    cands = torch.randn(batch_size, fut_frames, cfg.action_dim, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(15):
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_fp16 and device.type == "cuda"):
                _ = model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_fp16 and device.type == "cuda"):
                _ = model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    ms_per_step = (elapsed / iters) * 1000.0
    hz = iters / elapsed
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    prec = "fp16" if (use_fp16 and device.type == "cuda") else "fp32"
    print(
        f"Edge V-JEPA MPC ({device_str}, {prec}, candidates={batch_size}): "
        f"{ms_per_step:.2f} ms/step ({hz:.1f} Hz) | peak_vram={vram_mb:.1f} MB"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    bench_inference("cpu", batch_size=1, use_fp16=False, iters=50)
    if torch.cuda.is_available():
        bench_inference("cuda", batch_size=1, use_fp16=False, iters=args.iters)
        bench_inference("cuda", batch_size=1, use_fp16=True, iters=args.iters)
        bench_inference("cuda", batch_size=16, use_fp16=True, iters=args.iters)


if __name__ == "__main__":
    main()
