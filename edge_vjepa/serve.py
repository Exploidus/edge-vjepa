"""Closed-loop Edge V-JEPA robot controller (CEM / MPC latent planning)."""

from __future__ import annotations

import argparse
import time
from typing import Tuple

import torch

from edge_vjepa.env import RoboticsVideoDataset
from edge_vjepa.export import load_checkpoint
from edge_vjepa.model import encode_prompts


class EdgeController:
    """Real-time closed-loop latent MPC controller using CEM refinement."""

    def __init__(self, checkpoint_path: str, device_str: str = "auto") -> None:
        self.device = torch.device(
            "cuda" if (device_str == "auto" and torch.cuda.is_available()) else
            ("cpu" if device_str == "auto" else device_str)
        )
        self.model, self.metrics = load_checkpoint(checkpoint_path, device=self.device)
        self.cfg = self.model.cfg

    @torch.no_grad()
    def step(
        self,
        ctx_video: torch.Tensor,
        ctx_state: torch.Tensor,
        goal_video: torch.Tensor,
        goal_state: torch.Tensor,
        num_candidates: int = 16,
        cem_iters: int = 2,
        top_k: int = 4,
        prompt: str | None = None,
    ) -> Tuple[torch.Tensor, float]:
        """Return the best next action chunk (fut_frames, action_dim) and latent cost."""
        fut_frames = self.cfg.num_frames - (self.cfg.t_patches // 2) * self.cfg.tubelet_size
        mean = torch.zeros(fut_frames, self.cfg.action_dim, device=self.device)
        std = torch.ones(fut_frames, self.cfg.action_dim, device=self.device) * 0.6

        ctx_v = ctx_video.to(self.device)
        ctx_s = ctx_state.to(self.device)
        goal_v = goal_video.to(self.device)
        goal_s = goal_state.to(self.device)
        text_ids = (
            encode_prompts(prompt, max_len=self.cfg.max_text_len).to(self.device)
            if prompt
            else None
        )

        best_action = mean
        best_cost = float("inf")
        for _ in range(max(cem_iters, 1)):
            eps = torch.randn(num_candidates, fut_frames, self.cfg.action_dim, device=self.device)
            cands = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * eps, -1.0, 1.0)
            best_idx, costs = self.model.plan_mpc(
                ctx_v, ctx_s, goal_v, goal_s, cands, text_ids=text_ids
            )
            best_action = cands[best_idx]
            best_cost = float(costs[best_idx].item())

            elite_idx = torch.topk(costs, k=min(top_k, num_candidates), largest=False).indices
            elites = cands[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0).clamp(min=0.05)

        return best_action.cpu(), best_cost


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop Edge V-JEPA controller benchmark.")
    parser.add_argument("--checkpoint", type=str, default="artifacts/edge_vjepa.pt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--prompt", type=str, default="reach green block avoid red obstacle")
    args = parser.parse_args()

    ctrl = EdgeController(args.checkpoint, device_str=args.device)
    ds = RoboticsVideoDataset(num_episodes=16, num_frames=ctrl.cfg.num_frames, img_size=ctrl.cfg.img_size, seed=7)
    ctx_frames = (ctrl.cfg.t_patches // 2) * ctrl.cfg.tubelet_size

    video, state, _ = ds[0]
    ctx_v = video[:ctx_frames].unsqueeze(0)
    ctx_s = state[:ctx_frames].unsqueeze(0)
    goal_v = video[ctx_frames:].unsqueeze(0)
    goal_s = state[ctx_frames:].unsqueeze(0)

    # Warmup
    _, _ = ctrl.step(ctx_v, ctx_s, goal_v, goal_s, prompt=args.prompt)
    if ctrl.device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    last_cost = 0.0
    for i in range(args.steps):
        v, s, _ = ds[i % len(ds)]
        _, last_cost = ctrl.step(
            v[:ctx_frames].unsqueeze(0),
            s[:ctx_frames].unsqueeze(0),
            v[ctx_frames:].unsqueeze(0),
            s[ctx_frames:].unsqueeze(0),
            prompt=args.prompt,
        )
    if ctrl.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(
        f"EdgeController closed-loop CEM ({ctrl.device.type}, {args.steps} steps): "
        f"{(elapsed / args.steps) * 1000.0:.2f} ms/step ({args.steps / elapsed:.1f} Hz) | last_cost={last_cost:.4f}"
    )


if __name__ == "__main__":
    main()
