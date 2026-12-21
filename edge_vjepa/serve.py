"""Latent-MPC (CEM) controller and a real closed-loop evaluation on the 2D reach environment.

``run_closed_loop`` actually steps the simulator: each step the controller sees the last observations,
plans an action chunk against the goal observation (end-effector on the green block), executes only the
first action, observes the result and replans. Success means the end-effector gets within
``success_radius`` of the goal block centre within ``max_steps``. A random policy and a scripted
greedy policy (privileged: knows the goal position and arm gain) are available as references.
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, Tuple

import numpy as np
import torch

from edge_vjepa.env import (
    ACTION_SCALE,
    PROMPT_GAINS,
    PROMPTS,
    ReachEnv,
    behavior_action,
    render_goal,
    sample_init_state,
)
from edge_vjepa.export import load_checkpoint
from edge_vjepa.model import encode_prompts
from edge_vjepa.train import wilson_interval


class EdgeController:
    """Latent MPC controller using CEM refinement over action chunks."""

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
        """Return the lowest-cost action chunk (fut_frames, action_dim) seen across CEM iterations and its cost."""
        fut_frames = self.cfg.num_frames - (self.cfg.t_patches // 2) * self.cfg.tubelet_size
        mean = torch.zeros(fut_frames, self.cfg.action_dim, device=self.device)
        std = torch.ones(fut_frames, self.cfg.action_dim, device=self.device) * 0.6

        ctx_v = ctx_video.to(self.device)
        ctx_s = ctx_state.to(self.device)
        goal_v = goal_video.to(self.device)
        goal_s = goal_state.to(self.device)
        text_ids = (
            encode_prompts(prompt, max_len=self.cfg.max_text_len).to(self.device) if prompt else None
        )

        best_action = mean
        best_cost = float("inf")
        for _ in range(max(cem_iters, 1)):
            eps = torch.randn(num_candidates, fut_frames, self.cfg.action_dim, device=self.device)
            cands = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * eps, -1.0, 1.0)
            best_idx, costs = self.model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands, text_ids=text_ids)
            if float(costs[best_idx]) < best_cost:
                best_cost = float(costs[best_idx])
                best_action = cands[best_idx]

            elite_idx = torch.topk(costs, k=min(top_k, num_candidates), largest=False).indices
            elites = cands[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0).clamp(min=0.05)

        return best_action.cpu(), best_cost


def run_closed_loop(
    ctrl: EdgeController | None,
    episodes: int = 20,
    max_steps: int = 30,
    prompt: str = PROMPTS[0],
    seed: int = 7,
    num_candidates: int = 16,
    cem_iters: int = 2,
    policy: str = "model",
    safe: bool = False,
    success_radius: float = 0.08,
    img_size: int = 64,
    num_frames: int = 8,
    tubelet_size: int = 2,
    t_patches: int = 4,
) -> Dict[str, float]:
    """Run ``episodes`` closed-loop episodes with ``policy`` in {"model", "random", "analytic"}."""
    if policy not in ("model", "random", "analytic"):
        raise ValueError(f"unknown policy {policy!r}")
    if policy == "model":
        if ctrl is None:
            raise ValueError("policy='model' needs a controller")
        cfg = ctrl.cfg
        img_size, num_frames, tubelet_size, t_patches = cfg.img_size, cfg.num_frames, cfg.tubelet_size, cfg.t_patches
    if prompt not in PROMPTS:
        raise ValueError(f"prompt must be one of {PROMPTS}")
    gain = PROMPT_GAINS[PROMPTS.index(prompt)]
    ctx_frames = (t_patches // 2) * tubelet_size
    fut_frames = num_frames - ctx_frames

    guard = None
    if policy == "model" and safe:
        from edge_vjepa.safety import SafeController

        guard = SafeController(ctrl)
    successes = 0
    final_d, init_d, latency_ms = [], [], []
    for ep in range(episodes):
        rng = np.random.default_rng(seed + ep)
        init = sample_init_state(rng)
        env = ReachEnv(init, gain=gain, img_size=img_size)
        frames, states = [], []
        f, s = env.observe()
        frames.append(f)
        states.append(s)
        for _ in range(ctx_frames - 1):  # fill the context window with the behaviour policy
            ax, ay = behavior_action(rng, env.ee_x, env.ee_y, env.goal_x, env.goal_y)
            env.step(ax, ay)
            f, s = env.observe()
            frames.append(f)
            states.append(s)
        init_d.append(env.distance_to_goal())

        goal_frame, goal_state = render_goal(init, img_size)
        goal_v = torch.from_numpy(goal_frame)[None, None].repeat(1, fut_frames, 1, 1, 1)
        goal_s = torch.from_numpy(goal_state)[None, None].repeat(1, fut_frames, 1)

        reached = env.distance_to_goal() < success_radius
        for _ in range(max_steps):
            if reached:
                break
            if policy == "model":
                ctx_v = torch.from_numpy(np.stack(frames[-ctx_frames:]))[None]
                ctx_s = torch.from_numpy(np.stack(states[-ctx_frames:]))[None]
                t0 = time.perf_counter()
                if guard is not None:
                    act, _ = guard.act(ctx_v, ctx_s, goal_v, goal_s, prompt=prompt,
                                       num_candidates=num_candidates, cem_iters=cem_iters)
                    ax, ay = (act / ACTION_SCALE).tolist()
                else:
                    chunk, _ = ctrl.step(
                        ctx_v, ctx_s, goal_v, goal_s, num_candidates=num_candidates,
                        cem_iters=cem_iters, prompt=prompt,
                    )
                    ax, ay = (chunk[0].numpy() / ACTION_SCALE).tolist()
                if ctrl.device.type == "cuda":
                    torch.cuda.synchronize()
                latency_ms.append((time.perf_counter() - t0) * 1000.0)
            elif policy == "random":
                ax, ay = rng.uniform(-0.10, 0.10, size=2).tolist()
            else:  # analytic: greedy step toward the goal, knows the gain, ignores the obstacle
                ax = float(np.clip((env.goal_x - env.ee_x) / gain, -0.10, 0.10))
                ay = float(np.clip((env.goal_y - env.ee_y) / gain, -0.10, 0.10))
            env.step(ax, ay)
            f, s = env.observe()
            frames.append(f)
            states.append(s)
            reached = env.distance_to_goal() < success_radius
        final_d.append(env.distance_to_goal())
        successes += int(reached)

    lo, hi = wilson_interval(successes, episodes)
    out = {
        "episodes": float(episodes),
        "success_rate": successes / max(episodes, 1),
        "success_lo": lo,
        "success_hi": hi,
        "mean_final_dist": float(np.mean(final_d)),
        "mean_init_dist": float(np.mean(init_d)),
    }
    if guard is not None:
        out["fallback_steps"] = float(sum(v for k, v in guard.stats()["counts"].items() if k.startswith("fallback")))
        guard.close()
    if latency_ms:
        out["plan_ms_mean"] = float(np.mean(latency_ms))
        out["plan_ms_p99"] = float(np.percentile(latency_ms, 99))
    return out


def _fmt(name: str, m: Dict[str, float]) -> str:
    line = (
        f"{name:9s} success={m['success_rate']:.2f} [{m['success_lo']:.2f}, {m['success_hi']:.2f}] "
        f"final_dist={m['mean_final_dist']:.3f} (start {m['mean_init_dist']:.3f})"
    )
    if "plan_ms_mean" in m:
        line += f" | plan {m['plan_ms_mean']:.1f} ms/step (p99 {m['plan_ms_p99']:.1f})"
    return line


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop evaluation of the Edge V-JEPA latent MPC controller.")
    parser.add_argument("--checkpoint", type=str, default="artifacts/edge_vjepa.pt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--prompt", type=str, default=PROMPTS[0], choices=PROMPTS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--safe", action="store_true", help="run the model policy through SafeController (deadline, validation, slew limit, fallback)")
    parser.add_argument("--no-baselines", action="store_true", help="skip the random/analytic reference policies")
    args = parser.parse_args()

    ctrl = EdgeController(args.checkpoint, device_str=args.device)
    kw = dict(episodes=args.episodes, max_steps=args.max_steps, prompt=args.prompt, seed=args.seed)
    print(f"closed loop on the 2D reach env: {args.episodes} episodes, <= {args.max_steps} steps, prompt={args.prompt!r}")
    print(_fmt("model", run_closed_loop(ctrl, policy="model", safe=args.safe, **kw)))
    if not args.no_baselines:
        for name in ("random", "analytic"):
            print(_fmt(name, run_closed_loop(None, policy=name, **kw)))


if __name__ == "__main__":
    main()
