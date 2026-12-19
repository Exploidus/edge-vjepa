"""Robotics tabletop reaching environment and video-action trajectory dataset."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def render_frame(
    ee_x: float,
    ee_y: float,
    goal_x: float,
    goal_y: float,
    obs_x: float,
    obs_y: float,
    img_size: int = 64,
) -> np.ndarray:
    """Render a crisp 3-channel (3, H, W) robotics tabletop observation."""
    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32) / float(img_size - 1)
    img = np.full((3, img_size, img_size), 0.08, dtype=np.float32)

    # Subtle tabletop grid
    grid = ((np.arange(img_size) % 16) == 0).astype(np.float32)
    img[0] += 0.03 * grid[:, None]
    img[1] += 0.03 * grid[None, :]

    # Green goal block
    goal_mask = (np.abs(xx - goal_x) < 0.08) & (np.abs(yy - goal_y) < 0.08)
    img[0, goal_mask] = 0.15
    img[1, goal_mask] = 0.85
    img[2, goal_mask] = 0.25

    # Red obstacle cylinder
    obs_mask = ((xx - obs_x) ** 2 + (yy - obs_y) ** 2) < (0.075 ** 2)
    img[0, obs_mask] = 0.90
    img[1, obs_mask] = 0.15
    img[2, obs_mask] = 0.15

    # Blue/cyan robotic end-effector + arm link from (0.5, 0.95)
    ee_mask = ((xx - ee_x) ** 2 + (yy - ee_y) ** 2) < (0.065 ** 2)
    img[0, ee_mask] = 0.20
    img[1, ee_mask] = 0.65
    img[2, ee_mask] = 0.95

    return img


def rollout_trajectory(
    rng: np.random.Generator,
    num_frames: int = 8,
    img_size: int = 64,
    fixed_actions: np.ndarray | None = None,
    init_state: Tuple[float, float, float, float, float, float] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a single robotics trajectory with collision clamping."""
    if init_state is None:
        ee_x = float(rng.uniform(0.20, 0.80))
        ee_y = float(rng.uniform(0.20, 0.80))
        goal_x = float(rng.uniform(0.20, 0.80))
        goal_y = float(rng.uniform(0.20, 0.80))
        obs_x = float(rng.uniform(0.25, 0.75))
        obs_y = float(rng.uniform(0.25, 0.75))
    else:
        ee_x, ee_y, goal_x, goal_y, obs_x, obs_y = init_state

    frames = []
    states = []
    actions = []
    vx, vy = 0.0, 0.0

    for t in range(num_frames):
        if t == 0:
            ax, ay = 0.0, 0.0
        elif fixed_actions is not None:
            ax, ay = float(fixed_actions[t, 0]), float(fixed_actions[t, 1])
        else:
            # Mix goal-directed and exploratory actions so predictor learns true action causality
            if rng.random() < 0.65:
                dx, dy = goal_x - ee_x, goal_y - ee_y
                norm = max(np.hypot(dx, dy), 1e-4)
                ax = float(np.clip(0.08 * dx / norm + rng.normal(0.0, 0.02), -0.10, 0.10))
                ay = float(np.clip(0.08 * dy / norm + rng.normal(0.0, 0.02), -0.10, 0.10))
            else:
                ax = float(rng.uniform(-0.10, 0.10))
                ay = float(rng.uniform(-0.10, 0.10))

        nx = float(np.clip(ee_x + ax, 0.08, 0.92))
        ny = float(np.clip(ee_y + ay, 0.08, 0.92))
        # Obstacle repulsion / collision check
        if np.hypot(nx - obs_x, ny - obs_y) < 0.12:
            nx, ny = ee_x, ee_y
        vx, vy = nx - ee_x, ny - ee_y
        ee_x, ee_y = nx, ny

        frames.append(render_frame(ee_x, ee_y, goal_x, goal_y, obs_x, obs_y, img_size=img_size))
        states.append([ee_x, ee_y, vx * 10.0, vy * 10.0])
        actions.append([ax * 10.0, ay * 10.0])

    return (
        np.stack(frames, axis=0).astype(np.float32),
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
    )


class RoboticsVideoDataset(Dataset):
    """Generates (video, state, actions[, prompt]) trajectories for Edge V-JEPA training."""

    def __init__(
        self,
        num_episodes: int = 1024,
        num_frames: int = 8,
        img_size: int = 64,
        seed: int = 42,
        return_prompt: bool = False,
    ) -> None:
        super().__init__()
        self.return_prompt = return_prompt
        rng = np.random.default_rng(seed)
        vids, sts, acts, prompts = [], [], [], []
        for idx in range(num_episodes):
            v, s, a = rollout_trajectory(rng, num_frames=num_frames, img_size=img_size)
            vids.append(v)
            sts.append(s)
            acts.append(a)
            prompts.append(
                "reach green block avoid red obstacle"
                if idx % 2 == 0
                else "move arm smoothly to target"
            )
        self.video = torch.from_numpy(np.stack(vids, axis=0))
        self.state = torch.from_numpy(np.stack(sts, axis=0))
        self.actions = torch.from_numpy(np.stack(acts, axis=0))
        self.prompts = prompts

    def __len__(self) -> int:
        return self.video.size(0)

    def __getitem__(self, idx: int):
        if self.return_prompt:
            return self.video[idx], self.state[idx], self.actions[idx], self.prompts[idx]
        return self.video[idx], self.state[idx], self.actions[idx]


class EpisodeDataset(Dataset):
    """Loads real robot episodes from a .npz file or directory of .npz files.

    Each .npz file must contain:
      - video: (T, C, H, W) float32 or (T, H, W, C) uint8/float32
      - state: (T, state_dim) float32
      - actions: (T, action_dim) float32
    """

    def __init__(
        self,
        path: str,
        num_frames: int = 8,
        img_size: int = 64,
        stride: int = 2,
    ) -> None:
        super().__init__()
        from pathlib import Path
        import torch.nn.functional as F

        p = Path(path)
        files = sorted(p.glob("*.npz")) if p.is_dir() else [p]
        if not files or not files[0].exists():
            raise FileNotFoundError(f"No .npz episode files found at: {path}")

        vids, sts, acts = [], [], []
        for fpath in files:
            with np.load(fpath) as data:
                v = data["video"]
                s = np.asarray(data["state"], dtype=np.float32)
                a = np.asarray(data["actions"], dtype=np.float32)

            if v.ndim != 4:
                raise ValueError(f"Expected 4D video in {fpath}, got {v.shape}")
            # Convert (T, H, W, C) -> (T, C, H, W)
            if v.shape[-1] in (1, 3, 4) and v.shape[1] not in (1, 3, 4):
                v = np.transpose(v, (0, 3, 1, 2))
            v_t = torch.from_numpy(np.ascontiguousarray(v)).float()
            if v_t.max() > 1.0:
                v_t = v_t / 255.0
            if v_t.shape[-2:] != (img_size, img_size):
                v_t = F.interpolate(v_t, size=(img_size, img_size), mode="bilinear", align_corners=False)

            s_t = torch.from_numpy(s)
            a_t = torch.from_numpy(a)
            t_len = v_t.size(0)
            if t_len < num_frames:
                continue
            for start in range(0, t_len - num_frames + 1, max(stride, 1)):
                vids.append(v_t[start : start + num_frames])
                sts.append(s_t[start : start + num_frames])
                acts.append(a_t[start : start + num_frames])

        if not vids:
            raise ValueError(f"No sequences of length {num_frames} found in {path}")

        self.video = torch.stack(vids, dim=0)
        self.state = torch.stack(sts, dim=0)
        self.actions = torch.stack(acts, dim=0)

    def __len__(self) -> int:
        return self.video.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.video[idx], self.state[idx], self.actions[idx]
