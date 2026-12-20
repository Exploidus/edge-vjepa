"""2D tabletop reaching environment and video-action trajectory datasets.

State layout: ``[ee_x, ee_y, prev_vx * 10, prev_vy * 10]``. The velocity channels hold the *previous*
step's displacement, i.e. what a real proprioceptive sensor reports before the new command acts. (They
used to hold the current displacement, which equals the commanded action and made the action trivially
readable from the future state.)

The two training prompts change the dynamics: "move arm smoothly to target" drives the arm at half
gain (``PROMPT_GAINS``), so the text is informative about the future, and its effect can be ablated.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


PROMPTS = ("reach green block avoid red obstacle", "move arm smoothly to target")
PROMPT_GAINS = (1.0, 0.5)
ACTION_SCALE = 10.0  # dataset/model actions are raw displacements * ACTION_SCALE (so |a| <= 1)
InitState = Tuple[float, float, float, float, float, float]  # ee_x, ee_y, goal_x, goal_y, obs_x, obs_y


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


def sample_init_state(rng: np.random.Generator) -> InitState:
    ee_x = float(rng.uniform(0.20, 0.80))
    ee_y = float(rng.uniform(0.20, 0.80))
    goal_x = float(rng.uniform(0.20, 0.80))
    goal_y = float(rng.uniform(0.20, 0.80))
    obs_x = float(rng.uniform(0.25, 0.75))
    obs_y = float(rng.uniform(0.25, 0.75))
    return ee_x, ee_y, goal_x, goal_y, obs_x, obs_y


def behavior_action(
    rng: np.random.Generator, ee_x: float, ee_y: float, goal_x: float, goal_y: float
) -> Tuple[float, float]:
    """Behaviour policy: 65% noisy goal-directed, 35% exploratory (raw units, |a| <= 0.1)."""
    if rng.random() < 0.65:
        dx, dy = goal_x - ee_x, goal_y - ee_y
        norm = max(np.hypot(dx, dy), 1e-4)
        ax = float(np.clip(0.08 * dx / norm + rng.normal(0.0, 0.02), -0.10, 0.10))
        ay = float(np.clip(0.08 * dy / norm + rng.normal(0.0, 0.02), -0.10, 0.10))
    else:
        ax = float(rng.uniform(-0.10, 0.10))
        ay = float(rng.uniform(-0.10, 0.10))
    return ax, ay


def physics_step(
    ee_x: float, ee_y: float, ax: float, ay: float, obs_x: float, obs_y: float, gain: float = 1.0
) -> Tuple[float, float]:
    """Apply a raw action with workspace clamping and obstacle collision (blocked moves do not move)."""
    nx = float(np.clip(ee_x + gain * ax, 0.08, 0.92))
    ny = float(np.clip(ee_y + gain * ay, 0.08, 0.92))
    if np.hypot(nx - obs_x, ny - obs_y) < 0.12:
        nx, ny = ee_x, ee_y
    return nx, ny


def rollout_trajectory(
    rng: np.random.Generator,
    num_frames: int = 8,
    img_size: int = 64,
    fixed_actions: np.ndarray | None = None,
    init_state: InitState | None = None,
    gain: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one trajectory. ``fixed_actions`` (T, 2) are raw units; row 0 is ignored (t=0 is a no-op)."""
    if init_state is None:
        init_state = sample_init_state(rng)
    ee_x, ee_y, goal_x, goal_y, obs_x, obs_y = init_state

    frames, states, actions = [], [], []
    prev_vx, prev_vy = 0.0, 0.0

    for t in range(num_frames):
        if t == 0:
            ax, ay = 0.0, 0.0
        elif fixed_actions is not None:
            ax, ay = float(fixed_actions[t, 0]), float(fixed_actions[t, 1])
        else:
            ax, ay = behavior_action(rng, ee_x, ee_y, goal_x, goal_y)

        nx, ny = physics_step(ee_x, ee_y, ax, ay, obs_x, obs_y, gain)
        vx, vy = nx - ee_x, ny - ee_y
        ee_x, ee_y = nx, ny

        frames.append(render_frame(ee_x, ee_y, goal_x, goal_y, obs_x, obs_y, img_size=img_size))
        states.append([ee_x, ee_y, prev_vx * ACTION_SCALE, prev_vy * ACTION_SCALE])
        actions.append([ax * ACTION_SCALE, ay * ACTION_SCALE])
        prev_vx, prev_vy = vx, vy

    return (
        np.stack(frames, axis=0).astype(np.float32),
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
    )


def simulate_final_position(
    init_state: InitState, actions_raw: np.ndarray, gain: float = 1.0
) -> Tuple[float, float]:
    """Physics-only rollout (no rendering); same action convention as ``rollout_trajectory``."""
    ee_x, ee_y, _, _, obs_x, obs_y = init_state
    for t in range(1, len(actions_raw)):
        ee_x, ee_y = physics_step(ee_x, ee_y, float(actions_raw[t, 0]), float(actions_raw[t, 1]), obs_x, obs_y, gain)
    return ee_x, ee_y


def render_goal(init_state: InitState, img_size: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Goal observation: the end-effector sitting on the green block. Returns (frame, state)."""
    _, _, goal_x, goal_y, obs_x, obs_y = init_state
    frame = render_frame(goal_x, goal_y, goal_x, goal_y, obs_x, obs_y, img_size=img_size)
    return frame, np.asarray([goal_x, goal_y, 0.0, 0.0], dtype=np.float32)


class ReachEnv:
    """Stateful single-episode environment mirroring ``rollout_trajectory`` (for closed-loop control)."""

    def __init__(self, init_state: InitState, gain: float = 1.0, img_size: int = 64) -> None:
        self.init_state = init_state
        self.ee_x, self.ee_y, self.goal_x, self.goal_y, self.obs_x, self.obs_y = init_state
        self.gain = gain
        self.img_size = img_size
        self._prev_v = (0.0, 0.0)   # displacement of the last executed step
        self._obs_v = (0.0, 0.0)    # velocity reported in the current observation (one step stale)

    def distance_to_goal(self) -> float:
        return float(np.hypot(self.ee_x - self.goal_x, self.ee_y - self.goal_y))

    def observe(self) -> Tuple[np.ndarray, np.ndarray]:
        frame = render_frame(
            self.ee_x, self.ee_y, self.goal_x, self.goal_y, self.obs_x, self.obs_y, img_size=self.img_size
        )
        state = np.asarray(
            [self.ee_x, self.ee_y, self._obs_v[0] * ACTION_SCALE, self._obs_v[1] * ACTION_SCALE],
            dtype=np.float32,
        )
        return frame, state

    def step(self, ax: float, ay: float) -> None:
        """Execute a raw action (|a| <= 0.1 per axis)."""
        nx, ny = physics_step(self.ee_x, self.ee_y, ax, ay, self.obs_x, self.obs_y, self.gain)
        self._obs_v = self._prev_v
        self._prev_v = (nx - self.ee_x, ny - self.ee_y)
        self.ee_x, self.ee_y = nx, ny


class RoboticsVideoDataset(Dataset):
    """Generates (video, state, actions[, prompt]) trajectories for Edge V-JEPA training.

    Extra attributes (used by the planning evaluation): ``init_state`` (N, 6), ``gain`` (N,),
    ``prompts`` (list[str]).
    """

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
        self.img_size = img_size
        rng = np.random.default_rng(seed)
        vids, sts, acts, prompts, inits, gains = [], [], [], [], [], []
        for idx in range(num_episodes):
            init = sample_init_state(rng)
            gain = PROMPT_GAINS[idx % 2]
            v, s, a = rollout_trajectory(
                rng, num_frames=num_frames, img_size=img_size, init_state=init, gain=gain
            )
            vids.append(v)
            sts.append(s)
            acts.append(a)
            prompts.append(PROMPTS[idx % 2])
            inits.append(init)
            gains.append(gain)
        self.video = torch.from_numpy(np.stack(vids, axis=0))
        self.state = torch.from_numpy(np.stack(sts, axis=0))
        self.actions = torch.from_numpy(np.stack(acts, axis=0))
        self.prompts = prompts
        self.init_state = np.asarray(inits, dtype=np.float64)
        self.gain = np.asarray(gains, dtype=np.float64)

    def __len__(self) -> int:
        return self.video.size(0)

    def __getitem__(self, idx: int):
        if self.return_prompt:
            return self.video[idx], self.state[idx], self.actions[idx], self.prompts[idx]
        return self.video[idx], self.state[idx], self.actions[idx]


def _to_tchw(v: np.ndarray, in_channels: int, where: str) -> np.ndarray:
    if v.ndim != 4:
        raise ValueError(f"{where}: expected a 4D video, got shape {v.shape}")
    if 0 in v.shape:
        raise ValueError(f"{where}: empty video of shape {v.shape}")
    if v.shape[1] == in_channels:  # (T, C, H, W)
        return v
    if v.shape[-1] == in_channels:  # (T, H, W, C)
        return np.transpose(v, (0, 3, 1, 2))
    raise ValueError(f"{where}: no channel axis of size {in_channels} in video shape {v.shape}")


class EpisodeDataset(Dataset):
    """Loads real robot episodes from a .npz file or a directory of .npz files.

    Each .npz must contain ``video`` (T, C, H, W) or (T, H, W, C) as uint8 (0-255) or float in [0, 1],
    ``state`` (T, state_dim) and ``actions`` (T, action_dim), all finite. Anything else raises
    ``ValueError`` with the offending file named. ``actions`` must use the same units as training
    (raw displacement * 10, roughly within [-1, 1]).

    Attributes:
        episode_ids: per-window index of the source file, for episode-level train/val splits.
    """

    def __init__(
        self,
        path: str,
        num_frames: int = 8,
        img_size: int = 64,
        stride: int = 2,
        state_dim: int = 4,
        action_dim: int = 2,
        in_channels: int = 3,
        max_bytes: int = 8 * 1024**3,
    ) -> None:
        super().__init__()
        import zipfile
        from pathlib import Path

        import torch.nn.functional as F

        p = Path(path)
        files = sorted(p.glob("*.npz")) if p.is_dir() else [p]
        files = [f for f in files if f.exists()]
        if not files:
            raise FileNotFoundError(f"No .npz episode files found at: {path}")

        vids, sts, acts, ep_ids = [], [], [], []
        for ep, fpath in enumerate(files):
            where = str(fpath)
            try:
                data = np.load(fpath, allow_pickle=False)
            except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
                raise ValueError(f"{where}: unreadable .npz ({exc})") from exc
            with data:
                missing = [k for k in ("video", "state", "actions") if k not in data.files]
                if missing:
                    raise ValueError(f"{where}: missing arrays {missing}")
                try:
                    v, s, a = data["video"], data["state"], data["actions"]
                except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
                    raise ValueError(f"{where}: unreadable array ({exc})") from exc

            v = _to_tchw(v, in_channels, where)
            t_len = v.shape[0]
            if v.dtype == np.uint8:
                v_t = torch.from_numpy(np.ascontiguousarray(v)).float() / 255.0
            elif np.issubdtype(v.dtype, np.floating):
                v_t = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
                if not bool(torch.isfinite(v_t).all()):
                    raise ValueError(f"{where}: video contains NaN or infinite values")
                if float(v_t.min()) < -1e-6 or float(v_t.max()) > 1.0 + 1e-6:
                    raise ValueError(
                        f"{where}: float video must lie in [0, 1]; store frames as uint8 or divide by 255"
                    )
            else:
                raise ValueError(f"{where}: unsupported video dtype {v.dtype}")

            for name, arr, dim in (("state", s, state_dim), ("actions", a, action_dim)):
                if arr.ndim != 2 or arr.shape != (t_len, dim):
                    raise ValueError(f"{where}: {name} must have shape ({t_len}, {dim}), got {arr.shape}")
                if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
                    raise ValueError(f"{where}: {name} contains non-numeric or non-finite values")

            if v_t.shape[-2:] != (img_size, img_size):
                v_t = F.interpolate(v_t, size=(img_size, img_size), mode="bilinear", align_corners=False)
            s_t = torch.from_numpy(np.asarray(s, dtype=np.float32))
            a_t = torch.from_numpy(np.asarray(a, dtype=np.float32))
            for start in range(0, t_len - num_frames + 1, max(stride, 1)):
                vids.append(v_t[start : start + num_frames])
                sts.append(s_t[start : start + num_frames])
                acts.append(a_t[start : start + num_frames])
                ep_ids.append(ep)
            if vids and len(vids) * vids[0].numel() * 4 > max_bytes:
                raise ValueError(f"{path}: windows would need more than {max_bytes} bytes in memory")

        if not vids:
            raise ValueError(f"No sequences of length {num_frames} found in {path}")

        self.video = torch.stack(vids, dim=0)
        self.state = torch.stack(sts, dim=0)
        self.actions = torch.stack(acts, dim=0)
        self.episode_ids = ep_ids

    def __len__(self) -> int:
        return self.video.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.video[idx], self.state[idx], self.actions[idx]
