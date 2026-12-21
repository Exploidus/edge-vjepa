"""Runtime safety layer between the learned planner and an actuator.

A learned planner can be slow, produce NaNs, or be fed a broken sensor frame. ``SafeController`` makes
sure the actuator only ever receives a finite, bounded, rate-limited action, and that anything unexpected
degrades to a safe fallback (hold by default) instead of an exception, a stall or a jump:

* inputs are validated (shape, finite, value range) before planning;
* planning runs under a hard deadline (``max_plan_ms``); a late answer is discarded and the fallback is used,
  and no new plan is started while a late one is still running (no pile-up);
* outputs are checked for NaN/Inf, clipped to ``[-action_limit, action_limit]`` and slew-limited;
* after ``max_consecutive_fallbacks`` fallbacks in a row the controller *trips*: it only emits the fallback
  until an operator calls ``reset()``;
* ``stats()`` exposes counters and latency percentiles for monitoring.

This is a software guard, not a safety certification: a real robot still needs hardware limits and an
independent e-stop.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional, Tuple

import numpy as np
import torch

log = logging.getLogger("edge_vjepa.safety")


@dataclass
class SafetyConfig:
    max_plan_ms: float = 250.0           # hard planning deadline
    action_limit: float = 1.0            # |action| bound (model units)
    slew_limit: float = 0.5              # max change of any action component between consecutive steps
    max_consecutive_fallbacks: int = 5   # then trip until reset()
    state_abs_max: float = 1e3           # sanity bound on proprioceptive state values
    pixel_tolerance: float = 1e-3        # video must lie in [0, 1] +/- tolerance


Fallback = Callable[[torch.Tensor, torch.Tensor], np.ndarray]


class SafeController:
    """Wraps an ``EdgeController``-like object (needs ``cfg``, ``step(...)``)."""

    def __init__(self, controller, config: SafetyConfig | None = None, fallback: Fallback | None = None) -> None:
        self.controller = controller
        self.cfg = controller.cfg
        self.config = config or SafetyConfig()
        action_dim = self.cfg.action_dim
        self.fallback: Fallback = fallback or (lambda s, g: np.zeros(action_dim, dtype=np.float32))
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edge-vjepa-plan")
        self._pending = None
        self._lock = threading.Lock()
        self._last_action = np.zeros(action_dim, dtype=np.float32)
        self._consecutive = 0
        self.tripped = False
        self._counts: Counter = Counter()
        self._latency_ms: Deque[float] = deque(maxlen=1000)

    # ---------------------------------------------------------------- helpers
    def _validate(self, ctx_video, ctx_state, goal_video, goal_state) -> Optional[str]:
        c = self.cfg
        ctx_frames = (c.t_patches // 2) * c.tubelet_size
        fut_frames = c.num_frames - ctx_frames
        expected = {
            "ctx_video": (ctx_video, (1, ctx_frames, c.in_channels, c.img_size, c.img_size)),
            "ctx_state": (ctx_state, (1, ctx_frames, c.state_dim)),
            "goal_video": (goal_video, (1, fut_frames, c.in_channels, c.img_size, c.img_size)),
            "goal_state": (goal_state, (1, fut_frames, c.state_dim)),
        }
        for name, (t, shape) in expected.items():
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != shape:
                return f"bad_shape:{name}"
            if not bool(torch.isfinite(t).all()):
                return f"non_finite:{name}"
        tol = self.config.pixel_tolerance
        for name in ("ctx_video", "goal_video"):
            t = expected[name][0]
            if float(t.min()) < -tol or float(t.max()) > 1.0 + tol:
                return f"out_of_range:{name}"
        for name in ("ctx_state", "goal_state"):
            if float(expected[name][0].abs().max()) > self.config.state_abs_max:
                return f"out_of_range:{name}"
        return None

    def _emit(self, action: np.ndarray, status: str, reason: str, t0: float) -> Tuple[np.ndarray, Dict[str, object]]:
        cfg = self.config
        action = np.clip(np.nan_to_num(np.asarray(action, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
                         -cfg.action_limit, cfg.action_limit)
        action = self._last_action + np.clip(action - self._last_action, -cfg.slew_limit, cfg.slew_limit)
        self._last_action = action.astype(np.float32)
        latency = (time.perf_counter() - t0) * 1000.0
        self._latency_ms.append(latency)
        self._counts[status if status == "ok" else f"fallback:{reason}"] += 1
        if status == "ok":
            self._consecutive = 0
        else:
            self._consecutive += 1
            if self._consecutive >= cfg.max_consecutive_fallbacks and not self.tripped:
                self.tripped = True
                log.error("SafeController tripped after %d consecutive fallbacks (last: %s)", self._consecutive, reason)
        return self._last_action.copy(), {"status": status, "reason": reason, "latency_ms": latency, "tripped": self.tripped}

    # ---------------------------------------------------------------- API
    def act(
        self,
        ctx_video: torch.Tensor,
        ctx_state: torch.Tensor,
        goal_video: torch.Tensor,
        goal_state: torch.Tensor,
        prompt: str | None = None,
        **plan_kwargs,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Return (action, info): a single safe action (model units) and what happened."""
        t0 = time.perf_counter()
        fb = lambda reason: self._emit(self.fallback(ctx_state, goal_state), "fallback", reason, t0)  # noqa: E731

        if self.tripped:
            return fb("tripped")
        bad = self._validate(ctx_video, ctx_state, goal_video, goal_state)
        if bad:
            return fb(f"invalid_input:{bad}")
        with self._lock:
            if self._pending is not None and not self._pending.done():
                return fb("planner_busy")  # a previous, late plan is still computing: never queue another
            self._pending = self._pool.submit(
                self.controller.step, ctx_video, ctx_state, goal_video, goal_state, prompt=prompt, **plan_kwargs
            )
            fut = self._pending
        try:
            chunk, cost = fut.result(timeout=self.config.max_plan_ms / 1000.0)
        except FutureTimeout:
            return fb("deadline")
        except Exception as exc:  # noqa: BLE001 - the actuator must never see a planner exception
            log.exception("planner raised: %s", exc)
            return fb("planner_error")
        chunk_np = np.asarray(chunk.detach().cpu() if isinstance(chunk, torch.Tensor) else chunk, dtype=np.float64)
        if chunk_np.ndim != 2 or chunk_np.shape[1] != self.cfg.action_dim or not np.isfinite(chunk_np).all() \
                or not np.isfinite(cost):
            return fb("non_finite_output")
        return self._emit(chunk_np[0], "ok", "", t0)

    def reset(self) -> None:
        """Operator action after investigating a trip."""
        self._consecutive = 0
        self.tripped = False
        self._last_action = np.zeros_like(self._last_action)

    def stats(self) -> Dict[str, object]:
        lat = sorted(self._latency_ms)
        out: Dict[str, object] = {"tripped": self.tripped, "counts": dict(self._counts), "calls": sum(self._counts.values())}
        if lat:
            out["latency_ms_p50"] = lat[len(lat) // 2]
            out["latency_ms_p99"] = lat[min(len(lat) - 1, int(0.99 * len(lat)))]
        return out

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "SafeController":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
