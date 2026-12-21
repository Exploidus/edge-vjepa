"""SafeController: the actuator must only ever see finite, bounded, rate-limited actions."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from edge_vjepa.model import EdgeVJEPAConfig
from edge_vjepa.safety import SafeController, SafetyConfig

CFG = EdgeVJEPAConfig()


class FakeController:
    cfg = CFG

    def __init__(self, action=0.4, cost=0.1, delay=0.0, raises=False):
        self.action, self.cost, self.delay, self.raises, self.calls = action, cost, delay, raises, 0

    def step(self, *args, **kwargs):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.raises:
            raise RuntimeError("boom")
        return torch.full((4, CFG.action_dim), self.action), self.cost


def inputs(**over):
    d = dict(
        ctx_video=torch.rand(1, 4, 3, 64, 64), ctx_state=torch.zeros(1, 4, CFG.state_dim),
        goal_video=torch.rand(1, 4, 3, 64, 64), goal_state=torch.zeros(1, 4, CFG.state_dim),
    )
    d.update(over)
    return d


def test_happy_path_and_slew_limit():
    with SafeController(FakeController(action=1.0), SafetyConfig(slew_limit=0.3)) as sc:
        a1, i1 = sc.act(**inputs())
        a2, i2 = sc.act(**inputs())
        assert i1["status"] == "ok" and np.allclose(a1, 0.3) and np.allclose(a2, 0.6)  # ramps, no jump
        assert sc.stats()["counts"] == {"ok": 2}


def test_actions_are_clipped():
    with SafeController(FakeController(action=7.0), SafetyConfig(slew_limit=100.0)) as sc:
        a, _ = sc.act(**inputs())
        assert np.all(np.abs(a) <= 1.0)


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"ctx_video": torch.rand(1, 3, 3, 64, 64)}, "bad_shape:ctx_video"),
        ({"ctx_state": torch.full((1, 4, CFG.state_dim), float("nan"))}, "non_finite:ctx_state"),
        ({"goal_video": torch.rand(1, 4, 3, 64, 64) * 5}, "out_of_range:goal_video"),
        ({"ctx_state": torch.full((1, 4, CFG.state_dim), 1e9)}, "out_of_range:ctx_state"),
        ({"ctx_video": "not a tensor"}, "bad_shape:ctx_video"),
    ],
)
def test_invalid_inputs_fall_back_without_calling_the_planner(override, reason):
    fake = FakeController()
    with SafeController(fake) as sc:
        a, info = sc.act(**inputs(**override))
        assert info["status"] == "fallback" and info["reason"] == f"invalid_input:{reason}"
        assert np.allclose(a, 0.0) and fake.calls == 0


def test_non_finite_planner_output_falls_back():
    with SafeController(FakeController(action=float("nan"))) as sc:
        a, info = sc.act(**inputs())
        assert info["reason"] == "non_finite_output" and np.all(np.isfinite(a))
    with SafeController(FakeController(cost=float("inf"))) as sc:
        assert sc.act(**inputs())[1]["reason"] == "non_finite_output"


def test_planner_exception_never_reaches_the_actuator():
    with SafeController(FakeController(raises=True)) as sc:
        a, info = sc.act(**inputs())
        assert info["reason"] == "planner_error" and np.allclose(a, 0.0)


def test_deadline_and_no_pileup():
    fake = FakeController(delay=0.4)
    with SafeController(fake, SafetyConfig(max_plan_ms=50, max_consecutive_fallbacks=100)) as sc:
        t0 = time.perf_counter()
        _, i1 = sc.act(**inputs())
        assert i1["reason"] == "deadline" and time.perf_counter() - t0 < 0.3  # returned on time
        _, i2 = sc.act(**inputs())
        assert i2["reason"] == "planner_busy" and fake.calls == 1  # no second plan queued behind the late one
        time.sleep(0.5)
        _, i3 = sc.act(**inputs())  # late plan finished; the controller recovers (but this one is late too)
        assert fake.calls == 2 and i3["reason"] == "deadline"


def test_trips_after_consecutive_failures_and_resets():
    fake = FakeController(raises=True)
    with SafeController(fake, SafetyConfig(max_consecutive_fallbacks=3)) as sc:
        for _ in range(3):
            sc.act(**inputs())
        assert sc.tripped
        calls = fake.calls
        a, info = sc.act(**inputs())
        assert info["reason"] == "tripped" and fake.calls == calls and np.allclose(a, 0.0)
        fake.raises = False
        sc.reset()
        assert sc.act(**inputs())[1]["status"] == "ok"
        stats = sc.stats()
        assert stats["counts"]["fallback:tripped"] == 1 and not stats["tripped"] and "latency_ms_p99" in stats


def test_custom_fallback_is_slew_limited():
    with SafeController(FakeController(raises=True), SafetyConfig(slew_limit=0.2),
                        fallback=lambda s, g: np.array([1.0, -1.0], dtype=np.float32)) as sc:
        a, _ = sc.act(**inputs())
        assert np.allclose(a, [0.2, -0.2])


def test_closed_loop_with_guard_on_a_real_model(tmp_path):
    from edge_vjepa.export import save_checkpoint
    from edge_vjepa.model import EdgeVJEPA
    from edge_vjepa.serve import EdgeController, run_closed_loop

    path = save_checkpoint(EdgeVJEPA(CFG).eval(), tmp_path / "m.pt")
    ctrl = EdgeController(str(path), device_str="cpu")
    res = run_closed_loop(ctrl, episodes=1, max_steps=3, num_candidates=4, cem_iters=1, safe=True)
    assert res["fallback_steps"] == 0.0 and res["episodes"] == 1
