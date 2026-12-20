"""Property-based tests (Hypothesis) for prompt encoding, episode loading and planner stability."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from edge_vjepa.env import EpisodeDataset
from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig, encode_prompts, vjepa_loss

FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


@FAST
@given(st.one_of(st.text(), st.lists(st.text(), max_size=4)), st.integers(min_value=1, max_value=64))
def test_encode_prompts_any_text(text, max_len):
    ids = encode_prompts(text, max_len=max_len)
    assert ids.dtype == torch.long and ids.shape == (1 if isinstance(text, str) else len(text), max_len)
    if ids.numel():
        assert int(ids.min()) >= 0 and int(ids.max()) < 256


@FAST
@given(
    video_shape=st.lists(st.integers(0, 9), min_size=1, max_size=5),
    state_shape=st.lists(st.integers(0, 6), min_size=1, max_size=3),
    action_shape=st.lists(st.integers(0, 4), min_size=1, max_size=3),
    dtype=st.sampled_from([np.uint8, np.float32, np.int32, np.float64]),
    scale=st.sampled_from([0.5, 1.0, 3.0, 255.0]),
)
def test_episode_dataset_never_raises_anything_but_valueerror(
    tmp_path_factory, video_shape, state_shape, action_shape, dtype, scale
):
    d = tmp_path_factory.mktemp("ep")
    rng = np.random.default_rng(0)
    video = (rng.random(video_shape) * scale).astype(dtype)
    np.savez(d / "e.npz", video=video, state=rng.random(state_shape).astype(np.float32),
             actions=rng.random(action_shape).astype(np.float32))
    try:
        ds = EpisodeDataset(str(d), num_frames=2, img_size=8, stride=1, state_dim=4, action_dim=2)
    except ValueError:
        return  # a clean rejection is always acceptable
    v, s, a = ds[0]
    assert v.shape == (2, 3, 8, 8) and s.shape == (2, 4) and a.shape == (2, 2)
    assert float(v.min()) >= 0.0 and float(v.max()) <= 1.0 + 1e-6
    assert torch.isfinite(v).all() and torch.isfinite(s).all() and torch.isfinite(a).all()


def _episode(tmp_path, **override):
    t = 10
    arrays = dict(
        video=np.random.randint(0, 255, size=(t, 16, 16, 3), dtype=np.uint8),
        state=np.zeros((t, 4), dtype=np.float32),
        actions=np.zeros((t, 2), dtype=np.float32),
    )
    arrays.update(override)
    arrays = {k: v for k, v in arrays.items() if v is not None}
    np.savez(tmp_path / "e.npz", **arrays)
    return str(tmp_path)


@pytest.mark.parametrize(
    "override, match",
    [
        ({"video": None}, "missing arrays"),
        ({"state": np.zeros((10, 3), dtype=np.float32)}, "state must have shape"),
        ({"actions": np.zeros((9, 2), dtype=np.float32)}, "actions must have shape"),
        ({"state": np.full((10, 4), np.nan, dtype=np.float32)}, "non-finite"),
        ({"video": np.random.rand(10, 16, 16, 3).astype(np.float32) * 5}, r"\[0, 1\]"),
        ({"video": np.zeros((10, 16, 16, 2), dtype=np.uint8)}, "channel axis"),
        ({"video": np.zeros((10, 16, 16, 3), dtype=np.int64)}, "unsupported video dtype"),
    ],
)
def test_episode_dataset_rejects_bad_episodes(tmp_path, override, match):
    with pytest.raises(ValueError, match=match):
        EpisodeDataset(_episode(tmp_path, **override), num_frames=8, img_size=16)


def test_episode_dataset_rejects_non_npz_and_pickles(tmp_path):
    (tmp_path / "junk.npz").write_bytes(b"not a zip file")
    with pytest.raises(ValueError, match="unreadable"):
        EpisodeDataset(str(tmp_path), num_frames=8, img_size=16)
    obj = tmp_path / "obj"
    obj.mkdir()
    np.savez(obj / "e.npz", video=np.array([{"a": 1}], dtype=object), state=np.zeros((1, 4)), actions=np.zeros((1, 2)))
    with pytest.raises(ValueError):
        EpisodeDataset(str(obj), num_frames=8, img_size=16)  # allow_pickle=False must refuse object arrays


def test_planner_and_loss_stability():
    torch.manual_seed(42)
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).eval()
    for _ in range(5):
        cands = torch.empty(16, 4, cfg.action_dim).uniform_(-5.0, 5.0)  # far outside the training range
        ctx_v, goal_v = torch.rand(1, 4, 3, 64, 64), torch.rand(1, 4, 3, 64, 64)
        ctx_s, goal_s = torch.randn(1, 4, cfg.state_dim), torch.randn(1, 4, cfg.state_dim)
        prompt = encode_prompts("".join(chr(int(c)) for c in torch.randint(0, 0x3000, (24,))), max_len=cfg.max_text_len)
        best_idx, costs = model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands, text_ids=prompt)
        assert 0 <= best_idx < 16 and torch.isfinite(costs).all()

    v, s, a = torch.rand(2, 8, 3, 64, 64), torch.randn(2, 8, cfg.state_dim), torch.randn(2, 8, cfg.action_dim)
    pred, tgt, ctx_lat = model(v, s, a)
    loss, _ = vjepa_loss(pred, tgt, ctx_lat)
    assert torch.isfinite(loss)
