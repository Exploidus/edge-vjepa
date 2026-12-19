"""Property and fuzz tests for Edge V-JEPA parsers, episodes, and MPC planner."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest
import torch

from edge_vjepa.env import EpisodeDataset
from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig, encode_prompts, vjepa_loss


def test_fuzz_encode_prompts():
    rng = random.Random(1337)
    for _ in range(100):
        length = rng.randint(0, 128)
        raw = bytes(rng.randint(0, 255) for _ in range(length))
        text = raw.decode("utf-8", errors="replace")
        ids = encode_prompts(text, max_len=32)
        assert ids.shape == (1, 32)
        assert ids.dtype == torch.long
        assert int(ids.min()) >= 0 and int(ids.max()) < 256


def test_fuzz_mpc_and_loss_stability():
    torch.manual_seed(42)
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).eval()

    for _ in range(10):
        cands = torch.empty(16, 4, cfg.action_dim).uniform_(-5.0, 5.0)
        ctx_v = torch.rand(1, 4, 3, 64, 64)
        ctx_s = torch.randn(1, 4, cfg.state_dim)
        goal_v = torch.rand(1, 4, 3, 64, 64)
        goal_s = torch.randn(1, 4, cfg.state_dim)
        prompt = encode_prompts(os.urandom(24).decode("latin1"), max_len=cfg.max_text_len)
        best_idx, costs = model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands, text_ids=prompt)
        assert 0 <= best_idx < 16
        assert torch.isfinite(costs).all()

    v = torch.rand(2, 8, 3, 64, 64)
    s = torch.randn(2, 8, cfg.state_dim)
    a = torch.randn(2, 8, cfg.action_dim)
    pred, tgt, ctx_lat = model(v, s, a)
    loss, _ = vjepa_loss(pred, tgt, ctx_lat)
    assert torch.isfinite(loss)


def test_fuzz_malformed_episode_shapes(tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(
        bad,
        video=np.zeros((4, 64, 64), dtype=np.float32),  # invalid 3D shape
        state=np.zeros((4, 4), dtype=np.float32),
        actions=np.zeros((4, 2), dtype=np.float32),
    )
    with pytest.raises(ValueError):
        EpisodeDataset(str(tmp_path), num_frames=8, img_size=64)
