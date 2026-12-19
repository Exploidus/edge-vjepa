"""Unit tests for Action-Conditioned Edge V-JEPA."""

from __future__ import annotations

import torch

from edge_vjepa.env import RoboticsVideoDataset
from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig, vjepa_loss


def test_tubelet_forward_and_stop_grad():
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg)
    ds = RoboticsVideoDataset(num_episodes=4, num_frames=cfg.num_frames, img_size=cfg.img_size, seed=3)
    video, state, actions = ds[0]
    v = video.unsqueeze(0)
    s = state.unsqueeze(0)
    a = actions.unsqueeze(0)

    pred, tgt, ctx_lat = model(v, s, a)
    assert pred.shape == (1, (cfg.t_patches // 2) * cfg.spatial_patches, cfg.d_model)
    assert tgt.shape == pred.shape
    assert not tgt.requires_grad

    loss, metrics = vjepa_loss(pred, tgt, ctx_lat)
    loss.backward()
    assert metrics["total"] > 0.0
    assert any(p.grad is not None for p in model.context_encoder.parameters())
    assert any(p.grad is not None for p in model.action_proj.parameters())
    assert all(p.grad is None for p in model.target_encoder.parameters())


def test_action_conditioning_and_mpc():
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).eval()
    ctx_v = torch.randn(1, 4, 3, 64, 64)
    ctx_s = torch.randn(1, 4, cfg.state_dim)
    goal_v = torch.randn(1, 4, 3, 64, 64)
    goal_s = torch.randn(1, 4, cfg.state_dim)

    a1 = torch.ones(1, 4, cfg.action_dim)
    a2 = -torch.ones(1, 4, cfg.action_dim)
    ctx_lat = model.encode_context(ctx_v, ctx_s)
    p1 = model.predict_future(ctx_lat, a1, ctx_steps=2, fut_steps=2)
    p2 = model.predict_future(ctx_lat, a2, ctx_steps=2, fut_steps=2)
    assert not torch.allclose(p1, p2)

    cands = torch.randn(8, 4, cfg.action_dim)
    best_idx, costs = model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands)
    assert 0 <= best_idx < 8
    assert costs.shape == (8,)


def test_episode_dataset_checkpoint_torchscript_and_controller(tmp_path):
    import numpy as np

    from edge_vjepa.env import EpisodeDataset
    from edge_vjepa.export import (
        export_torchscript,
        load_checkpoint,
        load_exported_planner,
        save_checkpoint,
    )
    from edge_vjepa.serve import EdgeController

    # 1. Real .npz episode with (T, H, W, C) uint8 frames -> EpisodeDataset
    ep_path = tmp_path / "ep_000.npz"
    np.savez(
        ep_path,
        video=np.random.randint(0, 255, size=(12, 72, 72, 3), dtype=np.uint8),
        state=np.random.randn(12, 4).astype(np.float32),
        actions=np.random.randn(12, 2).astype(np.float32),
    )
    ep_ds = EpisodeDataset(str(tmp_path), num_frames=8, img_size=64, stride=2)
    assert len(ep_ds) == 3
    v, s, a = ep_ds[0]
    assert v.shape == (8, 3, 64, 64) and v.max() <= 1.0
    assert s.shape == (8, 4) and a.shape == (8, 2)

    # 2. Checkpoint save/load + TorchScript parity
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).eval()
    ckpt_path = save_checkpoint(model, tmp_path / "model.pt", metrics={"mpc_top1": 0.6})
    loaded, metrics = load_checkpoint(ckpt_path, device="cpu")
    assert metrics["mpc_top1"] == 0.6

    ts_path = export_torchscript(loaded, tmp_path / "mpc.pt", device="cpu", num_candidates=8)
    ts_mod = load_exported_planner(ts_path)

    ctx_v = torch.randn(1, 4, 3, 64, 64)
    ctx_s = torch.randn(1, 4, 4)
    goal_v = torch.randn(1, 4, 3, 64, 64)
    goal_s = torch.randn(1, 4, 4)
    cands = torch.randn(8, 4, 2)

    with torch.no_grad():
        _, py_costs = loaded.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands)
        _, ts_costs = ts_mod(ctx_v, ctx_s, goal_v, goal_s, cands)
    assert torch.max(torch.abs(py_costs - ts_costs)).item() < 1e-4

    # 3. Live CEM controller (with text prompt)
    ctrl = EdgeController(str(ckpt_path), device_str="cpu")
    act_chunk, cost = ctrl.step(
        ctx_v,
        ctx_s,
        goal_v,
        goal_s,
        num_candidates=8,
        cem_iters=2,
        prompt="reach green block avoid red obstacle",
    )
    assert act_chunk.shape == (4, 2)
    assert isinstance(cost, float)


def test_language_conditioning_changes_prediction():
    from edge_vjepa.model import encode_prompts

    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).eval()
    ctx_v = torch.randn(1, 4, 3, 64, 64)
    ctx_s = torch.randn(1, 4, cfg.state_dim)
    act = torch.zeros(1, 4, cfg.action_dim)

    ctx_lat = model.encode_context(ctx_v, ctx_s)
    t1 = encode_prompts("reach green block", max_len=cfg.max_text_len)
    t2 = encode_prompts("avoid red obstacle", max_len=cfg.max_text_len)
    p1 = model.predict_future(ctx_lat, act, ctx_steps=2, fut_steps=2, text_ids=t1)
    p2 = model.predict_future(ctx_lat, act, ctx_steps=2, fut_steps=2, text_ids=t2)
    assert not torch.allclose(p1, p2)
