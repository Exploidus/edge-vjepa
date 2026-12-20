"""Unit tests for Action-Conditioned Edge V-JEPA."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from edge_vjepa.env import (
    ACTION_SCALE,
    PROMPT_GAINS,
    PROMPTS,
    ReachEnv,
    RoboticsVideoDataset,
    render_goal,
    rollout_trajectory,
    sample_init_state,
    simulate_final_position,
)
from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig, encode_prompts, vjepa_loss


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


def test_target_branch_stays_in_eval_mode():
    model = EdgeVJEPA(EdgeVJEPAConfig())
    assert not model.target_encoder.training
    model.train()
    assert model.context_encoder.training and model.predictor.training
    assert not model.target_encoder.training and not model.target_tokenizer.training


def test_goal_latents_match_training_targets():
    """Planning must compare against latents computed exactly as the training targets are."""
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).eval()
    v = torch.rand(1, 8, 3, 64, 64)
    s = torch.randn(1, 8, cfg.state_dim)
    a = torch.randn(1, 8, cfg.action_dim)
    _, tgt, _ = model(v, s, a)
    goal = model.goal_latents(v[:, :4], s[:, :4], v[:, 4:], s[:, 4:])
    assert torch.allclose(goal, tgt, atol=1e-5)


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


def test_plan_mpc_rejects_bad_shapes():
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).eval()
    ctx_v, ctx_s = torch.rand(1, 4, 3, 64, 64), torch.rand(1, 4, cfg.state_dim)
    goal_v, goal_s = torch.rand(1, 4, 3, 64, 64), torch.rand(1, 4, cfg.state_dim)
    with pytest.raises(ValueError, match="candidate_actions"):
        model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, torch.rand(8, 3, cfg.action_dim))
    with pytest.raises(ValueError, match="batch size 1"):
        model.plan_mpc(ctx_v.repeat(2, 1, 1, 1, 1), ctx_s.repeat(2, 1, 1), goal_v, goal_s, torch.rand(8, 4, 2))


def test_state_velocity_does_not_leak_the_action():
    """State velocity channels are the previous step's displacement, not the command being executed."""
    ds = RoboticsVideoDataset(num_episodes=6, seed=5)
    for i in range(len(ds)):
        _, s, a = ds[i]
        assert torch.all(s[:2, 2:] == 0)
        # velocity at t equals the displacement between frames t-2 and t-1
        assert torch.allclose(s[2:, 2], (s[1:-1, 0] - s[:-2, 0]) * ACTION_SCALE, atol=1e-5)
        assert torch.allclose(s[2:, 3], (s[1:-1, 1] - s[:-2, 1]) * ACTION_SCALE, atol=1e-5)
    # ...and therefore is not simply the commanded action
    _, s, a = ds[0]
    assert not torch.allclose(s[:, 2:], a)


def test_prompt_changes_dynamics_and_is_ablatable():
    init = (0.5, 0.5, 0.7, 0.7, 0.2, 0.2)  # obstacle far away
    acts = np.zeros((8, 2))
    acts[1:] = [0.05, 0.0]
    fast = simulate_final_position(init, acts, gain=PROMPT_GAINS[0])
    slow = simulate_final_position(init, acts, gain=PROMPT_GAINS[1])
    assert fast[0] - 0.5 == pytest.approx(7 * 0.05)
    assert slow[0] - 0.5 == pytest.approx(0.5 * 7 * 0.05)
    ds = RoboticsVideoDataset(num_episodes=4, seed=1, return_prompt=True)
    assert [ds[i][3] for i in range(4)] == [PROMPTS[0], PROMPTS[1], PROMPTS[0], PROMPTS[1]]
    assert list(ds.gain) == [PROMPT_GAINS[0], PROMPT_GAINS[1]] * 2


def test_reach_env_matches_rollout_and_is_deterministic():
    rng = np.random.default_rng(0)
    init = sample_init_state(rng)
    _, states, actions = rollout_trajectory(rng, num_frames=8, init_state=init, gain=0.5)
    env = ReachEnv(init, gain=0.5)
    _, s0 = env.observe()
    np.testing.assert_allclose(s0, states[0], atol=1e-6)
    for t in range(1, 8):
        env.step(*(actions[t] / ACTION_SCALE))
        _, st = env.observe()
        np.testing.assert_allclose(st, states[t], atol=1e-5)
    a = RoboticsVideoDataset(num_episodes=3, seed=9)
    b = RoboticsVideoDataset(num_episodes=3, seed=9)
    assert torch.equal(a.video, b.video) and torch.equal(a.actions, b.actions)


def test_wilson_interval():
    from edge_vjepa.train import wilson_interval

    lo, hi = wilson_interval(61, 100)
    assert lo == pytest.approx(0.512, abs=2e-3) and hi == pytest.approx(0.699, abs=2e-3)
    assert math.isnan(wilson_interval(0, 0)[0])
    assert wilson_interval(0, 50)[0] == pytest.approx(0.0, abs=1e-12)


def test_goal_reaching_eval_is_sane_for_untrained_model():
    from edge_vjepa.train import evaluate_goal_reaching, evaluate_prediction

    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).eval()
    ds = RoboticsVideoDataset(num_episodes=12, seed=21, return_prompt=True)
    r = evaluate_goal_reaching(model, ds, torch.device("cpu"), num_episodes=12, num_candidates=8)
    assert r["n_episodes"] == 12
    # the oracle can never be beaten, and the privileged analytic chooser must beat chance by a wide margin
    assert r["oracle_mean_dist"] <= min(r["model_mean_dist"], r["random_mean_dist"], r["analytic_mean_dist"]) + 1e-9
    assert r["analytic_norm_regret"] < 0.5 < 1.5 and r["analytic_top1"] > 0.4
    assert 0.0 <= r["model_top1_lo"] <= r["model_top1"] <= r["model_top1_hi"] <= 1.0
    p = evaluate_prediction(model, ds, torch.device("cpu"), batch_size=6)
    assert all(math.isfinite(p[k]) for k in ("pred_loss", "pred_loss_other_text", "pred_loss_no_text", "pred_loss_shuffled_actions"))


def test_episode_dataset_checkpoint_torchscript_and_controller(tmp_path):
    from edge_vjepa.env import EpisodeDataset
    from edge_vjepa.export import (
        export_torchscript,
        load_checkpoint,
        load_exported_planner,
        save_checkpoint,
    )
    from edge_vjepa.serve import EdgeController, run_closed_loop

    # 1. Real .npz episode with (T, H, W, C) uint8 frames -> EpisodeDataset
    ep_path = tmp_path / "ep_000.npz"
    np.savez(
        ep_path,
        video=np.random.randint(0, 255, size=(12, 72, 72, 3), dtype=np.uint8),
        state=np.random.randn(12, 4).astype(np.float32),
        actions=np.random.randn(12, 2).astype(np.float32),
    )
    ep_ds = EpisodeDataset(str(tmp_path), num_frames=8, img_size=64, stride=2)
    assert len(ep_ds) == 3 and ep_ds.episode_ids == [0, 0, 0]
    v, s, a = ep_ds[0]
    assert v.shape == (8, 3, 64, 64) and v.max() <= 1.0
    assert s.shape == (8, 4) and a.shape == (8, 2)

    # 2. Checkpoint save/load + TorchScript parity (text-conditioned, different candidate counts)
    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).eval()
    ckpt_path = save_checkpoint(model, tmp_path / "model.pt", metrics={"model_top1": 0.6})
    loaded, metrics = load_checkpoint(ckpt_path, device="cpu")
    assert metrics["model_top1"] == 0.6

    ts_path = export_torchscript(loaded, tmp_path / "mpc.pt", device="cpu", num_candidates=8)  # verifies itself
    ts_mod = load_exported_planner(ts_path)
    ctx_v, ctx_s = torch.randn(1, 4, 3, 64, 64), torch.randn(1, 4, 4)
    goal_v, goal_s = torch.randn(1, 4, 3, 64, 64), torch.randn(1, 4, 4)
    text = encode_prompts(PROMPTS[1], max_len=cfg.max_text_len)
    for k in (8, 5):
        cands = torch.randn(k, 4, 2)
        with torch.no_grad():
            _, py_costs = loaded.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands, text_ids=text)
            _, ts_costs = ts_mod(ctx_v, ctx_s, goal_v, goal_s, cands, text)
        assert torch.max(torch.abs(py_costs - ts_costs)).item() < 1e-4

    # 3. Live CEM controller and the closed-loop runner (steps the simulator)
    ctrl = EdgeController(str(ckpt_path), device_str="cpu")
    act_chunk, cost = ctrl.step(ctx_v, ctx_s, goal_v, goal_s, num_candidates=8, cem_iters=2, prompt=PROMPTS[0])
    assert act_chunk.shape == (4, 2) and isinstance(cost, float)
    res = run_closed_loop(ctrl, episodes=2, max_steps=3, num_candidates=4, cem_iters=1)
    assert res["episodes"] == 2 and 0.0 <= res["success_rate"] <= 1.0 and res["plan_ms_mean"] > 0
    for policy in ("random", "analytic"):
        assert "success_rate" in run_closed_loop(None, episodes=2, max_steps=3, policy=policy)
    assert run_closed_loop(None, episodes=6, max_steps=40, policy="analytic")["success_rate"] >= 0.5


def test_load_checkpoint_rejects_foreign_files(tmp_path):
    from edge_vjepa.export import load_checkpoint

    bogus = tmp_path / "bogus.pt"
    torch.save({"weights": torch.zeros(2)}, bogus)
    with pytest.raises(ValueError, match="not an Edge V-JEPA checkpoint"):
        load_checkpoint(bogus)


def test_training_is_resumable_and_reports_held_out_metrics(tmp_path):
    from edge_vjepa.train import train_edge_vjepa

    kw = dict(
        epochs=2, batch_size=8, device_str="cpu", save_path=str(tmp_path / "m.pt"),
        seed=3, num_train_episodes=16, num_eval_episodes=8, state_path=str(tmp_path / "state.pt"),
    )
    paused = train_edge_vjepa(time_budget_s=1e-6, **kw)
    assert paused == {"paused_at_epoch": 1.0}
    done = train_edge_vjepa(**kw)
    for key in ("pred_loss", "model_top1", "analytic_top1", "oracle_mean_dist", "identify_top1"):
        assert key in done
    assert (tmp_path / "m.pt").exists()
    with pytest.raises(ValueError, match="different --epochs"):
        train_edge_vjepa(**{**kw, "epochs": 3})


def test_language_conditioning_changes_prediction():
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
