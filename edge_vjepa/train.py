"""Mixed-precision training and held-out evaluation for Edge V-JEPA.

Evaluation (synthetic mode) is done on episodes generated from a different seed than training:

* ``evaluate_prediction``: held-out latent prediction loss, with a text ablation (correct prompt vs the
  other prompt vs no prompt). The two training prompts change the arm gain, so a model that uses the text
  predicts better with the correct prompt.
* ``evaluate_goal_reaching``: the model ranks K random action chunks against a *goal observation* (the
  end-effector on the green block) and is scored with the simulator's ground truth: does the chosen chunk
  end closest to the goal? It is compared with a random chooser, an analytic dead-reckoning chooser that
  knows the goal position and arm gain (privileged), and the oracle. The goal is never a future frame of
  the candidate's own trajectory, so the candidate cannot be identified from the goal.

With ``--data`` (real episodes) only the held-out prediction loss is reported: there is no simulator.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from edge_vjepa.env import (
    ACTION_SCALE,
    PROMPTS,
    EpisodeDataset,
    RoboticsVideoDataset,
    render_goal,
    simulate_final_position,
)
from edge_vjepa.export import export_torchscript, save_checkpoint
from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig, encode_prompts, vjepa_loss

NAN = float("nan")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return NAN, NAN
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


@torch.no_grad()
def evaluate_prediction(
    model: EdgeVJEPA,
    dataset,
    device: torch.device,
    batch_size: int = 32,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Held-out latent prediction loss; text ablations are reported when the dataset has prompts."""
    model.eval()
    cfg = model.cfg
    sums = {
        "pred_loss": 0.0,
        "pred_loss_other_text": 0.0,
        "pred_loss_no_text": 0.0,
        "pred_loss_shuffled_actions": 0.0,
    }
    n = 0
    has_text = False
    for batch in DataLoader(dataset, batch_size=batch_size):
        video, state, actions = (t.to(device) for t in batch[:3])
        bsz = video.size(0)
        prompts = list(batch[3]) if len(batch) > 3 else None
        shuffled = actions.roll(1, dims=0) if bsz > 1 else actions  # actions of a different window
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            if prompts is not None:
                has_text = True
                text = encode_prompts(prompts, max_len=cfg.max_text_len).to(device)
                other = [PROMPTS[1] if p == PROMPTS[0] else PROMPTS[0] for p in prompts]
                other_text = encode_prompts(other, max_len=cfg.max_text_len).to(device)
                pred, tgt, _ = model(video, state, actions, text_ids=text)
                sums["pred_loss"] += float(F.smooth_l1_loss(pred, tgt)) * bsz
                pred_o, _, _ = model(video, state, actions, text_ids=other_text)
                sums["pred_loss_other_text"] += float(F.smooth_l1_loss(pred_o, tgt)) * bsz
                pred_n, _, _ = model(video, state, actions, text_ids=None)
                sums["pred_loss_no_text"] += float(F.smooth_l1_loss(pred_n, tgt)) * bsz
                pred_s, _, _ = model(video, state, shuffled, text_ids=text)
                sums["pred_loss_shuffled_actions"] += float(F.smooth_l1_loss(pred_s, tgt)) * bsz
            else:
                pred, tgt, _ = model(video, state, actions)
                sums["pred_loss"] += float(F.smooth_l1_loss(pred, tgt)) * bsz
                pred_s, _, _ = model(video, state, shuffled)
                sums["pred_loss_shuffled_actions"] += float(F.smooth_l1_loss(pred_s, tgt)) * bsz
        n += bsz
    out = {k: v / max(n, 1) for k, v in sums.items()}
    if not has_text:
        out["pred_loss_other_text"] = NAN
        out["pred_loss_no_text"] = NAN
    out["n_eval_windows"] = float(n)
    return out


@torch.no_grad()
def evaluate_goal_reaching(
    model: EdgeVJEPA,
    dataset: RoboticsVideoDataset,
    device: torch.device,
    num_episodes: int = 200,
    num_candidates: int = 16,
    seed: int = 123,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Rank random action chunks against a goal observation; score with simulator ground truth."""
    model.eval()
    cfg = model.cfg
    ctx_frames = (cfg.t_patches // 2) * cfg.tubelet_size
    fut_frames = cfg.num_frames - ctx_frames
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = min(num_episodes, len(dataset))

    methods = ("model", "random", "analytic")
    top1 = {m: 0 for m in methods}
    dist_sum = {m: 0.0 for m in methods}
    oracle_sum = 0.0
    mean_cand_sum = 0.0

    for i in range(n):
        video, state, actions = dataset[i][:3]
        prompt = dataset.prompts[i]
        init = tuple(float(x) for x in dataset.init_state[i])
        gain = float(dataset.gain[i])
        goal_x, goal_y = init[2], init[3]

        goal_frame, goal_state = render_goal(init, cfg.img_size)
        goal_v = torch.from_numpy(goal_frame)[None, None].repeat(1, fut_frames, 1, 1, 1)
        goal_s = torch.from_numpy(goal_state)[None, None].repeat(1, fut_frames, 1)
        cands = torch.rand(num_candidates, fut_frames, cfg.action_dim, generator=gen) * 2.0 - 1.0

        # Ground truth: execute each candidate in the simulator after the observed context actions.
        ctx_raw = actions[:ctx_frames].numpy() / ACTION_SCALE
        cand_raw = cands.numpy() / ACTION_SCALE
        dists = np.empty(num_candidates)
        for k in range(num_candidates):
            fx, fy = simulate_final_position(init, np.concatenate([ctx_raw, cand_raw[k]], axis=0), gain)
            dists[k] = math.hypot(fx - goal_x, fy - goal_y)
        best = int(np.argmin(dists))

        text_ids = encode_prompts(prompt, max_len=cfg.max_text_len).to(device)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            model_idx, _ = model.plan_mpc(
                video[:ctx_frames][None].to(device),
                state[:ctx_frames][None].to(device),
                goal_v.to(device),
                goal_s.to(device),
                cands.to(device),
                text_ids=text_ids,
            )

        # Privileged analytic baseline: dead reckoning from the last observed position (ignores the obstacle).
        ee = state[ctx_frames - 1, :2].numpy().astype(np.float64)
        end = np.clip(ee[None, :] + gain * cand_raw.sum(axis=1), 0.08, 0.92)
        analytic_idx = int(np.argmin(np.hypot(end[:, 0] - goal_x, end[:, 1] - goal_y)))
        random_idx = int(rng.integers(num_candidates))

        for name, idx in (("model", model_idx), ("random", random_idx), ("analytic", analytic_idx)):
            top1[name] += int(idx == best)
            dist_sum[name] += float(dists[idx])
        oracle_sum += float(dists[best])
        mean_cand_sum += float(dists.mean())

    out: Dict[str, float] = {"n_episodes": float(n), "num_candidates": float(num_candidates)}
    denom = max(mean_cand_sum - oracle_sum, 1e-9)
    for name in methods:
        lo, hi = wilson_interval(top1[name], n)
        out[f"{name}_top1"] = top1[name] / max(n, 1)
        out[f"{name}_top1_lo"] = lo
        out[f"{name}_top1_hi"] = hi
        out[f"{name}_mean_dist"] = dist_sum[name] / max(n, 1)
        out[f"{name}_norm_regret"] = (dist_sum[name] - oracle_sum) / denom  # 0 = oracle, ~1 = random
    out["oracle_mean_dist"] = oracle_sum / max(n, 1)
    out["candidate_mean_dist"] = mean_cand_sum / max(n, 1)
    return out


@torch.no_grad()
def evaluate_action_identification(
    model: EdgeVJEPA,
    dataset: RoboticsVideoDataset,
    device: torch.device,
    num_episodes: int = 100,
    num_candidates: int = 16,
    seed: int = 123,
) -> Dict[str, float]:
    """DIAGNOSTIC, not a planning metric: pick the episode's true action chunk among random distractors
    when the goal is the episode's own true future observation.

    This is much easier than reaching a goal image (a state-only dead-reckoning rule solves it) and is
    only useful to tell "the predictor ignores actions" apart from "goal images are out of distribution".
    """
    model.eval()
    cfg = model.cfg
    ctx_frames = (cfg.t_patches // 2) * cfg.tubelet_size
    fut_frames = cfg.num_frames - ctx_frames
    gen = torch.Generator().manual_seed(seed)
    n = min(num_episodes, len(dataset))
    hits = 0
    for i in range(n):
        video, state, actions = dataset[i][:3]
        text_ids = encode_prompts(dataset.prompts[i], max_len=cfg.max_text_len).to(device)
        distractors = torch.rand(num_candidates - 1, fut_frames, cfg.action_dim, generator=gen) * 2.0 - 1.0
        cands = torch.cat([actions[ctx_frames:][None], distractors], dim=0)
        idx, _ = model.plan_mpc(
            video[:ctx_frames][None].to(device), state[:ctx_frames][None].to(device),
            video[ctx_frames:][None].to(device), state[ctx_frames:][None].to(device),
            cands.to(device), text_ids=text_ids,
        )
        hits += int(idx == 0)
    lo, hi = wilson_interval(hits, n)
    return {"identify_top1": hits / max(n, 1), "identify_top1_lo": lo, "identify_top1_hi": hi}


def report_evaluation(
    model: EdgeVJEPA,
    eval_ds,
    sim_eval_ds,
    device: torch.device,
    batch_size: int,
    num_eval_episodes: int,
    use_amp: bool,
) -> Dict[str, float]:
    results = evaluate_prediction(model, eval_ds, device, batch_size=batch_size, use_amp=use_amp)
    print(
        f"held-out latent prediction loss (n={int(results['n_eval_windows'])}): {results['pred_loss']:.4f} | "
        f"other prompt {results['pred_loss_other_text']:.4f} | no prompt {results['pred_loss_no_text']:.4f} | "
        f"shuffled actions {results['pred_loss_shuffled_actions']:.4f}  (an informative input raises the loss when removed)"
    )
    if sim_eval_ds is None:
        return results
    plan = evaluate_goal_reaching(model, sim_eval_ds, device, num_episodes=num_eval_episodes, use_amp=use_amp)
    results.update(plan)
    k = int(plan["num_candidates"])
    print(
        f"goal reaching | {int(plan['n_episodes'])} episodes, {k} random candidates each "
        f"(chance top-1 = {1.0 / k:.3f}); distance to goal after the chunk, lower is better:"
    )
    for name in ("model", "analytic", "random"):
        print(
            f"  {name:8s} top1={plan[f'{name}_top1']:.3f} "
            f"[{plan[f'{name}_top1_lo']:.3f}, {plan[f'{name}_top1_hi']:.3f}] "
            f"dist={plan[f'{name}_mean_dist']:.4f} norm_regret={plan[f'{name}_norm_regret']:.3f}"
        )
    print(f"  oracle   dist={plan['oracle_mean_dist']:.4f}  (mean over candidates: {plan['candidate_mean_dist']:.4f})")
    ident = evaluate_action_identification(model, sim_eval_ds, device)
    results.update(ident)
    print(
        f"diagnostic: true-action identification given the true future as goal: top1={ident['identify_top1']:.3f} "
        f"[{ident['identify_top1_lo']:.3f}, {ident['identify_top1_hi']:.3f}] (chance {1.0 / k:.3f})"
    )
    return results


def _split_episodes(ds: EpisodeDataset, seed: int, val_fraction: float = 0.1):
    """Hold out whole episodes (never windows of the same episode) for validation."""
    episodes = sorted(set(ds.episode_ids))
    if len(episodes) < 2:
        return None
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(val_fraction * len(episodes))))
    val_eps = set(int(e) for e in rng.choice(episodes, size=n_val, replace=False))
    train_idx = [i for i, e in enumerate(ds.episode_ids) if e not in val_eps]
    val_idx = [i for i, e in enumerate(ds.episode_ids) if e in val_eps]
    return Subset(ds, train_idx), Subset(ds, val_idx)


def train_edge_vjepa(
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 5e-4,
    device_str: str = "auto",
    data_path: str | None = None,
    save_path: str | None = "artifacts/edge_vjepa.pt",
    export_ts_path: str | None = None,
    seed: int = 0,
    num_train_episodes: int = 1024,
    num_eval_episodes: int = 200,
    state_path: str | None = None,
    time_budget_s: float | None = None,
) -> Dict[str, float]:
    """Train, evaluate on held-out data, optionally save a checkpoint / TorchScript planner.

    ``state_path`` makes training resumable: the full training state is written after every epoch and
    picked up again if the file exists. With ``time_budget_s`` the run pauses cleanly after the first
    epoch that ends past the budget (returns ``{"paused_at_epoch": k}``); re-run the same command to
    continue. The shuffling order of resumed epochs differs from an uninterrupted run.
    """
    device = _resolve_device(device_str)
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seed_everything(seed)

    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    in_sample = False
    if data_path:
        full = EpisodeDataset(
            data_path, num_frames=cfg.num_frames, img_size=cfg.img_size,
            state_dim=cfg.state_dim, action_dim=cfg.action_dim, in_channels=cfg.in_channels,
        )
        split = _split_episodes(full, seed)
        if split is None:
            print("warning: only one episode found; evaluation below is IN-SAMPLE (no held-out data)")
            train_ds, eval_ds, in_sample = full, full, True
        else:
            train_ds, eval_ds = split
        sim_eval_ds = None
    else:
        train_ds = RoboticsVideoDataset(
            num_episodes=num_train_episodes, num_frames=cfg.num_frames, img_size=cfg.img_size,
            seed=11 + 1000 * seed, return_prompt=True,
        )
        eval_ds = RoboticsVideoDataset(
            num_episodes=num_eval_episodes, num_frames=cfg.num_frames, img_size=cfg.img_size,
            seed=99 + 1000 * seed, return_prompt=True,
        )
        sim_eval_ds = eval_ds
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    start_epoch, elapsed_prev = 1, 0.0
    if state_path and Path(state_path).exists():
        st = torch.load(state_path, map_location=device, weights_only=True)
        if st["epochs"] != epochs or st["config"] != asdict(cfg):
            raise ValueError(f"{state_path} was written by a run with different --epochs or model config")
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        start_epoch, elapsed_prev = int(st["epoch"]) + 1, float(st["elapsed"])
        print(f"resumed {state_path} at epoch {start_epoch}/{epochs}")

    t_start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        model.train()  # keeps the EMA target branch in eval mode
        total_loss = 0.0
        var_sum = 0.0
        steps = 0
        for batch in train_loader:
            video = batch[0].to(device, non_blocking=True)
            state = batch[1].to(device, non_blocking=True)
            actions = batch[2].to(device, non_blocking=True)
            text_ids = (
                encode_prompts(batch[3], max_len=cfg.max_text_len).to(device, non_blocking=True)
                if len(batch) > 3
                else None
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                pred, tgt, ctx_lat = model(video, state, actions, text_ids=text_ids)
                loss, loss_parts = vjepa_loss(pred, tgt, ctx_lat)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            model.update_ema()

            total_loss += float(loss.detach())
            var_sum += loss_parts["var"]
            steps += 1
        scheduler.step()
        if epoch == 1 or epoch == epochs or epoch % 4 == 0 or time_budget_s:
            print(
                f"epoch {epoch:02d}/{epochs:02d} | train_loss={total_loss / max(steps, 1):.5f} "
                f"| variance_term={var_sum / max(steps, 1):.4f} (rising toward 1.0 means collapsing latents)"
            )
        if state_path:
            tmp = Path(state_path).with_suffix(".tmp")
            Path(state_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch, "epochs": epochs, "config": asdict(cfg),
                    "elapsed": elapsed_prev + time.perf_counter() - t_start,
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                },
                tmp,
            )
            tmp.replace(state_path)
        if time_budget_s and epoch < epochs and time.perf_counter() - t_start > time_budget_s:
            print(f"paused after epoch {epoch}/{epochs}; re-run the same command to continue")
            return {"paused_at_epoch": float(epoch)}

    elapsed = elapsed_prev + time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    results: Dict[str, float] = {"seed": float(seed), "peak_vram_mb": peak_vram_mb, "train_time_s": elapsed}
    results.update(
        report_evaluation(model, eval_ds, sim_eval_ds, device, batch_size, num_eval_episodes, use_amp)
    )
    results["eval_in_sample"] = float(in_sample)
    print(f"peak_vram={peak_vram_mb:.1f} MB | train_time={elapsed:.1f}s")

    if save_path:
        ckpt_out = save_checkpoint(model, save_path, metrics=results)
        print(f"saved checkpoint -> {ckpt_out}")
    if export_ts_path:
        ts_out = export_torchscript(model, export_ts_path, device=device)
        print(f"exported TorchScript -> {ts_out}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Action-Conditioned Edge V-JEPA.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-episodes", type=int, default=1024)
    parser.add_argument("--num-eval-episodes", type=int, default=200)
    parser.add_argument("--data", type=str, default=None, help="Optional .npz file or directory of episodes")
    parser.add_argument("--save", type=str, default="artifacts/edge_vjepa.pt")
    parser.add_argument("--export-ts", type=str, default=None, help="Optional TorchScript MPC export path")
    parser.add_argument("--eval-only", type=str, default=None, help="Evaluate this checkpoint on the synthetic held-out set and exit")
    parser.add_argument("--state", type=str, default=None, help="Resumable training-state file (written every epoch)")
    parser.add_argument("--time-budget", type=float, default=None, help="Pause after the first epoch ending past this many seconds")
    args = parser.parse_args()
    if args.eval_only:
        from edge_vjepa.export import load_checkpoint

        device = _resolve_device(args.device)
        model, _ = load_checkpoint(args.eval_only, device=device)
        ds = RoboticsVideoDataset(
            num_episodes=args.num_eval_episodes, num_frames=model.cfg.num_frames,
            img_size=model.cfg.img_size, seed=99 + 1000 * args.seed, return_prompt=True,
        )
        report_evaluation(model, ds, ds, device, args.batch_size, args.num_eval_episodes, device.type == "cuda")
        return
    train_edge_vjepa(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
        data_path=args.data,
        save_path=args.save,
        export_ts_path=args.export_ts,
        seed=args.seed,
        num_train_episodes=args.train_episodes,
        num_eval_episodes=args.num_eval_episodes,
        state_path=args.state,
        time_budget_s=args.time_budget,
    )


if __name__ == "__main__":
    main()
