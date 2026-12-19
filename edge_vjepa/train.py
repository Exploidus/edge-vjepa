"""Mixed-precision (FP16) training and MPC evaluation for Edge V-JEPA."""

from __future__ import annotations

import argparse
import time
from typing import Dict

import torch
from torch.utils.data import DataLoader

from edge_vjepa.env import EpisodeDataset, RoboticsVideoDataset
from edge_vjepa.export import export_torchscript, save_checkpoint
from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig, encode_prompts, vjepa_loss


@torch.no_grad()
def evaluate_mpc_ranking(
    model: EdgeVJEPA,
    dataset: RoboticsVideoDataset,
    device: torch.device,
    num_episodes: int = 100,
    num_candidates: int = 16,
    use_amp: bool = True,
) -> Dict[str, float]:
    """Measure how often Edge V-JEPA MPC selects the true goal-reaching action sequence."""
    model.eval()
    cfg = model.cfg
    ctx_frames = (cfg.t_patches // 2) * cfg.tubelet_size
    fut_frames = cfg.num_frames - ctx_frames

    top1 = 0
    top3 = 0
    rng = torch.Generator(device=device).manual_seed(123)

    n = min(num_episodes, len(dataset))
    for i in range(n):
        item = dataset[i]
        video, state, actions = item[0], item[1], item[2]
        prompt = item[3] if len(item) > 3 else "reach green block avoid red obstacle"
        text_ids = encode_prompts(prompt, max_len=cfg.max_text_len).to(device)
        ctx_v = video[:ctx_frames].unsqueeze(0).to(device)
        ctx_s = state[:ctx_frames].unsqueeze(0).to(device)
        goal_v = video[ctx_frames:].unsqueeze(0).to(device)
        goal_s = state[ctx_frames:].unsqueeze(0).to(device)

        true_act = actions[ctx_frames:].unsqueeze(0).to(device)
        distractors = (
            torch.rand(num_candidates - 1, fut_frames, cfg.action_dim, device=device, generator=rng) * 2.0 - 1.0
        )
        cands = torch.cat([true_act, distractors], dim=0)

        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            best_idx, costs = model.plan_mpc(ctx_v, ctx_s, goal_v, goal_s, cands, text_ids=text_ids)

        if best_idx == 0:
            top1 += 1
        top3_idx = torch.topk(costs, k=min(3, num_candidates), largest=False).indices.tolist()
        if 0 in top3_idx:
            top3 += 1

    return {
        "mpc_top1": top1 / max(n, 1),
        "mpc_top3": top3 / max(n, 1),
        "random_baseline": 1.0 / num_candidates,
    }


def train_edge_vjepa(
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 5e-4,
    device_str: str = "auto",
    data_path: str | None = None,
    save_path: str | None = "artifacts/edge_vjepa.pt",
    export_ts_path: str | None = None,
) -> Dict[str, float]:
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else
        ("cpu" if device_str == "auto" else device_str)
    )
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    cfg = EdgeVJEPAConfig()
    model = EdgeVJEPA(cfg).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if data_path:
        train_ds = EpisodeDataset(data_path, num_frames=cfg.num_frames, img_size=cfg.img_size)
        eval_ds = train_ds
    else:
        train_ds = RoboticsVideoDataset(
            num_episodes=1024, num_frames=cfg.num_frames, img_size=cfg.img_size, seed=11, return_prompt=True
        )
        eval_ds = RoboticsVideoDataset(
            num_episodes=128, num_frames=cfg.num_frames, img_size=cfg.img_size, seed=99, return_prompt=True
        )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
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
                loss, _ = vjepa_loss(pred, tgt, ctx_lat)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            model.update_ema()

            total_loss += float(loss.detach())
            steps += 1
        scheduler.step()
        if epoch == 1 or epoch == epochs or epoch % 4 == 0:
            print(f"epoch {epoch:02d}/{epochs:02d} | train_loss={total_loss / max(steps, 1):.5f}")

    elapsed = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    mpc_metrics = evaluate_mpc_ranking(model, eval_ds, device=device, use_amp=use_amp)
    print(
        f"eval | mpc_top1={mpc_metrics['mpc_top1']:.3f} mpc_top3={mpc_metrics['mpc_top3']:.3f} "
        f"(random={mpc_metrics['random_baseline']:.3f}) | peak_vram={peak_vram_mb:.1f} MB | time={elapsed:.1f}s"
    )
    results = {**mpc_metrics, "peak_vram_mb": peak_vram_mb, "train_time_s": elapsed}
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
    parser.add_argument("--data", type=str, default=None, help="Optional .npz file or directory of episodes")
    parser.add_argument("--save", type=str, default="artifacts/edge_vjepa.pt")
    parser.add_argument("--export-ts", type=str, default=None, help="Optional TorchScript MPC export path")
    args = parser.parse_args()
    train_edge_vjepa(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
        data_path=args.data,
        save_path=args.save,
        export_ts_path=args.export_ts,
    )


if __name__ == "__main__":
    main()
