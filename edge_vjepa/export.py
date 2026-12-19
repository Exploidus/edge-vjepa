"""Checkpoint save/load and TorchScript export for Edge V-JEPA."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig


def save_checkpoint(
    model: EdgeVJEPA,
    path: str | Path,
    metrics: Dict[str, float] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(model.cfg),
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
        },
        out,
    )
    return out


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> Tuple[EdgeVJEPA, Dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = EdgeVJEPAConfig(**ckpt["config"])
    model = EdgeVJEPA(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("metrics", {})


class _TorchScriptMPCWrapper(nn.Module):
    """Self-contained nn.Module wrapper for tracing/deploying the MPC planner."""

    def __init__(self, model: EdgeVJEPA) -> None:
        super().__init__()
        self.model = model
        self.ctx_steps = model.cfg.t_patches // 2
        self.fut_steps = model.cfg.t_patches - self.ctx_steps
        self.s_patches = model.cfg.spatial_patches

    def forward(
        self,
        ctx_video: torch.Tensor,
        ctx_state: torch.Tensor,
        goal_video: torch.Tensor,
        goal_state: torch.Tensor,
        candidate_actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_cands = candidate_actions.size(0)
        ctx_lat = self.model.encode_context(ctx_video, ctx_state).expand(k_cands, -1, -1)
        pred_fut = self.model.predict_future(
            ctx_lat, candidate_actions, ctx_steps=self.ctx_steps, fut_steps=self.fut_steps
        )
        goal_tok = self.model.target_tokenizer(goal_video, goal_state)
        n_ctx = self.ctx_steps * self.s_patches
        n_fut = self.fut_steps * self.s_patches
        goal_lat = self.model.target_encoder(
            goal_tok + self.model.target_pos_embed[:, n_ctx : n_ctx + n_fut, :]
        )
        goal_lat = F.layer_norm(goal_lat, (goal_lat.size(-1),)).expand(k_cands, -1, -1)

        costs = F.smooth_l1_loss(
            pred_fut[:, -self.s_patches :, :],
            goal_lat[:, -self.s_patches :, :],
            reduction="none",
        ).mean(dim=(1, 2))
        return torch.argmin(costs), costs


def export_torchscript(
    model: EdgeVJEPA,
    out_path: str | Path,
    device: str | torch.device = "cpu",
    num_candidates: int = 16,
) -> Path:
    """Trace and save a standalone TorchScript MPC planner module."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg
    ctx_frames = (cfg.t_patches // 2) * cfg.tubelet_size
    fut_frames = cfg.num_frames - ctx_frames

    wrapper = _TorchScriptMPCWrapper(model).to(device).eval()
    example_inputs = (
        torch.zeros(1, ctx_frames, cfg.in_channels, cfg.img_size, cfg.img_size, device=device),
        torch.zeros(1, ctx_frames, cfg.state_dim, device=device),
        torch.zeros(1, fut_frames, cfg.in_channels, cfg.img_size, cfg.img_size, device=device),
        torch.zeros(1, fut_frames, cfg.state_dim, device=device),
        torch.zeros(num_candidates, fut_frames, cfg.action_dim, device=device),
    )
    with torch.no_grad():
        if hasattr(torch.jit, "trace"):
            traced = torch.jit.trace(wrapper, example_inputs, check_trace=False)
            traced.save(str(out))
        else:
            exported = torch.export.export(wrapper, example_inputs)
            torch.export.save(exported, str(out))
    return out


def load_exported_planner(path: str | Path) -> Any:
    """Load an exported planner saved by export_torchscript()."""
    if hasattr(torch.jit, "trace"):
        try:
            return torch.jit.load(str(path))
        except Exception:
            pass
    return torch.export.load(str(path)).module()
