"""Checkpoint save/load and TorchScript export for Edge V-JEPA."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from edge_vjepa.model import EdgeVJEPA, EdgeVJEPAConfig, encode_prompts

CHECKPOINT_FORMAT = 1


def save_checkpoint(
    model: EdgeVJEPA,
    path: str | Path,
    metrics: Dict[str, float] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT,
            "config": asdict(model.cfg),
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
        },
        out,
    )
    return out


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> Tuple[EdgeVJEPA, Dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "config" not in ckpt or "state_dict" not in ckpt:
        raise ValueError(f"{path}: not an Edge V-JEPA checkpoint (missing 'config'/'state_dict')")
    if ckpt.get("format_version", CHECKPOINT_FORMAT) > CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: checkpoint format {ckpt['format_version']} is newer than this code")
    cfg = EdgeVJEPAConfig(**ckpt["config"])
    model = EdgeVJEPA(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("metrics", {})


class _TorchScriptMPCWrapper(nn.Module):
    """Self-contained nn.Module wrapper for tracing/deploying the MPC planner (text-conditioned)."""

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
        text_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_cands = candidate_actions.size(0)
        ctx_lat = self.model.encode_context(ctx_video, ctx_state).expand(k_cands, -1, -1)
        pred_fut = self.model.predict_future(
            ctx_lat,
            candidate_actions,
            ctx_steps=self.ctx_steps,
            fut_steps=self.fut_steps,
            text_ids=text_ids.expand(k_cands, -1),
        )
        goal_lat = self.model.goal_latents(ctx_video, ctx_state, goal_video, goal_state).expand(k_cands, -1, -1)
        costs = F.smooth_l1_loss(
            pred_fut[:, -self.s_patches :, :],
            goal_lat[:, -self.s_patches :, :],
            reduction="none",
        ).mean(dim=(1, 2))
        return torch.argmin(costs), costs


def _random_planner_inputs(cfg: EdgeVJEPAConfig, k: int, device: str | torch.device, seed: int):
    g = torch.Generator().manual_seed(seed)
    ctx_frames = (cfg.t_patches // 2) * cfg.tubelet_size
    fut_frames = cfg.num_frames - ctx_frames

    def rnd(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=g).to(device)

    return (
        rnd(1, ctx_frames, cfg.in_channels, cfg.img_size, cfg.img_size),
        rnd(1, ctx_frames, cfg.state_dim),
        rnd(1, fut_frames, cfg.in_channels, cfg.img_size, cfg.img_size),
        rnd(1, fut_frames, cfg.state_dim),
        rnd(k, fut_frames, cfg.action_dim) * 2.0 - 1.0,
        encode_prompts("reach green block avoid red obstacle", max_len=cfg.max_text_len).to(device),
    )


def export_torchscript(
    model: EdgeVJEPA,
    out_path: str | Path,
    device: str | torch.device = "cpu",
    num_candidates: int = 16,
    verify: bool = True,
    tolerance: float = 1e-4,
) -> Path:
    """Trace and save a standalone TorchScript MPC planner module.

    The planner takes ``text_ids`` (1, max_text_len) as its last input (use ``encode_prompts``). With
    ``verify=True`` (default) the traced module is compared against ``EdgeVJEPA.plan_mpc`` on random
    inputs, including a candidate count different from the traced one, and ``RuntimeError`` is raised
    on any mismatch.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg

    was_training = model.training
    model.eval()
    wrapper = _TorchScriptMPCWrapper(model).to(device).eval()
    example_inputs = _random_planner_inputs(cfg, num_candidates, device, seed=0)
    with torch.no_grad():
        if hasattr(torch.jit, "trace"):
            traced = torch.jit.trace(wrapper, example_inputs, check_trace=False)
            traced.save(str(out))
        else:
            k_dim = torch.export.Dim("k_cands", min=1, max=4096)
            dyn = (None, None, None, None, {0: k_dim}, None)
            exported = torch.export.export(wrapper, example_inputs, dynamic_shapes=dyn)
            torch.export.save(exported, str(out))

    if verify:
        reloaded = load_exported_planner(out, device=device)
        for k in (num_candidates, 3):
            inputs = _random_planner_inputs(cfg, k, device, seed=k)
            with torch.no_grad():
                _, py_costs = model.plan_mpc(*inputs[:5], text_ids=inputs[5])
                _, ts_costs = reloaded(*inputs)
            err = float((py_costs - ts_costs).abs().max())
            if not err < tolerance:
                raise RuntimeError(
                    f"TorchScript export disagrees with plan_mpc for {k} candidates (max |diff|={err:.3g})"
                )
    model.train(was_training)
    return out


def load_exported_planner(path: str | Path, device: str | torch.device = "cpu") -> Any:
    """Load an exported planner saved by export_torchscript()."""
    if hasattr(torch.jit, "trace"):
        try:
            return torch.jit.load(str(path), map_location=device)
        except Exception:
            pass
    return torch.export.load(str(path)).module()
