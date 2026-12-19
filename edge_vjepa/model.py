"""Action-conditioned Edge V-JEPA architecture for single-GPU robotics."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EdgeVJEPAConfig:
    img_size: int = 64
    patch_size: int = 8
    in_channels: int = 3
    num_frames: int = 8
    tubelet_size: int = 2
    state_dim: int = 4
    action_dim: int = 2
    d_model: int = 192
    n_heads: int = 4
    encoder_layers: int = 4
    predictor_layers: int = 2
    predictor_dim: int = 96
    dropout: float = 0.05
    ema_momentum: float = 0.996

    @property
    def t_patches(self) -> int:
        if self.num_frames % self.tubelet_size != 0:
            raise ValueError("num_frames must be divisible by tubelet_size")
        return self.num_frames // self.tubelet_size

    @property
    def spatial_patches(self) -> int:
        if self.img_size % self.patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size")
        g = self.img_size // self.patch_size
        return g * g

    @property
    def num_tokens(self) -> int:
        return self.t_patches * self.spatial_patches


class TransformerBlockStack(nn.Module):
    """Pre-norm Transformer encoder stack."""

    def __init__(self, d_model: int, n_heads: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.layers(x))


class TubeletTokenizer(nn.Module):
    """3D tubelet embedding for (B, T, C, H, W) video + proprioceptive state conditioning."""

    def __init__(self, cfg: EdgeVJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Conv3d(
            in_channels=cfg.in_channels,
            out_channels=cfg.d_model,
            kernel_size=(cfg.tubelet_size, cfg.patch_size, cfg.patch_size),
            stride=(cfg.tubelet_size, cfg.patch_size, cfg.patch_size),
        )
        self.state_proj = nn.Linear(cfg.state_dim * cfg.tubelet_size, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, video: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        # video: (B, T, C, H, W) -> (B, C, T, H, W)
        bsz, t_len = video.shape[:2]
        x = video.permute(0, 2, 1, 3, 4).contiguous()
        x = self.proj(x)  # (B, D, T_p, H_p, W_p)
        t_p = x.size(2)
        # (B, T_p, H_p * W_p, D)
        x = x.flatten(3).permute(0, 2, 3, 1).contiguous()
        if state is not None:
            # Group proprioception per tubelet: (B, T_p, tubelet_size * state_dim)
            s_grouped = state.reshape(bsz, t_p, -1)
            s_emb = self.state_proj(s_grouped).unsqueeze(2)  # (B, T_p, 1, D)
            x = x + s_emb
        return self.norm(x.reshape(bsz, t_p * self.cfg.spatial_patches, self.cfg.d_model))


class EdgeVJEPA(nn.Module):
    """Action-Conditioned Edge V-JEPA with EMA Target Encoder and Latent Predictor."""

    def __init__(self, cfg: EdgeVJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        num_tokens = cfg.num_tokens

        self.tokenizer = TubeletTokenizer(cfg)
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, cfg.d_model) * 0.02)
        self.context_encoder = TransformerBlockStack(
            cfg.d_model, cfg.n_heads, cfg.encoder_layers, cfg.dropout
        )

        # Target branch (EMA stop-gradient)
        self.target_tokenizer = copy.deepcopy(self.tokenizer)
        self.target_pos_embed = copy.deepcopy(self.pos_embed)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self._target_parameters():
            p.requires_grad_(False)

        # Action-conditioned predictor
        self.pred_in = nn.Linear(cfg.d_model, cfg.predictor_dim)
        self.action_proj = nn.Linear(cfg.action_dim * cfg.tubelet_size, cfg.predictor_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, cfg.predictor_dim) * 0.02)
        self.pred_pos_embed = nn.Parameter(torch.randn(1, num_tokens, cfg.predictor_dim) * 0.02)
        self.predictor = TransformerBlockStack(
            cfg.predictor_dim, cfg.n_heads, cfg.predictor_layers, cfg.dropout
        )
        self.pred_out = nn.Linear(cfg.predictor_dim, cfg.d_model)

    def _context_parameters(self):
        yield from self.tokenizer.parameters()
        yield self.pos_embed
        yield from self.context_encoder.parameters()

    def _target_parameters(self):
        yield from self.target_tokenizer.parameters()
        yield self.target_pos_embed
        yield from self.target_encoder.parameters()

    @torch.no_grad()
    def update_ema(self, momentum: float | None = None) -> None:
        m = self.cfg.ema_momentum if momentum is None else momentum
        for p_ctx, p_tgt in zip(self._context_parameters(), self._target_parameters()):
            p_tgt.data.mul_(m).add_(p_ctx.data, alpha=1.0 - m)

    def encode_context(
        self, video_ctx: torch.Tensor, state_ctx: torch.Tensor | None = None
    ) -> torch.Tensor:
        tokens = self.tokenizer(video_ctx, state_ctx)
        n_tok = tokens.size(1)
        return self.context_encoder(tokens + self.pos_embed[:, :n_tok, :])

    def predict_future(
        self,
        ctx_latents: torch.Tensor,
        future_actions: torch.Tensor,
        ctx_steps: int,
        fut_steps: int,
    ) -> torch.Tensor:
        """Predict future tubelet latents conditioned on candidate actions.

        Args:
            ctx_latents: (B, ctx_steps * S, d_model)
            future_actions: (B, fut_steps * tubelet_size, action_dim)
        """
        bsz = ctx_latents.size(0)
        s_patches = self.cfg.spatial_patches
        n_ctx = ctx_steps * s_patches
        n_fut = fut_steps * s_patches

        pred_ctx = self.pred_in(ctx_latents) + self.pred_pos_embed[:, :n_ctx, :]

        # Group actions per future tubelet: (B, fut_steps, tubelet_size * action_dim)
        act_grouped = future_actions.reshape(bsz, fut_steps, -1)
        act_emb = self.action_proj(act_grouped).unsqueeze(2)  # (B, fut_steps, 1, pred_dim)
        act_tokens = act_emb.expand(-1, -1, s_patches, -1).reshape(bsz, n_fut, -1)

        mask_tokens = (
            self.mask_token.expand(bsz, n_fut, -1)
            + self.pred_pos_embed[:, n_ctx : n_ctx + n_fut, :]
            + act_tokens
        )
        pred_seq = torch.cat([pred_ctx, mask_tokens], dim=1)
        pred_out = self.pred_out(self.predictor(pred_seq)[:, -n_fut:, :])
        return F.layer_norm(pred_out, (pred_out.size(-1),))

    def forward(
        self,
        video: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        ctx_steps: int | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for action-conditioned video-to-latent JEPA.

        Args:
            video: (B, T, C, H, W)
            state: (B, T, state_dim)
            actions: (B, T, action_dim) where actions[:, t] transitions into frame t
        """
        t_p = self.cfg.t_patches
        ctx_steps = (t_p // 2) if ctx_steps is None else ctx_steps
        fut_steps = t_p - ctx_steps
        ctx_frames = ctx_steps * self.cfg.tubelet_size
        s_patches = self.cfg.spatial_patches

        ctx_latents = self.encode_context(video[:, :ctx_frames], state[:, :ctx_frames])

        with torch.no_grad():
            tgt_all = self.target_encoder(self.target_tokenizer(video, state) + self.target_pos_embed)
            tgt_fut = tgt_all[:, ctx_steps * s_patches :, :]
            tgt_fut = F.layer_norm(tgt_fut, (tgt_fut.size(-1),))

        pred_fut = self.predict_future(
            ctx_latents,
            actions[:, ctx_frames:],
            ctx_steps=ctx_steps,
            fut_steps=fut_steps,
        )
        return pred_fut, tgt_fut, ctx_latents

    @torch.no_grad()
    def plan_mpc(
        self,
        ctx_video: torch.Tensor,
        ctx_state: torch.Tensor,
        goal_video: torch.Tensor,
        goal_state: torch.Tensor,
        candidate_actions: torch.Tensor,
    ) -> Tuple[int, torch.Tensor]:
        """Rank K candidate action sequences in parallel against a goal latent state.

        Args:
            ctx_video: (1, ctx_frames, C, H, W)
            ctx_state: (1, ctx_frames, state_dim)
            goal_video: (1, fut_frames, C, H, W)
            goal_state: (1, fut_frames, state_dim)
            candidate_actions: (K, fut_frames, action_dim)
        """
        k_cands = candidate_actions.size(0)
        ctx_steps = ctx_video.size(1) // self.cfg.tubelet_size
        fut_steps = goal_video.size(1) // self.cfg.tubelet_size
        s_patches = self.cfg.spatial_patches

        ctx_lat = self.encode_context(ctx_video, ctx_state).expand(k_cands, -1, -1)
        pred_fut = self.predict_future(ctx_lat, candidate_actions, ctx_steps=ctx_steps, fut_steps=fut_steps)

        goal_tok = self.target_tokenizer(goal_video, goal_state)
        n_ctx = ctx_steps * s_patches
        n_fut = fut_steps * s_patches
        goal_lat = self.target_encoder(goal_tok + self.target_pos_embed[:, n_ctx : n_ctx + n_fut, :])
        goal_lat = F.layer_norm(goal_lat, (goal_lat.size(-1),)).expand(k_cands, -1, -1)

        # Mean latent distance over the final future tubelet
        last_pred = pred_fut[:, -s_patches:, :]
        last_goal = goal_lat[:, -s_patches:, :]
        costs = F.smooth_l1_loss(last_pred, last_goal, reduction="none").mean(dim=(1, 2))
        best_idx = int(torch.argmin(costs).item())
        return best_idx, costs


def _variance_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return torch.mean(F.relu(gamma - std))


def _covariance_loss(z: torch.Tensor) -> torch.Tensor:
    n, d = z.shape
    if n <= 1:
        return z.new_zeros(())
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / (n - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return off_diag.pow(2).sum() / d


def vjepa_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    context_latents: torch.Tensor,
    sim_weight: float = 1.0,
    var_weight: float = 0.1,
    cov_weight: float = 0.04,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    pred_loss = F.smooth_l1_loss(pred, target)
    flat_ctx = context_latents.reshape(-1, context_latents.size(-1))
    var_loss = _variance_loss(flat_ctx)
    cov_loss = _covariance_loss(flat_ctx)
    total = sim_weight * pred_loss + var_weight * var_loss + cov_weight * cov_loss
    return total, {
        "total": float(total.detach()),
        "pred": float(pred_loss.detach()),
        "var": float(var_loss.detach()),
        "cov": float(cov_loss.detach()),
    }
