"""Action-conditioned Edge V-JEPA architecture for single-GPU robotics."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def encode_prompts(prompts: str | Iterable[str], max_len: int = 32) -> torch.Tensor:
    """Convert string prompt(s) into fixed-length UTF-8 byte token IDs (B, max_len)."""
    if isinstance(prompts, str):
        items: List[str] = [prompts]
    else:
        items = list(prompts)
    out = torch.zeros(len(items), max_len, dtype=torch.long)
    for i, text in enumerate(items):
        raw = text.strip().lower().encode("utf-8")[:max_len]
        if raw:
            out[i, : len(raw)] = torch.tensor(list(raw), dtype=torch.long)
    return out


@dataclass
class EdgeVJEPAConfig:
    img_size: int = 64
    patch_size: int = 8
    in_channels: int = 3
    num_frames: int = 8
    tubelet_size: int = 2
    state_dim: int = 4
    action_dim: int = 2
    text_vocab_size: int = 256
    max_text_len: int = 32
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


class TextCommandEncoder(nn.Module):
    """Lightweight byte-level text command encoder for edge language conditioning."""

    def __init__(self, vocab_size: int, max_len: int, out_dim: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, out_dim, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, max_len, out_dim) * 0.02)
        self.proj = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, text_ids: torch.Tensor) -> torch.Tensor:
        # text_ids: (B, L) -> (B, 1, out_dim)
        mask = (text_ids != 0).unsqueeze(-1).float()
        x = self.embed(text_ids) + self.pos[:, : text_ids.size(1), :]
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.proj(pooled).unsqueeze(1)


class EdgeVJEPA(nn.Module):
    """Action- and Language-Conditioned Edge V-JEPA with EMA Target Encoder."""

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

        # Action- and language-conditioned predictor
        self.text_encoder = TextCommandEncoder(
            cfg.text_vocab_size, cfg.max_text_len, cfg.predictor_dim
        )
        self.pred_in = nn.Linear(cfg.d_model, cfg.predictor_dim)
        self.action_proj = nn.Linear(cfg.action_dim * cfg.tubelet_size, cfg.predictor_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, cfg.predictor_dim) * 0.02)
        self.pred_pos_embed = nn.Parameter(torch.randn(1, num_tokens, cfg.predictor_dim) * 0.02)
        self.predictor = TransformerBlockStack(
            cfg.predictor_dim, cfg.n_heads, cfg.predictor_layers, cfg.dropout
        )
        self.pred_out = nn.Linear(cfg.predictor_dim, cfg.d_model)

        self._freeze_target_mode()

    def _freeze_target_mode(self) -> None:
        # The EMA target branch is a teacher: dropout there only adds noise to the targets.
        self.target_tokenizer.eval()
        self.target_encoder.eval()

    def train(self, mode: bool = True) -> "EdgeVJEPA":
        super().train(mode)
        self._freeze_target_mode()
        return self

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

    def _encode_tubelets(
        self,
        tokenizer: TubeletTokenizer,
        pos_embed: torch.Tensor,
        encoder: TransformerBlockStack,
        video: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode each tubelet independently (spatial attention per tubelet, no cross-tubelet leakage)."""
        bsz = video.size(0)
        t_p = video.size(1) // self.cfg.tubelet_size
        s_p = self.cfg.spatial_patches
        tokens = tokenizer(video, state) + pos_embed[:, : t_p * s_p, :]
        # (B * T_p, S, D) -> spatial self-attention -> (B, T_p * S, D)
        lat = encoder(tokens.reshape(bsz * t_p, s_p, self.cfg.d_model))
        return lat.reshape(bsz, t_p * s_p, self.cfg.d_model)

    def encode_context(
        self, video_ctx: torch.Tensor, state_ctx: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._encode_tubelets(self.tokenizer, self.pos_embed, self.context_encoder, video_ctx, state_ctx)

    def predict_future(
        self,
        ctx_latents: torch.Tensor,
        future_actions: torch.Tensor,
        ctx_steps: int,
        fut_steps: int,
        text_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict future tubelet latents conditioned on candidate actions and optional text command.

        Args:
            ctx_latents: (B, ctx_steps * S, d_model)
            future_actions: (B, fut_steps * tubelet_size, action_dim)
            text_ids: optional (B, L) UTF-8 token IDs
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
        if text_ids is not None:
            text_tok = self.text_encoder(text_ids)  # (B, 1, pred_dim)
            pred_seq = torch.cat([text_tok, pred_ctx, mask_tokens], dim=1)
        else:
            pred_seq = torch.cat([pred_ctx, mask_tokens], dim=1)
        pred_out = self.pred_out(self.predictor(pred_seq)[:, -n_fut:, :])
        return F.layer_norm(pred_out, (pred_out.size(-1),))

    def forward(
        self,
        video: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        ctx_steps: int | None = None,
        text_ids: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for action- and language-conditioned video-to-latent JEPA."""
        t_p = self.cfg.t_patches
        ctx_steps = (t_p // 2) if ctx_steps is None else ctx_steps
        fut_steps = t_p - ctx_steps
        ctx_frames = ctx_steps * self.cfg.tubelet_size
        s_patches = self.cfg.spatial_patches

        ctx_latents = self.encode_context(video[:, :ctx_frames], state[:, :ctx_frames])

        with torch.no_grad():
            tgt_all = self._encode_tubelets(
                self.target_tokenizer, self.target_pos_embed, self.target_encoder, video, state
            )
            tgt_fut = tgt_all[:, ctx_steps * s_patches :, :]
            tgt_fut = F.layer_norm(tgt_fut, (tgt_fut.size(-1),))

        pred_fut = self.predict_future(
            ctx_latents,
            actions[:, ctx_frames:],
            ctx_steps=ctx_steps,
            fut_steps=fut_steps,
            text_ids=text_ids,
        )
        return pred_fut, tgt_fut, ctx_latents

    @torch.no_grad()
    def goal_latents(
        self,
        ctx_video: torch.Tensor,
        ctx_state: torch.Tensor,
        goal_video: torch.Tensor,
        goal_state: torch.Tensor,
    ) -> torch.Tensor:
        """Target-encoder latents of the goal frames, computed the way training targets are.

        Training encodes the *whole* clip (context + future) with the target encoder and keeps the
        future tokens, so the future latents are contextualised by the earlier frames. The goal is
        therefore encoded together with the context clip; encoding it alone (as an earlier version did)
        gives latents from a different distribution than the predictor was trained to match.

        Returns (B, fut_steps * spatial_patches, d_model).
        """
        full_video = torch.cat([ctx_video, goal_video], dim=1)
        full_state = torch.cat([ctx_state, goal_state], dim=1)
        n_ctx = (ctx_video.size(1) // self.cfg.tubelet_size) * self.cfg.spatial_patches
        latents = self._encode_tubelets(
            self.target_tokenizer, self.target_pos_embed, self.target_encoder, full_video, full_state
        )
        latents = latents[:, n_ctx:, :]
        return F.layer_norm(latents, (latents.size(-1),))

    @torch.no_grad()
    def plan_mpc(
        self,
        ctx_video: torch.Tensor,
        ctx_state: torch.Tensor,
        goal_video: torch.Tensor,
        goal_state: torch.Tensor,
        candidate_actions: torch.Tensor,
        text_ids: torch.Tensor | None = None,
    ) -> Tuple[int, torch.Tensor]:
        """Rank K candidate action sequences in parallel against a goal latent state.

        ``goal_video`` / ``goal_state`` are the frames to reach (``fut_frames`` of them; a single goal
        observation can be repeated). Cost is the latent distance on the final future tubelet.
        """
        k_cands = candidate_actions.size(0)
        if ctx_video.size(0) != 1 or goal_video.size(0) != 1:
            raise ValueError("plan_mpc expects a single context/goal (batch size 1)")
        ctx_steps = ctx_video.size(1) // self.cfg.tubelet_size
        fut_steps = goal_video.size(1) // self.cfg.tubelet_size
        if ctx_steps < 1 or fut_steps < 1 or ctx_steps + fut_steps > self.cfg.t_patches:
            raise ValueError("context/goal lengths do not fit the model's num_frames")
        if candidate_actions.shape[1:] != (fut_steps * self.cfg.tubelet_size, self.cfg.action_dim):
            raise ValueError(
                f"candidate_actions must be (K, {fut_steps * self.cfg.tubelet_size}, {self.cfg.action_dim}), "
                f"got {tuple(candidate_actions.shape)}"
            )
        s_patches = self.cfg.spatial_patches

        ctx_lat = self.encode_context(ctx_video, ctx_state).expand(k_cands, -1, -1)
        exp_text = text_ids.expand(k_cands, -1) if text_ids is not None else None
        pred_fut = self.predict_future(
            ctx_lat, candidate_actions, ctx_steps=ctx_steps, fut_steps=fut_steps, text_ids=exp_text
        )
        goal_lat = self.goal_latents(ctx_video, ctx_state, goal_video, goal_state).expand(k_cands, -1, -1)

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
