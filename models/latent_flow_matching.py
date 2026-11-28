"""Directed Holistic Latent Flow Matching with x0-prediction and Conformer-DiT-1D.

Fixes all five structural root causes of motion jitter in raw-space DiffSHEG FM:
1. Operates in the frozen 4x-downsampled Gesture / 2x-downsampled Expression
   Temporal 1D-Conv VAE latent space (guarantees motion-manifold smoothness).
2. Uses direct x0-prediction (clean latent prediction) instead of v-prediction,
   so temporal velocity/acceleration losses never vanish as O(t^2) near t -> 0
   and the network predicts smooth clean latents rather than white noise.
3. Replaces LinearTemporalSelfAttention with Standard Multi-Head Self-Attention
   + RoPE + Depthwise-Separable 1D Convolution (strong local temporal bias) +
   AdaLN-Zero conditioning, with zero BatchNorm layers.
4. Supports explicit clean latent prefix conditioning with training-time
   low-frequency prefix drift augmentation to match self-generated rollout history.
5. Fast 25-step Heun/Midpoint ODE integration landing directly on x0_hat at t->0.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """t: [B] in [0, 1] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1)
    )
    args = (t.float() * 1000.0)[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(dtype=t.dtype)


def apply_rope_1d(x: torch.Tensor) -> torch.Tensor:
    """Apply 1D Rotary Positional Embeddings to [B, H, T, Dh]."""
    B, H, T, Dh = x.shape
    half = Dh // 2
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(half, 1)
    )
    angles = pos[:, None] * freqs[None, :]  # [T, half]
    cos = torch.cos(angles)[None, None, :, :].to(x.dtype)
    sin = torch.sin(angles)[None, None, :, :].to(x.dtype)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if Dh > 2 * half:
        out = torch.cat([out, x[..., 2 * half :]], dim=-1)
    return out


class StandardRoPESelfAttention(nn.Module):
    """Exact Multi-Head Self-Attention with 1D RoPE (replaces Linear Attention)."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope_1d(q)
        k = apply_rope_1d(k)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        return self.proj(attn_out)


class DepthwiseConvModule(nn.Module):
    """Conformer-style gated depthwise 1D conv for local temporal continuity."""

    def __init__(self, dim: int, kernel_size: int = 3, dropout: float = 0.0):
        super().__init__()
        self.pw1 = nn.Linear(dim, dim * 2)
        self.dw = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2,
            groups=dim,
        )
        self.norm = nn.GroupNorm(8, dim)
        self.pw2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.pw1(x).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)
        h = self.dw(h.transpose(1, 2))
        h = F.silu(self.norm(h)).transpose(1, 2)
        return self.dropout(self.pw2(h))


class LinearAttention1D(nn.Module):
    """Global low-rank linear self-attention (for controlled Round-4 ablation vs RoPE+Conv)."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = F.softmax(q.view(B, T, H, Dh), dim=-1)
        k = F.softmax(k.view(B, T, H, Dh), dim=1)
        v = v.view(B, T, H, Dh)
        ctx = torch.einsum("bthd,bthl->bhdl", k, v)
        out = torch.einsum("bthd,bhdl->bthl", q, ctx).reshape(B, T, D)
        return self.proj(out)


class ConformerDiTBlock1D(nn.Module):
    """AdaLN-Zero block combining RoPE Self-Attention + Depthwise Conv1D + FFN.

    When attn_type='linear', replaces RoPE+Conv with DiffSHEG-style Linear Attention
    for controlled architecture ablation.
    """

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.05,
        attn_type: str = "rope_conformer",
    ):
        super().__init__()
        self.attn_type = attn_type
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        if attn_type == "linear":
            self.attn = LinearAttention1D(dim, num_heads, dropout=dropout)
            self.norm_conv = None
            self.conv = None
        else:
            self.attn = StandardRoPESelfAttention(dim, num_heads, dropout=dropout)
            self.norm_conv = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.conv = DepthwiseConvModule(dim, kernel_size=3, dropout=dropout)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

        # 9 modulation vectors (6 if linear without conv)
        n_mod = 6 if attn_type == "linear" else 9
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, dim * n_mod),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        cond_in = cond.unsqueeze(1) if cond.dim() == 2 else cond
        if self.attn_type == "linear":
            s1, g1, a1, s3, g3, a3 = self.adaLN(cond_in).chunk(6, dim=-1)
            h = self.norm1(x) * (1.0 + g1) + s1
            x = x + a1 * self.attn(h)
            h = self.norm2(x) * (1.0 + g3) + s3
            x = x + a3 * self.ffn(h)
            return x

        mods = self.adaLN(cond_in).chunk(9, dim=-1)
        s1, g1, a1, s2, g2, a2, s3, g3, a3 = mods

        h = self.norm1(x) * (1.0 + g1) + s1
        x = x + a1 * self.attn(h)

        h = self.norm_conv(x) * (1.0 + g2) + s2
        x = x + a2 * self.conv(h)

        h = self.norm2(x) * (1.0 + g3) + s3
        x = x + a3 * self.ffn(h)
        return x


class AudioEncoder1D(nn.Module):
    """Encode frame-level Mel + HuBERT to 2x (exp) and 2x/4x (ges) temporal rates (no BatchNorm)."""

    def __init__(
        self,
        mel_dim: int = 128,
        hubert_dim: int = 1024,
        exp_aud_dim: int = 192,
        ges_aud_dim: int = 256,
        ges_downsample: int = 4,
    ):
        super().__init__()
        if ges_downsample not in (2, 4):
            raise ValueError(f"ges_downsample must be 2 or 4, got {ges_downsample}")
        self.ges_downsample = ges_downsample
        self.mel_proj = nn.Sequential(
            nn.LayerNorm(mel_dim),
            nn.Linear(mel_dim, 128),
            nn.SiLU(),
        )
        self.hub_proj = nn.Sequential(
            nn.LayerNorm(hubert_dim),
            nn.Linear(hubert_dim, 256),
            nn.SiLU(),
        )
        fused = 128 + 256
        # Stage 1: 34 -> 17 (2x down, aligned with ExpressionVAE)
        self.stage_2x = nn.Sequential(
            nn.Conv1d(fused, exp_aud_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, exp_aud_dim),
            nn.SiLU(),
            nn.Conv1d(exp_aud_dim, exp_aud_dim, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, exp_aud_dim),
            nn.SiLU(),
            nn.Conv1d(exp_aud_dim, exp_aud_dim, kernel_size=3, padding=1),
        )
        # Stage 2: 18 -> 9 (4x down) or 17 -> 17 (2x aligned)
        stage2_conv = (
            nn.Conv1d(exp_aud_dim, ges_aud_dim, kernel_size=4, stride=2, padding=1)
            if ges_downsample == 4
            else nn.Conv1d(exp_aud_dim, ges_aud_dim, kernel_size=3, stride=1, padding=1)
        )
        self.stage_4x = nn.Sequential(
            nn.GroupNorm(8, exp_aud_dim),
            nn.SiLU(),
            stage2_conv,
            nn.GroupNorm(8, ges_aud_dim),
            nn.SiLU(),
            nn.Conv1d(ges_aud_dim, ges_aud_dim, kernel_size=3, padding=1),
        )

    def forward(self, mel: torch.Tensor, hubert: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """mel: [B, T, 128], hubert: [B, T, 1024] -> aud_2x [B, T//2, D_exp], aud_ges [B, T_ges, D_ges]."""
        # log1p compresses raw mel power spikes (0..3000) into a clean ~[0, 8] scale
        mel_feat = self.mel_proj(torch.log1p(mel.clamp_min(0.0)))
        hub_feat = self.hub_proj(hubert)
        x = torch.cat([mel_feat, hub_feat], dim=-1).transpose(1, 2)  # [B, C, T]
        # Stage 2x matches ExpressionVAE (pad only if odd; cat works in bf16 CUDA)
        x_2 = torch.cat([x, x[:, :, -1:]], dim=-1) if (x.shape[-1] % 2 != 0) else x
        aud_2x = self.stage_2x(x_2)  # T=34 -> 17
        # Stage 2 matches GestureVAE (pad to even before stride-2 when 4x; 1:1 when 2x)
        if self.ges_downsample == 4:
            aud_2x_in = torch.cat([aud_2x, aud_2x[:, :, -1:]], dim=-1) if (aud_2x.shape[-1] % 2 != 0) else aud_2x
        else:
            aud_2x_in = aud_2x
        aud_4x = self.stage_4x(aud_2x_in)
        return aud_2x.transpose(1, 2), aud_4x.transpose(1, 2)


class DirectedLatentFlowModel(nn.Module):
    """Two-stream directed Expression -> Gesture Conformer-DiT-1D latent predictor."""

    def __init__(
        self,
        ges_latent_dim: int = 64,
        exp_latent_dim: int = 32,
        num_speakers: int = 30,
        exp_dim: int = 256,
        exp_layers: int = 6,
        exp_heads: int = 4,
        ges_dim: int = 384,
        ges_layers: int = 8,
        ges_heads: int = 6,
        dropout: float = 0.05,
        attn_type: str = "rope_conformer",
        use_expr_to_ges: bool = True,
        pred_type: str = "x0",
        ges_downsample: int = 4,
        per_token_cond: bool = False,
        ges_adaln_smooth: bool = False,
    ):
        super().__init__()
        self.ges_latent_dim = ges_latent_dim
        self.exp_latent_dim = exp_latent_dim
        self.num_speakers = num_speakers
        self.attn_type = attn_type
        self.use_expr_to_ges = use_expr_to_ges
        self.pred_type = pred_type
        self.ges_downsample = ges_downsample
        self.per_token_cond = per_token_cond
        self.ges_adaln_smooth = ges_adaln_smooth

        self.audio_encoder = AudioEncoder1D(
            mel_dim=128, hubert_dim=1024, exp_aud_dim=192, ges_aud_dim=256,
            ges_downsample=ges_downsample,
        )

        # Shared time & speaker embeddings (separate projections into each branch's cond_dim)
        self.exp_time_mlp = nn.Sequential(
            nn.Linear(exp_dim, exp_dim), nn.SiLU(), nn.Linear(exp_dim, exp_dim)
        )
        self.exp_spk_emb = nn.Embedding(num_speakers, exp_dim)

        self.ges_time_mlp = nn.Sequential(
            nn.Linear(ges_dim, ges_dim), nn.SiLU(), nn.Linear(ges_dim, ges_dim)
        )
        self.ges_spk_emb = nn.Embedding(num_speakers, ges_dim)

        # Learnable positional embedding only needed when attn_type == 'linear' (no RoPE)
        self.exp_pos_emb = nn.Parameter(torch.randn(1, 32, exp_dim) * 0.02) if attn_type == "linear" else None
        self.ges_pos_emb = nn.Parameter(torch.randn(1, 32, ges_dim) * 0.02) if attn_type == "linear" else None

        # Expression stream: [z_exp_t, prefix_exp, mask_exp, aud_2x (192)]
        self.exp_in = nn.Linear(exp_latent_dim * 2 + 1 + 192, exp_dim)
        self.exp_blocks = nn.ModuleList([
            ConformerDiTBlock1D(exp_dim, exp_dim, exp_heads, mlp_ratio=4.0, dropout=dropout, attn_type=attn_type)
            for _ in range(exp_layers)
        ])
        self.exp_out_norm = nn.LayerNorm(exp_dim)
        self.exp_out = nn.Linear(exp_dim, exp_latent_dim)

        # Directed Expression -> Gesture bridge (downsample 17->18 -> 9 for 4x, or 17->17 for 2x)
        exp2ges_conv = (
            nn.Conv1d(exp_latent_dim, 96, kernel_size=4, stride=2, padding=1)
            if ges_downsample == 4
            else nn.Conv1d(exp_latent_dim, 96, kernel_size=3, stride=1, padding=1)
        )
        self.exp_to_ges = nn.Sequential(
            exp2ges_conv,
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv1d(96, 96, kernel_size=3, padding=1),
        )

        # Gesture stream: [z_ges_t, prefix_ges, mask_ges, aud_4x (256), exp_cond (96)]
        self.ges_in = nn.Linear(ges_latent_dim * 2 + 1 + 256 + 96, ges_dim)
        self.ges_blocks = nn.ModuleList([
            ConformerDiTBlock1D(ges_dim, ges_dim, ges_heads, mlp_ratio=4.0, dropout=dropout, attn_type=attn_type)
            for _ in range(ges_layers)
        ])
        self.ges_out_norm = nn.LayerNorm(ges_dim)
        self.ges_out = nn.Linear(ges_dim, ges_latent_dim)

        # Optional per-token Audio + Expression AdaLN-Zero modulation injected into every block
        if per_token_cond:
            self.exp_aud_adaln = nn.Sequential(
                nn.LayerNorm(192),
                nn.Linear(192, exp_dim),
                nn.SiLU(),
                nn.Linear(exp_dim, exp_dim),
            )
            self.ges_aud_adaln = nn.Sequential(
                nn.LayerNorm(256),
                nn.Linear(256, ges_dim),
                nn.SiLU(),
                nn.Linear(ges_dim, ges_dim),
            )
            self.ges_exp_adaln = nn.Sequential(
                nn.LayerNorm(96),
                nn.Linear(96, ges_dim),
                nn.SiLU(),
                nn.Linear(ges_dim, ges_dim),
            )
        else:
            self.exp_aud_adaln = None
            self.ges_aud_adaln = None
            self.ges_exp_adaln = None

    def forward(
        self,
        z_ges_t: torch.Tensor,
        z_exp_t: torch.Tensor,
        t: torch.Tensor,
        mel: torch.Tensor,
        hubert: torch.Tensor,
        speaker_id: torch.Tensor,
        prefix_ges: Optional[torch.Tensor] = None,
        mask_ges: Optional[torch.Tensor] = None,
        prefix_exp: Optional[torch.Tensor] = None,
        mask_exp: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict (z_ges_out, z_exp_out): clean x0 in x0-mode, or velocity v in v-mode."""
        B = z_ges_t.shape[0]
        if prefix_ges is None:
            prefix_ges = torch.zeros_like(z_ges_t)
        if mask_ges is None:
            mask_ges = torch.zeros(B, z_ges_t.shape[1], 1, device=z_ges_t.device, dtype=z_ges_t.dtype)
        if prefix_exp is None:
            prefix_exp = torch.zeros_like(z_exp_t)
        if mask_exp is None:
            mask_exp = torch.zeros(B, z_exp_t.shape[1], 1, device=z_exp_t.device, dtype=z_exp_t.dtype)

        aud_2x, aud_4x = self.audio_encoder(mel, hubert)

        spk = speaker_id.long().clamp(0, self.num_speakers - 1)
        exp_cond_vec = self.exp_time_mlp(sinusoidal_time_embedding(t, self.exp_in.out_features)) + self.exp_spk_emb(spk)
        ges_cond_vec = self.ges_time_mlp(sinusoidal_time_embedding(t, self.ges_in.out_features)) + self.ges_spk_emb(spk)

        # 1) Expression stream
        h_e = self.exp_in(torch.cat([z_exp_t, prefix_exp * mask_exp, mask_exp, aud_2x], dim=-1))
        if self.exp_pos_emb is not None:
            h_e = h_e + self.exp_pos_emb[:, : h_e.shape[1]]
        exp_blk_cond = (
            exp_cond_vec.unsqueeze(1) + self.exp_aud_adaln(aud_2x)
            if self.per_token_cond
            else exp_cond_vec
        )
        for blk in self.exp_blocks:
            h_e = blk(h_e, exp_blk_cond)
        z_exp_out = self.exp_out(self.exp_out_norm(h_e))

        # Directed Expression -> Gesture conditioning (stop-gradient, clean x0 estimate, known prefix clamped)
        if self.use_expr_to_ges:
            if self.pred_type == "v":
                exp_clean = z_exp_t - t.view(B, 1, 1).to(z_exp_t.dtype) * z_exp_out
            else:
                exp_clean = z_exp_out
            exp_for_ges = torch.where(mask_exp > 0.5, prefix_exp, exp_clean).detach().transpose(1, 2)
            if self.ges_downsample == 4 and exp_for_ges.shape[-1] % 2 != 0:
                exp_for_ges = torch.cat([exp_for_ges, exp_for_ges[:, :, -1:]], dim=-1)
            exp_cond_4x = self.exp_to_ges(exp_for_ges).transpose(1, 2)
        else:
            exp_cond_4x = torch.zeros(B, z_ges_t.shape[1], 96, device=z_ges_t.device, dtype=z_ges_t.dtype)

        # 2) Gesture stream
        h_g = self.ges_in(torch.cat([z_ges_t, prefix_ges * mask_ges, mask_ges, aud_4x, exp_cond_4x], dim=-1))
        if self.ges_pos_emb is not None:
            h_g = h_g + self.ges_pos_emb[:, : h_g.shape[1]]
        if self.per_token_cond:
            ges_tok_mod = self.ges_aud_adaln(aud_4x) + self.ges_exp_adaln(exp_cond_4x)
            if self.ges_adaln_smooth and ges_tok_mod.shape[1] >= 5:
                # Zero-phase binomial [1,4,6,4,1]/16 temporal low-pass on gesture AdaLN gate:
                # keeps prosodic 0-2.5 Hz per-token rhythm while blocking 4-7.5 Hz consonant ripple bleed-through.
                k_lp = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=ges_tok_mod.device, dtype=ges_tok_mod.dtype) / 16.0
                c_mod = ges_tok_mod.shape[-1]
                x_t = ges_tok_mod.transpose(1, 2)
                x_pad = torch.cat([x_t[:, :, :1], x_t[:, :, :1], x_t, x_t[:, :, -1:], x_t[:, :, -1:]], dim=-1)
                ges_tok_mod = F.conv1d(x_pad, k_lp.view(1, 1, 5).expand(c_mod, 1, 5), groups=c_mod).transpose(1, 2)
            ges_blk_cond = ges_cond_vec.unsqueeze(1) + ges_tok_mod
        else:
            ges_blk_cond = ges_cond_vec
        for blk in self.ges_blocks:
            h_g = blk(h_g, ges_blk_cond)
        z_ges_out = self.ges_out(self.ges_out_norm(h_g))

        return z_ges_out, z_exp_out


class LatentFlowMatcher:
    """x0- or v-prediction Conditional Flow Matching with Logit-Normal sampling & Heun/Euler ODE."""

    def __init__(self, eps_t: float = 1e-3, pred_type: str = "x0"):
        if pred_type not in ("x0", "v"):
            raise ValueError(f"Unsupported pred_type: {pred_type}")
        self.eps_t = eps_t
        self.pred_type = pred_type

    def sample_flow_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """85% Logit-Normal(0, 1) + 15% Uniform[0, 1], clamped away from 0/1."""
        t_ln = torch.sigmoid(torch.randn(batch_size, device=device))
        t_u = torch.rand(batch_size, device=device)
        use_u = torch.rand(batch_size, device=device) < 0.15
        t = torch.where(use_u, t_u, t_ln)
        return t.clamp(self.eps_t, 1.0 - self.eps_t)

    @staticmethod
    def corrupt_prefix(prefix: torch.Tensor, mask: torch.Tensor, drift_std: float = 0.10, white_std: float = 0.04) -> torch.Tensor:
        """Add low-frequency drift + mild white noise to prefix latents during training."""
        if drift_std <= 0 and white_std <= 0:
            return torch.where(mask > 0.5, prefix, torch.zeros_like(prefix))
        B, T, D = prefix.shape
        drift_const = torch.randn(B, 1, D, device=prefix.device, dtype=prefix.dtype) * drift_std
        ramp = torch.linspace(-0.5, 0.5, T, device=prefix.device, dtype=prefix.dtype).view(1, T, 1)
        drift_slope = torch.randn(B, 1, D, device=prefix.device, dtype=prefix.dtype) * (drift_std * 0.5)
        white = torch.randn_like(prefix) * white_std
        corrupted = prefix + drift_const + ramp * drift_slope + white
        return torch.where(mask > 0.5, corrupted, torch.zeros_like(prefix))

    @staticmethod
    def apply_audio_specaug(mel: torch.Tensor, hubert: torch.Tensor, prob: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
        """Light SpecAugment: random short temporal span masking + mild Gaussian jitter."""
        if prob <= 0:
            return mel, hubert
        B, T, _ = mel.shape
        device = mel.device
        do_aug = torch.rand(B, device=device) < prob
        if not do_aug.any():
            return mel, hubert
        mel_out = mel.clone()
        hub_out = hubert.clone()
        # Time mask of width 2..5 frames
        widths = torch.randint(2, 6, (B,), device=device)
        starts = torch.randint(0, max(1, T - 5), (B,), device=device)
        t_idx = torch.arange(T, device=device).unsqueeze(0)
        t_mask = do_aug.unsqueeze(1) & (t_idx >= starts.unsqueeze(1)) & (t_idx < (starts + widths).unsqueeze(1))
        t_mask_3 = t_mask.unsqueeze(-1)
        mel_out = torch.where(t_mask_3, torch.zeros_like(mel_out), mel_out)
        hub_out = torch.where(t_mask_3, torch.zeros_like(hub_out), hub_out)
        # Light feature noise on HuBERT (std=0.05) to prevent memorizing training clips
        hub_out = hub_out + torch.randn_like(hub_out) * (0.05 * do_aug.to(hub_out.dtype).view(B, 1, 1))
        return mel_out, hub_out

    def training_loss(
        self,
        model: DirectedLatentFlowModel,
        z_ges_0: torch.Tensor,
        z_exp_0: torch.Tensor,
        mel: torch.Tensor,
        hubert: torch.Tensor,
        speaker_id: torch.Tensor,
        z_ges_pref: Optional[torch.Tensor] = None,
        z_exp_pref: Optional[torch.Tensor] = None,
        prefix_ges_tokens: int = 5,
        prefix_exp_tokens: int = 10,
        uncond_prob: float = 0.25,
        audio_drop_prob: float = 0.10,
        use_prefix_drift: bool = True,
        audio_specaug_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        B = z_ges_0.shape[0]
        device = z_ges_0.device
        t = self.sample_flow_time(B, device)
        t_exp = t.view(B, 1, 1)

        # Prefix masks
        has_prefix = torch.rand(B, device=device) >= uncond_prob
        mask_ges = torch.zeros(B, z_ges_0.shape[1], 1, device=device, dtype=z_ges_0.dtype)
        mask_exp = torch.zeros(B, z_exp_0.shape[1], 1, device=device, dtype=z_exp_0.dtype)
        mask_ges[has_prefix, :prefix_ges_tokens] = 1.0
        mask_exp[has_prefix, :prefix_exp_tokens] = 1.0

        # Build causal prefix tensors padded to full latent length
        if z_ges_pref is not None:
            raw_pref_ges = torch.zeros_like(z_ges_0)
            raw_pref_ges[:, :prefix_ges_tokens] = z_ges_pref[:, :prefix_ges_tokens]
        else:
            raw_pref_ges = z_ges_0
        if z_exp_pref is not None:
            raw_pref_exp = torch.zeros_like(z_exp_0)
            raw_pref_exp[:, :prefix_exp_tokens] = z_exp_pref[:, :prefix_exp_tokens]
        else:
            raw_pref_exp = z_exp_0

        # Corrupted clean prefix condition (teaches robustness to self-generated history)
        if use_prefix_drift:
            pref_ges = self.corrupt_prefix(raw_pref_ges, mask_ges, drift_std=0.10, white_std=0.04)
            pref_exp = self.corrupt_prefix(raw_pref_exp, mask_exp, drift_std=0.08, white_std=0.03)
        else:
            pref_ges = torch.where(mask_ges > 0.5, raw_pref_ges, torch.zeros_like(raw_pref_ges))
            pref_exp = torch.where(mask_exp > 0.5, raw_pref_exp, torch.zeros_like(raw_pref_exp))

        # Anchor x0 on prefix region to corrupted prefix so training matches inference clamping
        x0_ges = torch.where(mask_ges > 0.5, pref_ges, z_ges_0)
        x0_exp = torch.where(mask_exp > 0.5, pref_exp, z_exp_0)

        # Audio augmentation & optional dropout for CFG compatibility
        mel_in, hub_in = self.apply_audio_specaug(mel, hubert, prob=audio_specaug_prob)
        if audio_drop_prob > 0:
            drop_aud = (torch.rand(B, device=device) < audio_drop_prob).view(B, 1, 1)
            mel_in = torch.where(drop_aud, torch.zeros_like(mel_in), mel_in)
            hub_in = torch.where(drop_aud, torch.zeros_like(hub_in), hub_in)

        # Linear FM interpolation: z_t = (1 - t) * z_0 + t * z_1
        z_ges_1 = torch.randn_like(x0_ges)
        z_exp_1 = torch.randn_like(x0_exp)
        z_ges_t = (1.0 - t_exp) * x0_ges + t_exp * z_ges_1
        z_exp_t = (1.0 - t_exp) * x0_exp + t_exp * z_exp_1

        raw_ges_out, raw_exp_out = model(
            z_ges_t, z_exp_t, t, mel_in, hub_in, speaker_id,
            prefix_ges=pref_ges, mask_ges=mask_ges,
            prefix_exp=pref_exp, mask_exp=mask_exp,
        )

        # Free-token weighting
        w_ges = (1.0 - mask_ges) + 0.05 * mask_ges
        w_exp = (1.0 - mask_exp) + 0.05 * mask_exp

        if self.pred_type == "x0":
            pred_ges_0, pred_exp_0 = raw_ges_out, raw_exp_out
            loss_ges_main = ((pred_ges_0 - z_ges_0).square() * w_ges).sum() / (w_ges.sum() * z_ges_0.shape[-1])
            loss_exp_main = ((pred_exp_0 - z_exp_0).square() * w_exp).sum() / (w_exp.sum() * z_exp_0.shape[-1])
        else:
            # v-prediction: target v = z_1 - x_0; recover x0_hat = z_t - t * v_pred
            target_vg = z_ges_1 - x0_ges
            target_ve = z_exp_1 - x0_exp
            loss_ges_main = ((raw_ges_out - target_vg).square() * w_ges).sum() / (w_ges.sum() * z_ges_0.shape[-1])
            loss_exp_main = ((raw_exp_out - target_ve).square() * w_exp).sum() / (w_exp.sum() * z_exp_0.shape[-1])
            pred_ges_0 = z_ges_t - t_exp * raw_ges_out
            pred_exp_0 = z_exp_t - t_exp * raw_exp_out

        # Low-t emphasized latent temporal difference loss
        g_anch = torch.where(mask_ges > 0.5, pref_ges, pred_ges_0)
        e_anch = torch.where(mask_exp > 0.5, pref_exp, pred_exp_0)
        low_t_w = (1.5 - t).view(B, 1, 1)

        gv_loss = ((g_anch[:, 1:] - g_anch[:, :-1] - (x0_ges[:, 1:] - x0_ges[:, :-1])).square() * low_t_w).mean()
        ga_loss = ((g_anch[:, 2:] - 2 * g_anch[:, 1:-1] + g_anch[:, :-2] - (x0_ges[:, 2:] - 2 * x0_ges[:, 1:-1] + x0_ges[:, :-2])).square() * low_t_w).mean()

        ev_loss = ((e_anch[:, 1:] - e_anch[:, :-1] - (x0_exp[:, 1:] - x0_exp[:, :-1])).square() * low_t_w).mean()
        ea_loss = ((e_anch[:, 2:] - 2 * e_anch[:, 1:-1] + e_anch[:, :-2] - (x0_exp[:, 2:] - 2 * x0_exp[:, 1:-1] + x0_exp[:, :-2])).square() * low_t_w).mean()

        total = (
            loss_ges_main + 0.5 * gv_loss + 0.25 * ga_loss
            + 1.2 * loss_exp_main + 0.5 * ev_loss + 0.25 * ea_loss
        )
        return {
            "loss": total,
            "ges_x0": loss_ges_main.detach(),
            "exp_x0": loss_exp_main.detach(),
            "ges_vel": gv_loss.detach(),
            "exp_vel": ev_loss.detach(),
            "pred_ges_0": pred_ges_0,
            "pred_exp_0": pred_exp_0,
            "flow_time": t.detach(),
            "mask_ges": mask_ges.detach(),
        }

    @torch.no_grad()
    def sample(
        self,
        model: DirectedLatentFlowModel,
        ges_shape: Tuple[int, int, int],
        exp_shape: Tuple[int, int, int],
        mel: torch.Tensor,
        hubert: torch.Tensor,
        speaker_id: torch.Tensor,
        prefix_ges: Optional[torch.Tensor] = None,
        mask_ges: Optional[torch.Tensor] = None,
        prefix_exp: Optional[torch.Tensor] = None,
        mask_exp: Optional[torch.Tensor] = None,
        steps: int = 25,
        cfg_scale: float = 1.0,
        noise_temp: float = 1.0,
        solver: str = "heun",
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Heun (RK2) or Euler ODE integration from t=1 -> 0 using x0-prediction velocity."""
        device = mel.device
        B = ges_shape[0]
        zg = torch.randn(ges_shape, generator=generator, device=device, dtype=mel.dtype) * float(noise_temp)
        ze = torch.randn(exp_shape, generator=generator, device=device, dtype=mel.dtype) * float(noise_temp)

        ng_pref = (
            torch.randn(ges_shape, generator=generator, device=device, dtype=mel.dtype) * float(noise_temp)
            if prefix_ges is not None
            else None
        )
        ne_pref = (
            torch.randn(exp_shape, generator=generator, device=device, dtype=mel.dtype) * float(noise_temp)
            if prefix_exp is not None
            else None
        )

        def _clamp(g, e, t_val: float):
            if prefix_ges is not None and mask_ges is not None:
                g = torch.where(mask_ges > 0.5, (1.0 - t_val) * prefix_ges + t_val * ng_pref, g)
            if prefix_exp is not None and mask_exp is not None:
                e = torch.where(mask_exp > 0.5, (1.0 - t_val) * prefix_exp + t_val * ne_pref, e)
            return g, e

        def _predict_x0(g, e, t_val: float):
            tb = torch.full((B,), t_val, device=device, dtype=mel.dtype)
            if cfg_scale == 1.0:
                return model(
                    g, e, tb, mel, hubert, speaker_id,
                    prefix_ges=prefix_ges, mask_ges=mask_ges,
                    prefix_exp=prefix_exp, mask_exp=mask_exp,
                )
            g2 = torch.cat([g, g], dim=0)
            e2 = torch.cat([e, e], dim=0)
            t2 = torch.cat([tb, tb], dim=0)
            mel2 = torch.cat([mel, torch.zeros_like(mel)], dim=0)
            hub2 = torch.cat([hubert, torch.zeros_like(hubert)], dim=0)
            spk2 = torch.cat([speaker_id, speaker_id], dim=0)
            pg2 = torch.cat([prefix_ges, prefix_ges], dim=0) if prefix_ges is not None else None
            mg2 = torch.cat([mask_ges, mask_ges], dim=0) if mask_ges is not None else None
            pe2 = torch.cat([prefix_exp, prefix_exp], dim=0) if prefix_exp is not None else None
            me2 = torch.cat([mask_exp, mask_exp], dim=0) if mask_exp is not None else None
            g0_all, e0_all = model(
                g2, e2, t2, mel2, hub2, spk2,
                prefix_ges=pg2, mask_ges=mg2, prefix_exp=pe2, mask_exp=me2,
            )
            g0_c, g0_u = g0_all.chunk(2, dim=0)
            e0_c, e0_u = e0_all.chunk(2, dim=0)
            return g0_u + cfg_scale * (g0_c - g0_u), e0_u + cfg_scale * (e0_c - e0_u)

        # Slightly denser steps near t -> 0 (quadratic-linear hybrid schedule)
        u = torch.linspace(1.0, 0.0, steps + 1, device=device)
        times = 0.5 * u + 0.5 * (u ** 1.5)

        for i in range(steps):
            t_cur = float(times[i].item())
            t_nxt = float(times[i + 1].item())
            dt = t_nxt - t_cur  # negative

            zg, ze = _clamp(zg, ze, t_cur)
            out_g1, out_e1 = _predict_x0(zg, ze, t_cur)

            if self.pred_type == "x0":
                if i == steps - 1 or t_nxt <= self.eps_t:
                    zg, ze = out_g1, out_e1
                    break
                vg_1 = (zg - out_g1) / max(t_cur, self.eps_t)
                ve_1 = (ze - out_e1) / max(t_cur, self.eps_t)
            else:
                vg_1, ve_1 = out_g1, out_e1
                if i == steps - 1 or t_nxt <= self.eps_t:
                    zg = zg + dt * vg_1
                    ze = ze + dt * ve_1
                    break

            # Euler predictor step
            zg_eul = zg + dt * vg_1
            ze_eul = ze + dt * ve_1
            if solver == "euler":
                zg, ze = zg_eul, ze_eul
                continue

            zg_eul, ze_eul = _clamp(zg_eul, ze_eul, t_nxt)

            out_g2, out_e2 = _predict_x0(zg_eul, ze_eul, t_nxt)
            if self.pred_type == "x0":
                vg_2 = (zg_eul - out_g2) / max(t_nxt, self.eps_t)
                ve_2 = (ze_eul - out_e2) / max(t_nxt, self.eps_t)
            else:
                vg_2, ve_2 = out_g2, out_e2

            zg = zg + 0.5 * dt * (vg_1 + vg_2)
            ze = ze + 0.5 * dt * (ve_1 + ve_2)

        # Exact prefix clamp on final output
        if prefix_ges is not None and mask_ges is not None:
            zg = torch.where(mask_ges > 0.5, prefix_ges, zg)
        if prefix_exp is not None and mask_exp is not None:
            ze = torch.where(mask_exp > 0.5, prefix_exp, ze)
        return zg, ze
