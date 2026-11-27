"""Two-stream Temporal 1D-Conv ResNet VAE for holistic 3D gesture & expression.

Design rationale:
- Gesture (47 joints in continuous 6D rotation representation -> 282 dims) uses
  4x temporal downsampling (T=34 padded to 36 -> 9 latent tokens, z_dim=64).
  The frozen 1D-Conv ResNet decoder enforces natural motion-manifold smoothness
  while preserving sharp fast-stroke peak velocities, structurally eliminating
  frame-to-frame high-frequency jitter even under latent sampling noise.
- Expression (51 facial blendshapes) uses 2x temporal downsampling (T=34 padded
  to 36 -> 18 latent tokens, z_dim=32) to retain tight phoneme-level lip sync
  while removing high-frequency upper-face/eyelid flicker.
- Uses GroupNorm + SiLU everywhere (zero BatchNorm running-stat drift).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import datasets.rotation_converter as rot_cvt


class ResConvBlock1D(nn.Module):
    """Residual 1D convolution block with GroupNorm and SiLU."""

    def __init__(self, channels: int, dilation: int = 1, groups: int = 8, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation, padding_mode="replicate"
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=1, padding_mode="replicate"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return x + h


class TemporalConvVAE1D(nn.Module):
    """Generic 1D-Conv ResNet VAE supporting 2x or 4x temporal downsampling."""

    def __init__(
        self,
        in_dim: int,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        downsample_factor: int = 4,
        num_res_blocks: int = 2,
    ):
        super().__init__()
        if downsample_factor not in (2, 4):
            raise ValueError(f"Unsupported downsample_factor: {downsample_factor}")
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.downsample_factor = downsample_factor
        n_stages = 1 if downsample_factor == 2 else 2

        # Encoder
        self.in_proj = nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate")
        enc_layers = []
        for s in range(n_stages):
            for r in range(num_res_blocks):
                enc_layers.append(ResConvBlock1D(hidden_dim, dilation=1 if r == 0 else 2))
            enc_layers.append(nn.GroupNorm(8, hidden_dim))
            enc_layers.append(nn.SiLU())
            enc_layers.append(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1))
        for r in range(num_res_blocks):
            enc_layers.append(ResConvBlock1D(hidden_dim, dilation=1))
        self.encoder = nn.Sequential(*enc_layers)
        self.to_moments = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, latent_dim * 2, kernel_size=1),
        )

        # Decoder
        self.from_latent = nn.Conv1d(latent_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate")
        dec_layers = []
        for r in range(num_res_blocks):
            dec_layers.append(ResConvBlock1D(hidden_dim, dilation=1))
        for s in range(n_stages):
            # Nearest/linear upsample + Conv1d avoids transposed-conv checkerboard artifacts!
            dec_layers.append(nn.Upsample(scale_factor=2, mode="linear", align_corners=False))
            dec_layers.append(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"))
            for r in range(num_res_blocks):
                dec_layers.append(ResConvBlock1D(hidden_dim, dilation=1 if r == 0 else 2))
        self.decoder = nn.Sequential(*dec_layers)
        self.out_proj = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, in_dim, kernel_size=3, padding=1, padding_mode="replicate"),
        )

    def _pad_to_multiple(self, x_bct: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """Symmetrically replicate-pad time dimension to multiple of downsample_factor."""
        T = x_bct.shape[-1]
        rem = T % self.downsample_factor
        if rem == 0:
            return x_bct, 0, 0
        need = self.downsample_factor - rem
        pad_left = need // 2
        pad_right = need - pad_left
        return F.pad(x_bct, (pad_left, pad_right), mode="replicate"), pad_left, pad_right

    def encode(self, x_btc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        """Encode [B, T, C] -> (mu [B, T_lat, Z], logvar [B, T_lat, Z], (pad_left, pad_right))."""
        x_bct = x_btc.transpose(1, 2)
        x_pad, pad_l, pad_r = self._pad_to_multiple(x_bct)
        h = self.encoder(self.in_proj(x_pad))
        moments = self.to_moments(h)
        mu, logvar = moments.chunk(2, dim=1)
        logvar = logvar.clamp(-10.0, 4.0)
        return mu.transpose(1, 2), logvar.transpose(1, 2), (pad_l, pad_r)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z_btz: torch.Tensor, target_len: int | None = None, pad: Tuple[int, int] = (0, 0)) -> torch.Tensor:
        """Decode [B, T_lat, Z] -> [B, T, C]."""
        h = self.from_latent(z_btz.transpose(1, 2))
        out = self.out_proj(self.decoder(h)).transpose(1, 2)
        pad_l, pad_r = pad
        if pad_l > 0 or pad_r > 0:
            end = out.shape[1] - pad_r if pad_r > 0 else out.shape[1]
            out = out[:, pad_l:end, :]
        elif target_len is not None and out.shape[1] != target_len:
            diff = out.shape[1] - target_len
            if diff > 0:
                left = diff // 2
                out = out[:, left : left + target_len, :]
        return out

    def forward(
        self, x_btc: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar, pad = self.encode(x_btc)
        z = self.reparameterize(mu, logvar, deterministic=deterministic)
        recon = self.decode(z, target_len=x_btc.shape[1], pad=pad)
        return recon, z, mu, logvar


class HolisticTemporalVAE(nn.Module):
    """Factorized two-stream VAE: Gesture (6D, 4x down) + Expression (51D, 2x down)."""

    def __init__(
        self,
        num_joints: int = 47,
        expression_dim: int = 51,
        ges_latent_dim: int = 64,
        exp_latent_dim: int = 32,
        ges_hidden_dim: int = 256,
        exp_hidden_dim: int = 160,
        ges_downsample: int = 4,
        exp_downsample: int = 2,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.gesture_6d_dim = num_joints * 6
        self.expression_dim = expression_dim
        self.ges_latent_dim = ges_latent_dim
        self.exp_latent_dim = exp_latent_dim
        self.ges_downsample = ges_downsample
        self.exp_downsample = exp_downsample

        self.gesture_vae = TemporalConvVAE1D(
            in_dim=self.gesture_6d_dim,
            latent_dim=ges_latent_dim,
            hidden_dim=ges_hidden_dim,
            downsample_factor=ges_downsample,
            num_res_blocks=2,
        )
        self.expression_vae = TemporalConvVAE1D(
            in_dim=expression_dim,
            latent_dim=exp_latent_dim,
            hidden_dim=exp_hidden_dim,
            downsample_factor=exp_downsample,
            num_res_blocks=2,
        )

    @staticmethod
    def axis_angle_to_6d_flat(aa_raw: torch.Tensor) -> torch.Tensor:
        """Convert raw axis-angle [B, T, J*3] -> flat 6D [B, T, J*6]."""
        B, T, D = aa_raw.shape
        J = D // 3
        rot6d = rot_cvt.axis_angle_to_rotation_6d(aa_raw.reshape(B, T, J, 3))
        return rot6d.reshape(B, T, J * 6)

    @staticmethod
    def flat_6d_to_matrix(rot6d_flat: torch.Tensor) -> torch.Tensor:
        """Convert flat 6D [B, T, J*6] -> rotation matrices [B, T, J, 3, 3]."""
        B, T, D = rot6d_flat.shape
        J = D // 6
        return rot_cvt.rotation_6d_to_matrix(rot6d_flat.reshape(B, T, J, 6))

    @staticmethod
    def flat_6d_to_axis_angle(rot6d_flat: torch.Tensor) -> torch.Tensor:
        """Convert flat 6D [B, T, J*6] -> raw axis-angle [B, T, J*3]."""
        mats = HolisticTemporalVAE.flat_6d_to_matrix(rot6d_flat)
        aa = rot_cvt.matrix_to_axis_angle(mats)
        return aa.reshape(rot6d_flat.shape[0], rot6d_flat.shape[1], -1)

    def encode_gesture(self, rot6d_flat: torch.Tensor):
        return self.gesture_vae.encode(rot6d_flat)

    def decode_gesture(self, z_ges: torch.Tensor, target_len: int | None = None, pad: Tuple[int, int] = (0, 0)):
        return self.gesture_vae.decode(z_ges, target_len=target_len, pad=pad)

    def encode_expression(self, exp_norm: torch.Tensor):
        return self.expression_vae.encode(exp_norm)

    def decode_expression(self, z_exp: torch.Tensor, target_len: int | None = None, pad: Tuple[int, int] = (0, 0)):
        return self.expression_vae.decode(z_exp, target_len=target_len, pad=pad)

    def forward(
        self, rot6d_flat: torch.Tensor, exp_norm: torch.Tensor, deterministic: bool = False
    ) -> Dict[str, torch.Tensor]:
        g_rec, g_z, g_mu, g_logvar = self.gesture_vae(rot6d_flat, deterministic=deterministic)
        e_rec, e_z, e_mu, e_logvar = self.expression_vae(exp_norm, deterministic=deterministic)
        return {
            "ges_recon_6d": g_rec,
            "ges_z": g_z,
            "ges_mu": g_mu,
            "ges_logvar": g_logvar,
            "exp_recon_norm": e_rec,
            "exp_z": e_z,
            "exp_mu": e_mu,
            "exp_logvar": e_logvar,
        }


def compute_so3_kinematics(rot_mats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-frame angular velocity, acceleration, jerk on SO(3).

    Args:
        rot_mats: [B, T, J, 3, 3]
    Returns:
        vel [B, T-1, J, 3], acc [B, T-2, J, 3], jerk [B, T-3, J, 3] in radians/frame^k
    """
    rel = rot_mats[:, :-1].transpose(-1, -2) @ rot_mats[:, 1:]
    vel = rot_cvt.matrix_to_axis_angle(rel)
    acc = vel[:, 1:] - vel[:, :-1]
    jerk = acc[:, 1:] - acc[:, :-1]
    return vel, acc, jerk


def kl_divergence_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
