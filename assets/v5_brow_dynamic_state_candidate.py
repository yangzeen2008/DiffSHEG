"""E127 fixed nonlinear, inference-visible brow-history input candidate.

This module defines only the candidate and its fit loss. It never reads data,
loads the main FM, or changes a checkpoint. The later runner must bind this
source hash before accessing any selected clip labels or generated outputs.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class BrowDynamicState(nn.Module):
    """Correct an already generated 20-frame history in physical brow units."""

    def __init__(self, face_mean: torch.Tensor, face_std: torch.Tensor) -> None:
        super().__init__()
        assert face_mean.shape == face_std.shape == (5,)
        assert torch.all(face_std > 0)
        self.register_buffer("face_mean", face_mean.float().clone())
        self.register_buffer("face_std", face_std.float().clone())
        self.input = nn.Linear(192 + 128 + 1024 + 4, 64)
        self.convs = nn.ModuleList(
            nn.Conv1d(64, 64, kernel_size=5, padding=2 * dilation, dilation=dilation)
            for dilation in (1, 2, 4)
        )
        self.norms = nn.ModuleList(nn.GroupNorm(8, 64) for _ in range(3))
        self.mean_head = nn.Linear(64, 5)
        self.shape_head = nn.Conv1d(64, 5, kernel_size=1)

    def forward(
        self,
        generated: torch.Tensor,
        mel: torch.Tensor,
        hubert: torch.Tensor,
        speaker: torch.Tensor,
    ) -> torch.Tensor:
        assert generated.ndim == 3 and generated.shape[1:] == (20, 192)
        n = generated.shape[0]
        assert mel.shape == (n, 20, 128) and hubert.shape == (n, 20, 1024)
        assert speaker.shape == (n,) and speaker.dtype == torch.long
        raw = generated[:, :, 141:146] * self.face_std + self.face_mean
        speaker_frame = F.one_hot(speaker, num_classes=4).to(generated.dtype)
        speaker_frame = speaker_frame[:, None].expand(-1, 20, -1)
        x = torch.cat((generated.clamp(-5, 5), mel, hubert, speaker_frame), dim=-1)
        h = F.silu(self.input(x)).transpose(1, 2)
        for conv, norm in zip(self.convs, self.norms):
            h = h + F.silu(norm(conv(h)))
        mean_delta = 0.5 * torch.tanh(self.mean_head(h.mean(dim=-1)))[:, None]
        shape_delta = 0.25 * torch.tanh(self.shape_head(h).transpose(1, 2))
        shape_delta = shape_delta - shape_delta.mean(dim=1, keepdim=True)
        return raw + mean_delta + shape_delta


def fit_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Preserve temporal shape and amplitude alongside coefficient fidelity."""
    assert predicted.shape == target.shape and predicted.shape[-2:] == (20, 5)
    pm = predicted.mean(dim=1, keepdim=True)
    tm = target.mean(dim=1, keepdim=True)
    pc, tc = predicted - pm, target - tm
    p3, t3 = torch.diff(predicted, n=3, dim=1), torch.diff(target, n=3, dim=1)
    pa = torch.sqrt(pc.square().mean(dim=1) + 1e-8)
    ta = torch.sqrt(tc.square().mean(dim=1) + 1e-8)
    return (F.mse_loss(predicted, target)
            + 0.5 * F.mse_loss(pm, tm)
            + F.mse_loss(pc, tc)
            + 0.25 * F.mse_loss(p3, t3)
            + 0.5 * F.mse_loss(pa, ta))


def synthetic_smoke() -> None:
    """Check shapes, finite gradients and mean/shape decomposition only."""
    torch.manual_seed(127)
    model = BrowDynamicState(torch.full((5,), 0.4), torch.full((5,), 0.2))
    generated = torch.randn(3, 20, 192)
    mel = torch.randn(3, 20, 128)
    hubert = torch.randn(3, 20, 1024)
    speaker = torch.tensor([0, 2, 3], dtype=torch.long)
    target = generated[:, :, 141:146] * 0.2 + 0.4
    output = model(generated, mel, hubert, speaker)
    assert output.shape == target.shape and torch.isfinite(output).all()
    loss = fit_loss(output, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) < 200_000
    print({"status": "SYNTHETIC_SMOKE_PASS", "parameters": sum(p.numel() for p in model.parameters()),
           "loss": float(loss.detach())})


if __name__ == "__main__":
    synthetic_smoke()
