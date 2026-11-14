"""Experiment-only bounded time weighting for gesture derivative losses.

Only gesture velocity, acceleration and jerk are affected. The top-k tail,
expression, x0 and main prediction losses retain their original definitions.
No production trainer or checkpoint configuration is changed.
"""
from contextlib import contextmanager
import torch


def time_balance_factors(times: torch.Tensor) -> torch.Tensor:
    """Weight low FM times with a 25x cap: (0.5 / max(t, 0.1))²."""
    if times.ndim != 1 or not torch.isfinite(times).all() or (times < 0).any() or (times > 1).any():
        raise ValueError('Expected finite FM times in [0, 1]')
    return (0.5 / times.detach().clamp_min(0.1)).square()


@contextmanager
def balanced_gesture_derivatives(trainer):
    """Temporarily reweight per-sample gesture derivative errors only."""
    original = trainer._weighted_gesture_temporal_loss

    def weighted(prediction, target):
        values = original(prediction, target)
        times = trainer.fm_training_times
        if values.ndim != 2 or values.shape[0] != times.numel():
            raise ValueError('Gesture loss must have [batch,derivative-frame] shape')
        factors = time_balance_factors(times).to(device=values.device, dtype=values.dtype)
        return values * factors[:, None]

    trainer._weighted_gesture_temporal_loss = weighted
    try:
        yield
    finally:
        trainer._weighted_gesture_temporal_loss = original
