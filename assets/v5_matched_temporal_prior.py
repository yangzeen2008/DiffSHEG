"""Opt-in, bounded E-038 AR(1) source-prior experiment.

This deliberately does not modify production FlowMatching or its historical
code fingerprint.  The temporary random-call interception is valid only for
the current single-process sampler contract and fails if its draw count drifts.
Never load these weights with an ordinary white-prior production sampler.
"""
from contextlib import contextmanager
import math

import torch

from models.flow_matching import FlowMatching


PRIOR_ID = 'experimental_gesture_ar1_rho0p5_v1'
RHO = 0.5  # one pre-registered mechanism, not fit to the checked validation cases
GESTURE_DIM = 141


def correlate_gesture(white):
    if white.ndim != 3 or white.shape[1] != 34 or white.shape[2] != 192:
        raise ValueError('E-038 prior is bound to the v5 [B,34,192] contract')
    result = white.clone()
    scale = math.sqrt(1.0 - RHO * RHO)
    # Stationary, full-rank AR(1): each frame/channel remains marginal N(0,1).
    for frame in range(1, white.shape[1]):
        result[:, frame, :GESTURE_DIM] = (
            RHO * result[:, frame - 1, :GESTURE_DIM]
            + scale * white[:, frame, :GESTURE_DIM]
        )
    return result


@contextmanager
def training_source_scope():
    original = torch.randn_like
    calls = 0

    def matched_randn_like(value, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls != 1:
            raise RuntimeError('Unexpected additional randn_like in E-038 FM training')
        white = original(value, *args, **kwargs)
        return correlate_gesture(white)

    torch.randn_like = matched_randn_like
    try:
        yield
    finally:
        torch.randn_like = original
    if calls != 1:
        raise RuntimeError(f'Expected one training source draw, saw {calls}')


@contextmanager
def sampling_source_scope(*, inpaint):
    original_randn = torch.randn
    original_like = torch.randn_like
    counts = {'initial': 0, 'known': 0}
    source = []

    def matched_randn(*args, **kwargs):
        counts['initial'] += 1
        if counts['initial'] != 1:
            raise RuntimeError('Unexpected additional randn in E-038 FM sampling')
        white = original_randn(*args, **kwargs)
        colored = correlate_gesture(white)
        source.append(colored)
        return colored

    def matched_randn_like(value, *args, **kwargs):
        counts['known'] += 1
        if counts['known'] != 1 or not source:
            raise RuntimeError('Unexpected known-region noise draw in E-038 FM sampling')
        white = original_like(value, *args, **kwargs)
        if white.shape != source[0].shape:
            raise ValueError('Known-region shape must match the shared initial source field')
        white[:, :, :GESTURE_DIM] = source[0][:, :, :GESTURE_DIM]
        return white

    torch.randn = matched_randn
    torch.randn_like = matched_randn_like
    try:
        yield
    finally:
        torch.randn = original_randn
        torch.randn_like = original_like
    expected = {'initial': 1, 'known': 1 if inpaint else 0}
    if counts != expected:
        raise RuntimeError(f'E-038 sampler random-call drift: {counts} != {expected}')


class MatchedTemporalPriorFlowMatching(FlowMatching):
    """Same FM objective/ODE, with a shared gesture AR(1) source distribution."""

    def __init__(self, opt):
        super().__init__(opt)
        if (self.gesture_dim != GESTURE_DIM or not self.prefix_condition
                or bool(getattr(opt, 'rot_6d', False))
                or not bool(getattr(opt, 'axis_angle', False))):
            raise ValueError('E-038 prior requires v5 axis-angle joint FM with prefix condition')

    def training_losses(self, model, x_start, t, model_kwargs):
        with training_source_scope():
            return super().training_losses(model, x_start, t, model_kwargs)

    def sample(self, model, shape, model_kwargs, progress=True, device=None):
        with sampling_source_scope(inpaint=False):
            return super().sample(model, shape, model_kwargs, progress=progress, device=device)

    def sample_with_inpaint(self, model, shape, model_kwargs, inpaint_dict,
                            progress=True, device=None):
        with sampling_source_scope(inpaint=True):
            return super().sample_with_inpaint(
                model, shape, model_kwargs, inpaint_dict, progress=progress, device=device)
