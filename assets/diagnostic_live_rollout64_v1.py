"""Real production four-window entry points with diagnostic-only precision.

No new velocity formula, shortened objective, or production default change.
Full-chain GPU integration still needs its own owned execution and receipts.
"""
import torch
from models.flow_matching import FlowMatching
from utils.rollout_objectives import compute_rollout_objectives
from assets.diagnostic_original_noise64_v1 import OriginalNoise64Boundary


class OriginalNoise64Flow(FlowMatching):
    def _precision_sample(self, model, shape, model_kwargs, inpaint_dict,
                          progress=True, device=None):
        # The original run_stage0_rollout calls this __wrapped__ entry directly
        # for its grad/checkpoint path; both paths receive the same boundary.
        with OriginalNoise64Boundary(inpaint_dict['gt'], shape):
            return FlowMatching.sample_with_inpaint.__wrapped__(
                self, model, shape, model_kwargs, inpaint_dict,
                progress=progress, device=device)

    @torch.no_grad()
    def sample_with_inpaint(self, model, shape, model_kwargs, inpaint_dict,
                            progress=True, device=None):
        return self._precision_sample(model, shape, model_kwargs, inpaint_dict,
                                      progress=progress, device=device)


# Keep the public stage-0 normal/grad entry contract, without monkeypatching
# the original class or any production module.
OriginalNoise64Flow.sample_with_inpaint.__wrapped__ = OriginalNoise64Flow._precision_sample


def cast_float64(value):
    if isinstance(value, torch.Tensor):
        return value.double() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {k: cast_float64(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(cast_float64(v) for v in value)
    return value


class ActualFloat64Field(torch.nn.Module):
    def __init__(self, real_model):
        super().__init__()
        if any(v.dtype != torch.float64 for v in real_model.parameters()):
            raise ValueError('Actual double E9 model required')
        self.real = real_model
        self.opt = real_model.opt

    def forward(self, state, **conditions):
        return self.real(cast_float64(state), **cast_float64(conditions))


def install_time_linear_bridges(real_model, observe=None):
    modules = {n: m for n, m in real_model.named_modules()
               if n == 'time_embed' or n.endswith('.time_embed')}
    if set(modules) != {'time_embed', 'encoder_exp.time_embed', 'encoder_ges.time_embed'}:
        raise ValueError('Only original three time-feature Linear entries')
    handles = []
    def bridge(name):
        def hook(module, args):
            if len(args) != 1 or args[0].dtype != torch.float32 or args[0].requires_grad:
                raise ValueError('Original constant float32 time features required')
            value = args[0].double()
            if not torch.equal(value.float(), args[0]):
                raise ValueError('Lossless original feature cast required')
            if observe is not None:
                observe(name, args[0])
            return (value,)
        return hook
    for n, m in modules.items():
        handles.append(m.register_forward_pre_hook(bridge(n)))
    return handles


def actual_full_unit_objectives(result, bank, case):
    prediction = result['committed']
    if prediction.dtype != torch.float64:
        raise ValueError('Full actual diagnostic trajectory must be double')
    source = case['source_index']
    start, stop = case['score_relative_frames']
    target = torch.as_tensor(bank['gt_normalized'][source, start:stop],
                             device=prediction.device, dtype=prediction.dtype).unsqueeze(0)
    extras = {}
    if case['mode'] == 'self_history':
        history_start, history_stop = case['entry_history_relative_frames']
        entry = result['prefix_history'][0]['gt'][:, :20]
        if entry.requires_grad:
            raise ValueError('Original entry warmup must be outside graph; internal histories remain live')
        extras = dict(prediction_history=entry,
                      target_history=torch.as_tensor(
                          bank['gt_normalized'][source, history_start:history_stop],
                          device=prediction.device, dtype=prediction.dtype).unsqueeze(0))
    return compute_rollout_objectives(
        prediction, target, unit_kind=case['mode'], dt=1/15,
        mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'],
        face_mean=bank['face_mean'], face_std=bank['face_std'],
        amplitude_block_frames=10, **extras)
