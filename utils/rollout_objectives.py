"""R007 stage-0 endpoint components; no weights, update, or quality promotion.

Inputs are unique committed frames, not overlapping sampler windows. Rotation
units follow the existing 141-AA statistics floor (0.01); face uses its exact
51 raw-coefficient standard deviations. Each component is returned separately.

Angular velocity is Log(R[t-1]^T R[t])/dt in the preceding joint-local/body
coordinate convention. Acceleration and jerk difference those vector components
without parallel transport. They are local-coordinate diagnostics/objectives,
not world-space angular acceleration or a coordinate-invariant covariant
derivative. The principal log is finite near pi but has an unavoidable branch
cut at pi; finite gradients there do not establish physical smoothness.
"""
from __future__ import annotations

import math

import torch

from datasets import rotation_converter as rotations
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
from utils.deployment_contract import FACIAL_CHANNELS


COMPONENTS = (
    'gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk',
    'face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk',
)


def _motion(value, label, *, length=None, reference=None):
    if (not isinstance(value, torch.Tensor) or value.ndim != 3
            or value.shape[0] != 1 or value.shape[-1] != 192
            or (length is not None and value.shape[1] != length)
            or value.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(value).all()):
        raise ValueError(f'{label} must be finite float32/float64 [1,{length or "T"},192]')
    if reference is not None and (value.shape != reference.shape
            or value.dtype != reference.dtype or value.device != reference.device):
        raise ValueError(f'{label} shape/dtype/device must match prediction')


def _stat(value, count, reference, label, *, positive=False, nonnegative=False):
    result = torch.as_tensor(value, dtype=reference.dtype, device=reference.device).detach()
    if result.shape != (count,) or not torch.isfinite(result).all():
        raise ValueError(f'{label} must contain {count} finite values')
    if positive and (result <= 0).any() or nonnegative and (result < 0).any():
        raise ValueError(f'{label} has an invalid standard deviation')
    return result


def _physical(motion, *, mean_axis_angle, std_axis_angle, face_mean, face_std):
    mean = _stat(mean_axis_angle, 141, motion, 'mean_axis_angle')
    std = _stat(std_axis_angle, 141, motion, 'std_axis_angle', nonnegative=True).clamp_min(.01)
    fmean = _stat(face_mean, 51, motion, 'face_mean')
    fstd = _stat(face_std, 51, motion, 'face_std', positive=True)
    aa = (motion[..., :141] * std + mean).reshape(1, motion.shape[1], 47, 3)
    return rotations.axis_angle_to_matrix(aa), motion[..., 141:] * fstd + fmean


def _groups(joint_names):
    names = tuple(joint_names)
    if len(names) != 47 or len(set(names)) != 47:
        raise ValueError('joint_names must identify all 47 distinct joints in representation order')
    groups = {'all': tuple(range(47))}
    for side, prefix in (('left', 'L'), ('right', 'R')):
        arm = (prefix+'Shoulder', prefix+'Arm', prefix+'Arm1', prefix+'Hand')
        if any(name not in names for name in arm):
            raise ValueError('Joint layout is missing the required arm chain')
        groups[side+'_arm'] = tuple(names.index(name) for name in arm)
        fingers = tuple(i for i, name in enumerate(names) if name.startswith(prefix+'Hand') and name != prefix+'Hand')
        if not fingers:
            raise ValueError('Joint layout is missing finger joints')
        groups[side+'_fingers'] = fingers
    mouth = tuple(i for i, name in enumerate(FACIAL_CHANNELS) if name.startswith(('mouth', 'jaw')))
    faces = {'face': tuple(range(51)), 'mouth_jaw': mouth,
             'other_face': tuple(i for i in range(51) if i not in mouth)}
    return groups, faces


def rollout_support(unit_kind, derivative_order):
    """Return absolute stencil endpoints plus new-commit coordinates, on CPU.

    Seam means a stencil crosses a true commit boundary. For order zero, which
    has no crossing stencil, it means the first newly committed boundary frame.
    Full = disjoint seam union interior. Continuation includes its entry seam;
    derivative endpoints in the separate 20-frame history are never supervised.
    """
    if type(derivative_order) is not int or not 0 <= derivative_order <= 3:
        raise ValueError('derivative_order must be 0..3')
    if unit_kind == 'cold_start':
        history, committed, seams = 0, 60, (30, 40, 50)
    elif unit_kind == 'self_history':
        history, committed, seams = 20, 40, (20, 30, 40, 50)
    else:
        raise ValueError('unit_kind must be cold_start or self_history')
    endpoints = torch.arange(derivative_order, history + committed)
    full = endpoints >= history
    seam = torch.zeros_like(full)
    for boundary in seams:
        seam |= ((endpoints == boundary) if derivative_order == 0 else
                 ((endpoints-derivative_order < boundary) & (endpoints >= boundary)))
    seam &= full
    return {'endpoints': endpoints, 'masks': {'full': full, 'seam': seam, 'interior': full & ~seam},
            'history_frames': history, 'committed_frames': committed,
            'seams_in_committed': [s-history for s in seams]}


def _rotation_log(matrix):
    # Existing best-conditioned quaternion conversion + atan2 principal log;
    # no acos(clamped trace), which has singular backward at exact identity.
    return rotations.matrix_to_axis_angle(matrix)


def _temporal(rotation, face, dt):
    angular = _rotation_log(rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]) / dt
    angular_terms, face_terms = [angular], [face]
    for _ in range(2):
        angular_terms.append(torch.diff(angular_terms[-1], dim=1) / dt)
    for _ in range(3):
        face_terms.append(torch.diff(face_terms[-1], dim=1) / dt)
    return angular_terms, face_terms


def _summarize(error, support, groups):
    results = {}
    for region, cpu_mask in support['masks'].items():
        mask = cpu_mask.to(error.device)
        results[region] = {name: (error[:, mask][:, :, indices].mean() if mask.any() else None)
                           for name, indices in groups.items()}
    return results


def _scalars(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        result = float(value.detach().cpu())
        if not math.isfinite(result):
            raise ValueError('Non-finite rollout objective; do not interpret this as missing support')
        return result
    return {key: _scalars(item) for key, item in value.items()}


def _finite_metrics(value):
    """Missing support may be None; a numerical failure must remain a failure."""
    if isinstance(value, dict):
        for item in value.values():
            _finite_metrics(item)
    elif isinstance(value, list):
        for item in value:
            _finite_metrics(item)
    elif isinstance(value, (float, int)) and not math.isfinite(value):
        raise ValueError('Non-finite rollout diagnostic')
    return value


@torch.no_grad()
def _amplitude(rotation, face, groups, face_groups, block_frames, dt):
    blocks = []
    for start in range(0, face.shape[1], block_frames):
        stop = min(start+block_frames, face.shape[1])
        r, f = rotation[:, start:stop], face[:, start:stop]
        # All ordered pairs (including zero self-distances), no AA wrap artifact.
        pairs = _rotation_log(r[:, :, None].transpose(-1, -2) @ r[:, None, :]).square().sum(-1)
        g = {name: float(pairs[..., ids].mean().sqrt().cpu()) for name, ids in groups.items()}
        v = (f-f.mean(dim=1, keepdim=True)).square()
        fg = {name: float(v[..., ids].mean().sqrt().cpu()) for name, ids in face_groups.items()}
        blocks.append({'start': start, 'stop': stop, 'sample_span_seconds': (stop-start-1)*dt,
                       'gesture_pairwise_rms_radians': g, 'face_temporal_std_coefficients': fg})
    return blocks


def compute_rollout_objectives(prediction, target, *, unit_kind, dt,
                               mean_axis_angle, std_axis_angle, face_mean, face_std,
                               amplitude_block_frames, prediction_history=None,
                               target_history=None, joint_names=CANONICAL_SPINE_NECK_141_JOINTS):
    """Return eight unweighted losses, region/group tensors, and scalar diagnostics.

    cold_start: [1,60,192], no histories; self_history: [1,40,192] and two
    separate [1,20,192] histories. Target and target_history are detached labels.
    Prediction history is not detached here: the rollout executor owns whether
    the warmup is outside the graph. No history endpoint receives a direct loss.
    Gesture components use mean squared vector norm (pose: radians squared);
    face components use coefficient-wise MSE. No cross-component sum is formed.
    """
    if not isinstance(dt, (int, float)) or isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be a finite positive physical sample interval in seconds')
    if type(amplitude_block_frames) is not int or amplitude_block_frames < 2:
        raise ValueError('amplitude_block_frames must be explicitly fixed and at least 2')
    base_support = rollout_support(unit_kind, 0)
    count, history = base_support['committed_frames'], base_support['history_frames']
    _motion(prediction, 'prediction', length=count)
    _motion(target, 'target', reference=prediction)
    if history:
        _motion(prediction_history, 'prediction_history', length=20)
        _motion(target_history, 'target_history', reference=prediction_history)
        if prediction_history.dtype != prediction.dtype or prediction_history.device != prediction.device:
            raise ValueError('history dtype/device must match committed frames')
        pred = torch.cat((prediction_history, prediction), dim=1)
        truth = torch.cat((target_history.detach(), target.detach()), dim=1)
    else:
        if prediction_history is not None or target_history is not None:
            raise ValueError('cold_start has no entry history')
        pred, truth = prediction, target.detach()
    stats = dict(mean_axis_angle=mean_axis_angle, std_axis_angle=std_axis_angle,
                 face_mean=face_mean, face_std=face_std)
    rp, fp = _physical(pred, **stats)
    rt, ft = _physical(truth, **stats)
    ag, af = _temporal(rp, fp, dt)
    tg, tf = _temporal(rt, ft, dt)
    errors = [_rotation_log(rp.transpose(-1, -2) @ rt).square().sum(-1)]
    errors.extend((a-b).square().sum(-1) for a, b in zip(ag, tg))
    errors.extend((a-b).square() for a, b in zip(af, tf))
    gesture_groups, face_groups = _groups(joint_names)
    losses, grouped, supports = {}, {}, {}
    for index, (name, error) in enumerate(zip(COMPONENTS, errors)):
        support = rollout_support(unit_kind, index % 4)
        regions = _summarize(error, support, gesture_groups if index < 4 else face_groups)
        grouped[name] = regions
        losses[name] = regions['full']['all' if index < 4 else 'face']
        supports[name] = {
            region: {'count': int(mask.sum()),
                     'committed_endpoints': (support['endpoints'][mask]-history).tolist()}
            for region, mask in support['masks'].items()}
    with torch.no_grad():
        velocity_support = rollout_support(unit_kind, 1)
        adjacency = {}
        for label, angular in (('prediction', ag[0]), ('target', tg[0])):
            angles = torch.linalg.vector_norm(angular, dim=-1) * dt
            adjacency[label] = {
                region: {name: float(angles[:, mask.to(angles.device)][:, :, ids].max().cpu())
                         for name, ids in gesture_groups.items()}
                for region, mask in velocity_support['masks'].items()}
        ranges = {label: {name: {'min': float(face[:, history:, ids].min().cpu()),
                                  'max': float(face[:, history:, ids].max().cpu())}
                          for name, ids in face_groups.items()}
                  for label, face in (('prediction', fp), ('target', ft))}
        amplitude = {label: _amplitude(r[:, history:], f[:, history:], gesture_groups,
                         face_groups, amplitude_block_frames, dt)
                     for label, r, f in (('prediction', rp, fp), ('target', rt, ft))}
        full_amplitude = {label: _amplitude(r[:, history:], f[:, history:], gesture_groups,
                              face_groups, count, dt)[0]
                          for label, r, f in (('prediction', rp, fp), ('target', rt, ft))}
    metrics = _finite_metrics({'component_mse': _scalars(grouped), 'amplitude': amplitude,
                              'full_unit_amplitude': full_amplitude,
                              'max_adjacent_angle_radians': adjacency, 'face_range': ranges})
    return {'losses': losses, 'group_losses': grouped, 'support': supports,
            'metrics': metrics,
            'definition': {'unit_kind': unit_kind, 'dt_seconds': dt,
                           'history_frames': history, 'committed_frames': count,
                           'seams_in_committed': base_support['seams_in_committed'],
                           'amplitude_block_frames': amplitude_block_frames,
                           'angular_convention': 'preceding_body_log_then_untransported_component_differences',
                           'gesture_reduction': 'mean_squared_vector_norm',
                           'face_reduction': 'coefficient_mse', 'quality_thresholds': None}}


@torch.no_grad()
def paired_seed_diagnostics(first, second, *, mean_axis_angle, std_axis_angle,
                            face_mean, face_std, joint_names=CANONICAL_SPINE_NECK_141_JOINTS):
    """Distances only; caller must enforce same audio/speaker/history protocol.

    Requires two complete equal-length committed units. Two seeds provide a
    collapse alarm, not a distribution-quality estimate or a training objective.
    """
    _motion(first, 'first')
    _motion(second, 'second', reference=first)
    if first.shape[1] not in (40, 60):
        raise ValueError('Paired seeds must cover complete 40- or 60-frame units')
    stats = dict(mean_axis_angle=mean_axis_angle, std_axis_angle=std_axis_angle,
                 face_mean=face_mean, face_std=face_std)
    r1, f1 = _physical(first, **stats)
    r2, f2 = _physical(second, **stats)
    groups, faces = _groups(joint_names)
    errors = _rotation_log(r1.transpose(-1, -2) @ r2).square().sum(-1)
    return _finite_metrics({'gesture_rms_radians': {name: float(errors[..., ids].mean().sqrt().cpu()) for name, ids in groups.items()},
            'face_rms_coefficients': {name: float((f1[..., ids]-f2[..., ids]).square().mean().sqrt().cpu()) for name, ids in faces.items()},
            'quality_thresholds': None})
