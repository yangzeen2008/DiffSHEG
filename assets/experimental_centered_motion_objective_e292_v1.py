"""Offline supervised motion-shape auxiliary; no model/training integration.

Center physical rotation matrices and normalized facial coefficients in time.
The paired GT supplies direction/phase. No division by per-clip activity and
no derivative stencils. Constant pose offsets remain for the original loss.
"""


def centered_motion_objective(prediction, target, *, scope, mean_axis_angle,
                              std_axis_angle, face_mean, face_std):
    import torch
    from utils.rollout_objectives import (
        _motion, _physical, _groups, CANONICAL_SPINE_NECK_141_JOINTS,
    )
    _motion(prediction, 'prediction')
    _motion(target, 'target', reference=prediction)
    if prediction.shape[1] not in (40, 60) or scope not in ('block10', 'full'):
        raise ValueError('Require complete archived commit and fixed scope')
    stats = dict(mean_axis_angle=mean_axis_angle, std_axis_angle=std_axis_angle,
                 face_mean=face_mean, face_std=face_std)
    rp, _ = _physical(prediction, **stats)
    rg, _ = _physical(target.detach(), **stats)
    # Existing positive training std defines facial normalization. No scale
    # estimated from these target trajectories or from parameter gradients.
    fp, fg = prediction[..., 141:], target.detach()[..., 141:]
    gestures, faces = _groups(CANONICAL_SPINE_NECK_141_JOINTS)
    width = 10 if scope == 'block10' else prediction.shape[1]
    rows = []
    for start in range(0, prediction.shape[1], width):
        stop = start + width
        for kind, a, b, groups in (
            ('gesture', rp[:, start:stop], rg[:, start:stop], gestures),
            ('face', fp[:, start:stop], fg[:, start:stop], faces),
        ):
            # Center the residual directly: identical prediction/target gives
            # exact zero. Rotations use Frobenius squared /2, faces mean squared.
            e = a - b
            e = e - e.mean(dim=1, keepdim=True)
            for group, ids in groups.items():
                if group in ('all', 'face'):
                    continue
                part = e[:, :, ids]
                loss = (part.square().sum(dim=(-1, -2)).mean() / 2
                        if kind == 'gesture' else part.square().mean())
                rows.append(dict(kind=kind, group=group, start=start,
                                 stop=stop, loss=loss))
    loss = torch.stack([row['loss'] for row in rows]).mean()
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite centered motion objective')
    return dict(loss=loss, rows=rows, training_admitted=False,
                definition='Mean of six subgroup centered paired residuals; '
                           'rotation matrix Frobenius squared/2, face '
                           'training-normalized coefficient MSE')
