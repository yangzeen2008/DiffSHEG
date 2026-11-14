"""Offline output-cotangent projection, NOT the derivative of a new loss.

For disjoint frame/group supports, Euclidean projection onto q.dot(g)<=0
when physical prediction activity P is below paired target activity G.
q is the derivative of the existing physical squared activity metric.
An output-space first-order constraint is not a model/Adam update guarantee.
"""


def project_activity_cotangent(prediction, target, cotangent, *, scope,
                               mean_axis_angle, std_axis_angle, face_mean, face_std):
    import torch
    from utils.rollout_objectives import (
        _motion, _physical, _groups, _rotation_log, CANONICAL_SPINE_NECK_141_JOINTS,
    )
    _motion(prediction, 'prediction')
    _motion(target, 'target', reference=prediction)
    _motion(cotangent, 'cotangent', reference=prediction)
    if prediction.shape[1] not in (40, 60) or scope not in ('block10', 'full'):
        raise ValueError('Require full archived unit and frozen scope')
    x = prediction.detach().clone().requires_grad_(True)
    rp, fp = _physical(x, mean_axis_angle=mean_axis_angle, std_axis_angle=std_axis_angle,
                       face_mean=face_mean, face_std=face_std)
    rg, fg = _physical(target.detach(), mean_axis_angle=mean_axis_angle,
                       std_axis_angle=std_axis_angle, face_mean=face_mean, face_std=face_std)
    gg, ff = _groups(CANONICAL_SPINE_NECK_141_JOINTS)
    groups = [('gesture', k, v) for k, v in gg.items() if k != 'all']
    groups += [('face', k, v) for k, v in ff.items() if k != 'face']
    width = 10 if scope == 'block10' else x.shape[1]
    projected = cotangent.detach().clone()
    rows = []
    for start in range(0, x.shape[1], width):
        stop = start + width
        for kind, group, ids in groups:
            energies = []
            for r, f in ((rp, fp), (rg, fg)):
                if kind == 'gesture':
                    part = r[:, start:stop, ids]
                    energy = _rotation_log(part[:, :, None].transpose(-1, -2)
                                           @ part[:, None, :]).square().sum(-1).mean()
                else:
                    part = f[:, start:stop, ids]
                    energy = (part[:, :, None] - part[:, None, :]).square().mean() / 2
                energies.append(energy)
            P, G = energies
            q = torch.autograd.grad(P, x, retain_graph=True)[0].detach()
            norm2 = q.square().sum()
            before = (q * projected).sum()
            active = bool(P.detach() < G.detach() and before > 0 and norm2 > 0)
            multiplier = before / norm2 if active else norm2.new_zeros(())
            # q lives only on this group's frames/channels. All supports are
            # disjoint, so one projection does not change another constraint.
            if active:
                projected = projected - multiplier * q
            after = (q * projected).sum()
            coords = [3*j+k for j in ids for k in range(3)] if kind == 'gesture' else [141+j for j in ids]
            rows.append(dict(kind=kind, group=group, ids=tuple(ids), coordinates=coords,
                start=start, stop=stop, prediction_energy=float(P.detach()),
                target_energy=float(G.detach()), gradient_squared_norm=float(norm2),
                before_pairing=float(before), after_pairing=float(after), active=active,
                multiplier=float(multiplier),
                energy_gradient_support=q[:, start:stop, coords].clone()))
    if not torch.isfinite(projected).all():
        raise ValueError('Nonfinite projected cotangent')
    return dict(cotangent=projected, rows=rows, training_admitted=False,
                definition='Euclidean output-space halfspace projection on '
                           'disjoint native physical activity derivatives')
