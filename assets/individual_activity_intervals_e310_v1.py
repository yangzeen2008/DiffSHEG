"""Individual physical-energy intervals on the original42 output supports.

This diagnostic operator exports output normals, not model parameter maps.
It installs no optimizer, inference policy, step scale, or weighted loss.
"""
GROUPS=('left_arm','left_fingers','right_arm','right_fingers','mouth_jaw','other_face')
SUPPORTS=((0,60),)+tuple((s,s+10) for s in range(0,60,10))
KEYS=tuple(f'{group}/{start}:{stop}' for group in GROUPS for start,stop in SUPPORTS)

def individual_activity_energies(committed,stats):
    import torch
    from utils.rollout_objectives import _physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    if not isinstance(committed,torch.Tensor) or committed.shape!=(1,60,192) or not torch.isfinite(committed).all():
        raise ValueError('Original finite full60/192 committed output required')
    rotations,face=_physical(committed,**stats)
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    energies={}
    for group in GROUPS:
        for start,stop in SUPPORTS:
            if group in gestures:
                part=rotations[:,start:stop,gestures[group]]
                energy=_rotation_log(part[:,:,None].transpose(-1,-2)@part[:,None,:]).square().sum(-1).mean()
            else:
                part=face[:,start:stop,faces[group]]
                energy=(part-part.mean(dim=1,keepdim=True)).square().mean()
            energies[f'{group}/{start}:{stop}']=energy
    return energies

def individual_interval_rows(energies,intervals):
    import math,torch
    if tuple(energies)!=KEYS or set(intervals)!=set(KEYS):
        raise ValueError('All42 original energies and intervals required')
    rows=[]
    for key in KEYS:
        value=energies[key];lower,upper=intervals[key]
        if not isinstance(value,torch.Tensor) or value.numel()!=1 or not torch.isfinite(value).all():
            raise ValueError('Each physical energy must be a finite scalar')
        if not all(math.isfinite(x) for x in (lower,upper)) or not 0<=lower<=upper:
            raise ValueError('Original finite ordered energy interval required')
        rows.append(dict(key=key,energy=value,lower_energy=lower,upper_energy=upper,
            lower_rhs=lower-value,upper_rhs=upper-value))
    return rows
