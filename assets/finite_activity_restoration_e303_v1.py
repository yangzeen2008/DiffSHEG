"""Six separate physical violation merits, covering all42 full/block regions.

These are diagnostic restoration functions, not a new weighted training loss.
Parameter VJPs must come from the complete physical forward dependency graph.
"""
GROUPS=('left_arm','left_fingers','right_arm','right_fingers','mouth_jaw','other_face')
SUPPORTS=('0:60','0:10','10:20','20:30','30:40','40:50','50:60')

def activity_restoration_merits(energies,intervals):
    import torch
    expected={g+'/'+s for g in GROUPS for s in SUPPORTS}
    if set(energies)!=expected or set(intervals)!=expected:
        raise ValueError('All42 original full/block physical regions are required')
    result={}
    for group in GROUPS:
        terms=[]
        for support in SUPPORTS:
            key=group+'/'+support;P=energies[key];lower,upper=intervals[key]
            if not isinstance(P,torch.Tensor) or P.numel()!=1 or not torch.isfinite(P).all() or not 0<=lower<=upper:
                raise ValueError('Finite scalar energy and exact ordered original bounds required')
            terms.append(torch.relu(P-upper).square()+torch.relu(lower-P).square())
        result[group]=torch.stack(terms).sum()
    return result
