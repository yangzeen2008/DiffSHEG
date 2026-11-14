# coding: utf-8
"""One fixed output proxy, never a parameter point or network invocation."""
from fractions import Fraction as F
from decimal import Decimal as D
import math


def validate_capture(np, raw, archived, require):
    primal={k[len('primal_'):]:v for k,v in raw.items() if k.startswith('primal_')}
    tangent={k[len('tangent_'):]:v for k,v in raw.items() if k.startswith('tangent_')}
    require(len(raw)==22 and len(primal)==13 and len(tangent)==9,'Complete13 primals and9 tangents')
    require(set(primal)==set(archived),'Original archived13-array membership')
    for k,v in primal.items():
        a=archived[k]
        require(v.shape==a.shape and v.dtype==a.dtype and v.tobytes()==a.tobytes(),'Every anchor array byte preserved')
    for k,v in tangent.items():
        require(k in primal and v.shape==primal[k].shape and v.dtype==primal[k].dtype and np.isfinite(v).all(),'Every real tangent shape/dtype/finite')
    require(not primal['prefix_0'].any() and not tangent['prefix_0'].any() and not primal['mask_0'].any(),'Original constant empty initial history')
    for i in range(4):
        mask=primal['mask_'+str(i)];require(mask.dtype==np.bool_,'Unchanged fixed bool masks')
        for side in (primal,tangent):
            require(np.array_equal(side['window_'+str(i)][mask],side['prefix_'+str(i)][mask]),'Known values preserve actual generated history')
            if i:
                require(np.array_equal(side['prefix_'+str(i)][:,:20],side['window_'+str(i-1)][:,10:30]),'Exact20-frame generated-history recurrence')
    for side in (primal,tangent):
        committed=np.concatenate([side['window_0'][:,:30]]+[side['window_'+str(i)][:,20:30] for i in range(1,4)],axis=1)
        require(committed.tobytes()==side['committed'].tobytes(),'Original unique60-frame commit stitching')
    return tangent['committed'].copy()


def fixed_proxy(np, anchor, tangents, coefficients, budget, require):
    """Only the future actual CPU run may call this constructor."""
    require(len(tangents)==len(coefficients)==23 and anchor.shape==(1,60,192),'Exactly the saved23 coefficients')
    flat=[v.reshape(-1) for v in tangents];out=anchor.copy().reshape(-1);base=anchor.reshape(-1)
    for k in range(len(out)):
        if k%128==0:budget()
        # Fixed direction order; separately rounded products, then accurate sum,
        # then a single binary64 anchor addition. No radius or coefficient search.
        out[k]=float(base[k])+math.fsum(float(coefficients[j])*float(flat[j][k]) for j in range(23))
    require(np.isfinite(out).all(),'Finite single output surrogate')
    return out.reshape(anchor.shape)


def primitive_values(np, torch, y, bank, model, native, budget, require):
    """Value-only physical leaves; identical NumPy reductions to archived primals."""
    from utils.rollout_objectives import _physical,_rotation_log,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    with torch.no_grad():
        R,face=_physical(torch.from_numpy(y),**stats)
        raw=face.numpy()[0].copy()
        adjacent=_rotation_log(R[:,:-1].transpose(-1,-2)@R[:,1:]).numpy()[0].copy()
        energies=np.square(adjacent).sum(-1);pairs={}
        for start,stop in [(i,i+10) for i in range(0,60,10)]+[(0,60)]:
            budget();rr=R[:,start:stop]
            pairs[f'{start}:{stop}']=_rotation_log(rr[:,:,None].transpose(-1,-2)@rr[:,None,:]).numpy()[0].copy()
    values=[]
    for i,row in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        family=row['family'];line=row['lineage']
        if family=='MSE':value=native[row['key']]
        elif family=='raw_face':value=float(raw[line['frame'],line['channel_index']])
        elif family=='transition_energy':value=float(energies[line['frame_to']-1,line['joint_index']])
        else:
            require(family=='amplitude_energy','Only original four primitive families')
            kind,group,span=row['key'].split('/');start,stop=map(int,span.split(':'))
            if kind.startswith('gesture'):
                value=float(np.square(pairs[span][...,gestures[group],:]).sum(-1).mean())
            else:
                part=raw[start:stop,faces[group]];part=part-part.mean(axis=0,keepdims=True);value=float(np.square(part).mean())
        require(math.isfinite(value) and (family=='raw_face' or value>=0),'Finite native physical primitive')
        values.append(value)
    require(len(values)==5985,'All original5985 primitive values')
    return values


def review_primitive_values(values, model):
    """No tangent-plane exclusion here: evaluate all11970 original physical sides."""
    failures=[]
    for i,(value,row) in enumerate(zip(values,model['primitive_rows'])):
        for side,excess in ((2*i,F(value)-F(D(row['upper_exact']))),(2*i+1,F(D(row['lower_exact']))-F(value))):
            if excess>0:failures.append(dict(original_side_index=side,key=row['key'],excess=float(excess)))
    groups=[]
    for g in model['existential_obligations']:
        bound=F(D(g['bound_exact']));xs=[F(values[i]) for i in g['candidate_primitive_indices']]
        count=sum(v>=bound for v in xs) if g['operator']=='some_cell_ge' else sum(v<=bound for v in xs)
        groups.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(xs),satisfying_count=count,passed=count>0,witness_selected=False))
    return dict(original_physical_sides_checked=11970,failed_physical_sides=failures,OR_groups=groups,OR_alternatives_checked=sum(g['candidate_count'] for g in groups),all_OR_passed=all(g['passed'] for g in groups),no_exact_affine_feasibility_admission=True)
