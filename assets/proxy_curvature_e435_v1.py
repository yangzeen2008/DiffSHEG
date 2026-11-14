# coding: utf-8
"""Residual-space identities on two already stored outputs; no point constructor."""
from fractions import Fraction as F

def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))

def decompose(a,b,d,denominator,stored0,stored1,stored_slope,budget):
    e0=e1=tangent=geometric=quadratic=F(0)
    for k,(u,v,w) in enumerate(zip(a,b,d)):
        if k%512==0:budget()
        u,v,w=F(float(u)),F(float(v)),F(float(w));delta=v-u
        e0+=u*u;e1+=v*v;tangent+=2*u*w
        geometric+=2*u*(delta-w);quadratic+=delta*delta
    e0/=denominator;e1/=denominator;tangent/=denominator;geometric/=denominator;quadratic/=denominator
    linear_agreement=tangent-stored_slope
    numeric_reductions=(F(stored1)-e1)+(e0-F(stored0))
    observed=F(stored1)-F(stored0)-stored_slope
    if observed!=geometric+quadratic+linear_agreement+numeric_reductions:raise RuntimeError('Exact residual identity failed')
    pieces=dict(observed_proxy_minus_exact_affine=observed,nonlinear_residual_cross_term=geometric,observed_residual_change_squared=quadratic,analytic_projection_minus_archived_slope=linear_agreement,serialized_reduction_shift=numeric_reductions,anchor_exact_residual_energy=e0,proxy_exact_residual_energy=e1,analytic_residual_energy_derivative=tangent)
    return dict(exact_identity=True,denominator=denominator,coordinates=len(a),pieces_exact={k:pack(v) for k,v in pieces.items()},pieces_float={k:float(v) for k,v in pieces.items()},residual_space_identity_not_a_network_remainder_bound=True)

def value_core(np,torch,y,truth,bank,spans,budget):
    from utils.rollout_objectives import _physical,_rotation_log,_temporal
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    with torch.no_grad():
        R,face=_physical(torch.from_numpy(y),**stats);Rt,Ft=_physical(torch.from_numpy(truth),**stats)
        angular,facial=_temporal(R,face,1/15);tg,tf=_temporal(Rt,Ft,1/15)
        pose=_rotation_log(R.transpose(-1,-2)@Rt).numpy()[0].copy()
        adjacent=_rotation_log(R[:,:-1].transpose(-1,-2)@R[:,1:]).numpy()[0].copy()
        angle=(torch.linalg.vector_norm(angular[0],dim=-1)*(1/15)).numpy()[0].copy();pairs={}
        for start,stop in spans:
            budget();rr=R[:,start:stop]
            pairs[f'{start}:{stop}']=_rotation_log(rr[:,:,None].transpose(-1,-2)@rr[:,None,:]).numpy()[0].copy()
    return dict(pose=pose,adjacent=adjacent,angle=angle,angular=[x.numpy()[0].copy() for x in angular],target_angular=[x.numpy()[0].copy() for x in tg],face=[x.numpy()[0].copy() for x in facial],target_face=[x.numpy()[0].copy() for x in tf],pairs=pairs)

def linear_core(np,geometry):
    angular=[geometry['adjacent'][1]/(1/15)];face=[geometry['face'][1]]
    for unused in range(2):angular.append(np.diff(angular[-1],axis=0)/(1/15))
    for unused in range(3):face.append(np.diff(face[-1],axis=0)/(1/15))
    return dict(pose=geometry['pose'][1],adjacent=geometry['adjacent'][1],angular=angular,face=face,pairs={k:v[1] for k,v in geometry['pairs'].items()})

def residuals(np,row,guard,first,second,linear,groups,faces,masks):
    family=row['family'];line=row['lineage']
    if family=='transition_energy':
        t,j=line['frame_to']-1,line['joint_index'];return first['adjacent'][t,j],second['adjacent'][t,j],linear['adjacent'][t,j],1
    if family=='amplitude_energy':
        kind,group,span=row['key'].split('/');start,stop=map(int,span.split(':'))
        if kind.startswith('gesture'):
            ids=groups[group];a=first['pairs'][span][...,ids,:];b=second['pairs'][span][...,ids,:];d=linear['pairs'][span][...,ids,:];n=a.size//3
        else:
            ids=faces[group]
            def centered(core):
                part=core['face'][0][start:stop,ids];return part-part.mean(axis=0,keepdims=True)
            a,b,d=centered(first),centered(second),centered(linear);n=a.size
    else:
        if family!='MSE':raise RuntimeError('Only squared failure primitives')
        component,region,group=row['key'].split('/')[1:];ids=guard['group_indices'];order=dict(pose=0,reconstruction=0,velocity=1,acceleration=2,jerk=3)[component.split('_',1)[1]];mask=masks[order][region]
        def observed(core):
            if component=='gesture_pose':return core['pose']
            if component.startswith('gesture'):return core['angular'][order-1]-core['target_angular'][order-1]
            return core['face'][order]-core['target_face'][order]
        d=linear['pose'] if component=='gesture_pose' else linear['angular'][order-1] if component.startswith('gesture') else linear['face'][order]
        a,b,d=observed(first)[mask][:,ids],observed(second)[mask][:,ids],d[mask][:,ids]
        n=a.size//3 if component.startswith('gesture') else a.size
    return a.reshape(-1),b.reshape(-1),d.reshape(-1),n
