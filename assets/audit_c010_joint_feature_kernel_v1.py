"""One joint physical-feature Gaussian score: analytic bandwidth admission.

Reuse accepted output cotangents only. No new model, autodiff, trajectory,
bandwidth scan, training, endpoint perturbation or weight fitting.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import math
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_joint_feature_kernel_20261025'
OLD=ROOT/'logs/c010_real_pair_endpoint_directions_20261025'
MET=ROOT/'logs/c010_conditional_energy_moments_20261025'
LAST=ROOT/'logs/c010_weakened_crps_target_20261025'
def read(p):return json.loads(Path(p).read_text('utf8'))
def binding(p):
    p=Path(p);raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def check(r):assert binding(r['path'])==r,'Changed input '+r['path']
def save(n,x):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def interval(a,b,c):
    """Solve b*exp(-c*z)<=a for z>0 without evaluating any bandwidth."""
    if a>=0 and b<=0:return dict(lower=0.,upper=None,empty=False,case='automatic')
    if a<=0 and b>=0:
        return dict(lower=0.,upper=None,empty=not(a==b==0),case='impossible' if a!=b else 'flat')
    assert a*b>0
    t=math.log(abs(b))-math.log(abs(a))
    # both positive: -c*z <= -t; both negative: c*z <= t.
    k,r=(-c,-t) if a>0 else (c,t)
    if k==0:return dict(lower=0.,upper=None,empty=r<0,case='constant_comparison')
    root=r/k
    if k>0:return dict(lower=0.,upper=root,empty=root<=0,case='upper_bound')
    return dict(lower=max(0.,root),upper=None,empty=False,case='lower_bound')
def intersection(rows,key):
    impossible=[r['key'] for r in rows if r[key]['empty']]
    if impossible:return dict(empty=True,individual_impossible_keys=impossible,lower=0.,upper=None,witness_keys=impossible[:1])
    lo=max(rows,key=lambda r:r[key]['lower'])
    finite=[r for r in rows if r[key]['upper'] is not None]
    hi=min(finite,key=lambda r:r[key]['upper']) if finite else None
    lower=lo[key]['lower'];upper=hi[key]['upper'] if hi else None
    return dict(empty=upper is not None and lower>upper,individual_impossible_keys=[],lower=lower,upper=upper,
        lower_key=lo['key'],upper_key=hi['key'] if hi else None,witness_keys=[lo['key']]+([hi['key']] if hi else []))

def main():
    began=time.monotonic();OUT.mkdir(exist_ok=False)
    historical=read(OLD/'final_handoff_v1.json');bound={r['path']:r for r in historical['artifacts']}
    moment_handoff=read(MET/'final_handoff_v1.json');mb={r['path']:r for r in moment_handoff['artifacts']}
    result_path=OLD/'corrected_v2/directional_result_v1.json';archive_path=OLD/'corrected_v2/endpoint_directions_and_metric_gradients_v1.npz'
    inputs=[binding(Path(__file__)),binding(LAST/'final_handoff_v1.json'),binding(OLD/'final_handoff_v1.json'),binding(MET/'final_handoff_v1.json'),
        bound[str(result_path)],bound[str(archive_path)],bound[str(OLD/'corrected_v2/numpy_readback_v1.json')],
        mb[str(MET/'saved_pair_moment_result_v1.json')],mb[str(MET/'completion_readback_v1.json')]]
    plan=dict(status='FIXED_JOINT_PHYSICAL_FEATURE_KERNEL_ADMISSION',input_bindings=inputs,
        feature_vector='Existing20 scalar energies in their previous order:14 amplitude +6 interior jerk. Preserve the joint vector, not separate marginal kernel scores.',
        fixed_normalization=dict(amplitude='RMS^2/pi^2',jerk='RMS^2*dt^6/(16*pi^2)',dt='1/15',
            justification='SO3 pair angle<=pi; jerk of consecutive principal angular increments norm<=4*pi/dt^3. Normalize by fixed physical upper bounds, not labels, samples or fitted statistics.'),
        kernel='k_h(u,v)=exp(-||u-v||^2/(2*h^2)),h>0; same fixed kernel on observation and pair terms',
        unbiased_pair_score='0.5*k_h(u1,u2)-0.5*k_h(u1,y)-0.5*k_h(u2,y)+0.5',
        population_excess='0.5*MMD_h^2(Q_feature,P_feature); Gaussian characteristic at every fixed finite h>0. Does not identify trajectories lost by the20D feature map.',
        cotangent_formula='grad_i S = (exp(-Ri*z)*Ai-exp(-D*z)*Bi)*z, z=1/(2*h^2); Ai=J_i^T(ui-y), Bi=J_i^T(ui-uj)',
        metrics='All64 previously accepted rows:12pose,12ownjerk,12GTjerkerror,28amplitudeerror; no new metrics or joint weights',
        necessary_condition='Negative joint-score output gradient has no positive slope for all64 saved metrics; separately inspect both right_arm/block5 amplitude errors. This is a local endpoint design screen, not the original quality gate or a parameter guarantee.',
        slope_formula='slope_m(z)=z*exp(-Ri*z)*(b_m*exp(-(D-Ri)*z)-a_m), a_m=dot(metric_grad,Ai), b_m=dot(metric_grad,Bi)',
        analytic_admission='Solve every row for z>0 and intersect; no bandwidth evaluated or selected. Report raw and optimistically guard-relaxed intervals.',
        guards=dict(coefficient='1e-12+1e-6*max(abs(a),abs(b))',exponent='1e-14+1e-8*max(D,Ri)',
            relaxation='Use a_upper, b_lower; c_upper if b_lower>=0 else c_lower. This enlarges feasibility for stored floating cotangents; not a certified bound on physical derivative/model error.'),
        prior_values_known=True,plan_frozen_before_new_kernel_coefficients=True,
        failure_action='Do not tune normalization, h, supports, source or kernel after seeing the interval. Preserve all failures; no automatic next model run.',
        limits=dict(seconds=90,RSS_bytes=1<<30,output_bytes=4<<20),
        no_bandwidth_scan=True,no_model_or_new_autodiff=True,no_new_motion=True,no_optimizer_updates=True,
        primary_source=dict(url='https://jmlr.org/papers/volume13/gretton12a/gretton12a.pdf',location='Theorem5 and characteristic Gaussian discussion pp727-728; Lemma6 MMD expansion'),queued_actions=[])
    save('frozen_plan_v1.json',plan)
    for r in inputs:check(r)
    import numpy as np
    import psutil
    metrics=read(result_path);moments=read(MET/'saved_pair_moment_result_v1.json')
    lookup={(r['draw'],r['arm'],r['kind'],r['scope']):j for j,r in enumerate(metrics['rows'])}
    assert len(metrics['rows'])==64 and len(moments['rows'])==20
    shape=(1,60,192);A=[np.zeros(shape),np.zeros(shape)];B=[np.zeros(shape),np.zeros(shape)]
    u=np.zeros((2,20));target=np.zeros(20);feature_meta=[]
    with np.load(archive_path,allow_pickle=False) as archive:
        feature_grads={}
        for k,row in enumerate(moments['rows']):
            s=1/math.pi**2 if row['kind']=='amplitude_abs_error' else (1/15)**6/(16*math.pi**2)
            feature_meta.append(dict(index=k,kind=row['kind'],arm=row['arm'],scope=row['scope'],fixed_energy_scale=s))
            target[k]=row['draws'][0]['target_RMS']**2*s
            for i,d in enumerate(row['draws']):
                a=d['original_RMS'];u[i,k]=a*a*s
                j=lookup[i+1,row['arm'],row['kind'],row['scope']]
                sign=math.copysign(1,d['signed_RMS_gap']) if row['kind']=='amplitude_abs_error' else 1
                assert np.count_nonzero(archive[f'metric_gradient_{j:03}_{2-i}'])==0
                feature_grads[i,k]=2*a*s*sign*archive[f'metric_gradient_{j:03}_{i+1}']
        assert np.isfinite(u).all() and (u>=0).all() and (u<=1).all() and (target>=0).all() and (target<=1).all()
        for i,k in feature_grads:
            A[i]+=(u[i,k]-target[k])*feature_grads[i,k]
            B[i]+=(u[i,k]-u[1-i,k])*feature_grads[i,k]
        residual=[float(np.square(u[i]-target).sum()) for i in (0,1)];distance=float(np.square(u[0]-u[1]).sum())
        rows=[]
        for j,r in enumerate(metrics['rows']):
            i=r['draw']-1;g=archive[f'metric_gradient_{j:03}_{i+1}']
            assert np.count_nonzero(archive[f'metric_gradient_{j:03}_{2-i}'])==0
            a=float(np.sum(g*A[i]));b=float(np.sum(g*B[i]));c=distance-residual[i]
            eps=1e-12+1e-6*max(abs(a),abs(b));ceps=1e-14+1e-8*max(distance,residual[i])
            optimistic_c=c+ceps if b-eps>=0 else c-ceps
            rows.append(dict(key=r['key'],draw=r['draw'],kind=r['kind'],arm=r['arm'],scope=r['scope'],
                baseline=r['value'],a=a,b=b,R=residual[i],D=distance,c=c,coefficient_guard=eps,exponent_guard=ceps,
                raw_interval_z=interval(a,b,c),optimistic_interval_z=interval(a+eps,b-eps,optimistic_c)))
    raw=intersection(rows,'raw_interval_z');relaxed=intersection(rows,'optimistic_interval_z')
    critical=[r for r in rows if r['kind']=='amplitude_abs_error' and r['arm']=='right_arm' and r['scope']=='block5']
    assert len(critical)==2
    raw_critical=intersection(critical,'raw_interval_z');relaxed_critical=intersection(critical,'optimistic_interval_z')
    protected=[j for j in range(192) if j not in {3*k+n for k in (3,4,5,6,25,26,27,28) for n in range(3)}]
    assert all(np.isfinite(x).all() and np.count_nonzero(x[...,protected])==0 for x in A+B)
    with (OUT/'joint_feature_cotangent_coefficients_v1.npz').open('xb') as f:np.savez_compressed(f,**{f'{name}{i+1}':x for name,values in [('A',A),('B',B)] for i,x in enumerate(values)})
    # Kernel mixture discrimination certificate with t=exp(-1/(2h^2)) in(0,1).
    poly=[F(3,4),-F(1),F(0),F(0),F(1,4)]
    fact=[F(0)]*5
    for i,a in enumerate([F(1),-F(2),F(1)]):
        for j,b in enumerate([F(3),F(2),F(1)]):fact[i+j]+=a*b/4
    assert poly==fact
    for r in inputs:check(r)
    rss=psutil.Process().memory_info().rss
    assert time.monotonic()-began<90 and rss<1<<30
    assert not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules)
    status='JOINT_KERNEL_LOCAL_INTERVAL_CONFLICT_WITH_GUARD' if relaxed['empty'] else 'JOINT_KERNEL_LOCAL_INTERVAL_NOT_REJECTED_NO_QUALITY_PROMOTION'
    result=dict(status=status,source_identity=metrics['source_identity'],pair_seed=metrics['pair_seed'],feature_dimension=20,
        ordered_features=feature_meta,feature_vectors=u.tolist(),target_vector=target.tolist(),R=residual,D=distance,
        metric_rows=64,raw_common_interval_z=raw,optimistic_common_interval_z=relaxed,
        critical_right_arm_block5_raw_interval_z=raw_critical,critical_right_arm_block5_optimistic_interval_z=relaxed_critical,
        rows=rows,scalar_kernel_mixture_excess_certificate='(t-1)^2*(t^2+2t+3)/4>0 for0<t<1; P=delta1,Q=(delta0+delta2)/2',
        theoretical_joint_feature_distribution_identification_retained=True,full_motion_distribution_identification=False,
        bandwidth_values_evaluated=0,no_bandwidth_or_normalization_selected_from_results=True,
        new_model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,new_generated_motion=0,optimizer_updates=0,
        new_physical_metrics_recomputed=0,algebraic_cotangent_combinations=4,
        wall_seconds=time.monotonic()-began,RSS_bytes=rss,old_gate_status='REGRESSION_STOP',training_admission=False,queued_actions=[])
    save('joint_kernel_admission_v1.json',result)
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<4<<20
    print(json.dumps({k:result[k] for k in ('status','R','D','raw_common_interval_z','optimistic_common_interval_z','critical_right_arm_block5_optimistic_interval_z','wall_seconds','RSS_bytes')},indent=2))

if __name__=='__main__':main()
