"""Retrospective finite activity intervals from an existing amplitude-error gate.

Independent NumPy/SciPy recomputation of saved real native trajectories only.
No torch/model/optimizer, interpolated output, scale search or GPU authority.
"""
from pathlib import Path
import hashlib,json,math,runpy,sys,time
ROOT=Path(__file__).absolute().parents[1]
NS=ROOT/'logs/e297_activity_interval_20261014'
FINITE='logs/e296_finite_points_20261014'
BANK='bvh_output/root_motion_validation/principal_v5_temporalA/rollout_component_diagnostic_v1/base_e162/base_e161/inputs.npz'
def load(path):return json.loads((ROOT/path).read_bytes())
def binding(path):
    file=ROOT/path;h=hashlib.sha256()
    with file.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return dict(path=path,bytes=file.stat().st_size,sha256=h.hexdigest())
def save(name,value):
    with (NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return binding(str((NS/name).relative_to(ROOT)).replace('\\','/'))
def main():
    start=time.monotonic();NS.mkdir(exist_ok=False)
    receipt=load(FINITE+'/delivery_receipt_v1.json')
    paths=[FINITE+'/finite_point_outputs_v1.npz',FINITE+'/metrics_native_v1.json',
        FINITE+'/author_review_v1.json',FINITE+'/delivery_receipt_v1.json',
        BANK,'datasets/beat_bvh_layout.py','utils/deployment_contract.py','utils/rollout_objectives.py',
        'assets/experimental_rollout_pair_quality_v1.py','assets/audit_e297_activity_interval_v1.py',
        'article/thesis_draft.md','article/thesis_draft_2026-10-14_rollout_ablation.md']
    inputs=[binding(path) for path in paths]
    old={b['path']:b for b in receipt['bindings']}
    for b in inputs:
        if b['path'] in old:assert b==old[b['path']],b['path']
    plan=dict(status='CPU_ONLY_RETROSPECTIVE_ACTIVITY_INTERVAL_PLAN',bindings=inputs,
        rule='abs(A_candidate-A_GT)<=abs(A_B1-A_GT); equivalently '
             'max(0,A_GT-abs(A_B1-A_GT))^2<=P_candidate<=(A_GT+abs(A_B1-A_GT))^2',
        anatomical_groups=['left_arm','left_fingers','right_arm','right_fingers','mouth_jaw','other_face'],
        supports=[[0,60]]+[[s,s+10] for s in range(0,60,10)],
        scientific_gate_tolerance=0,computation_parity_abs=1e-12,computation_parity_rel=1e-9,
        proposal_scale=1.0,rule_derived_after_E296_results=True,
        existing_amplitude_metric_equivalence_NOT_new_preregistered_quality_gate=True,
        no_new_model_or_proposal=True,no_threshold_fit=True,no_scale_search=True,
        parameter_updates=0,training_admitted=False)
    plan_binding=save('offline_plan_v1.json',plan)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    from scipy.spatial.transform import Rotation
    layout=runpy.run_path(str(ROOT/'datasets/beat_bvh_layout.py'))['CANONICAL_SPINE_NECK_141_JOINTS']
    faces=runpy.run_path(str(ROOT/'utils/deployment_contract.py'))['FACIAL_CHANNELS']
    gestures={}
    for side,prefix in [('left','L'),('right','R')]:
        gestures[side+'_arm']=[layout.index(prefix+s) for s in ('Shoulder','Arm','Arm1','Hand')]
        gestures[side+'_fingers']=[i for i,n in enumerate(layout) if n.startswith(prefix+'Hand') and n!=prefix+'Hand']
    mouth=[i for i,n in enumerate(faces) if n.startswith(('mouth','jaw'))]
    facegroups={'mouth_jaw':mouth,'other_face':[i for i in range(51) if i not in mouth]}
    with np.load(ROOT/BANK,allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/FINITE/'finite_point_outputs_v1.npz',allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    raw['GT']=bank['gt_normalized'][0,:60][None].astype(np.float64)
    assert all(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all() for v in raw.values())
    assert np.all(bank['face_std']>0)
    aa_std=np.maximum(bank['aa_std'].astype(np.float64),.01)
    energies={};amplitudes={};parity=[]
    native=load(FINITE+'/metrics_native_v1.json')['metrics']
    for point,value in raw.items():
        rotations=Rotation.from_rotvec((value[...,:141]*aa_std+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3)
        physical_face=value[...,141:]*bank['face_std']+bank['face_mean']
        for a,b in plan['supports']:
            rotation=rotations[:,a:b];face=physical_face[:,a:b]
            pair=rotation[:,:,None].swapaxes(-1,-2)@rotation[:,None,:]
            angles=Rotation.from_matrix(pair.reshape(-1,3,3)).as_rotvec().reshape(1,b-a,b-a,47,3)
            sq=np.square(angles).sum(-1)
            var=np.square(face-face.mean(axis=1,keepdims=True))
            for group,ids in {**gestures,**facegroups}.items():
                key=f'{group}/{a}:{b}'
                energy=float((sq if group in gestures else var)[...,ids].mean())
                amplitude=math.sqrt(energy)
                energies.setdefault(point,{})[key]=energy;amplitudes.setdefault(point,{})[key]=amplitude
                reference_point='baseline_B1' if point=='GT' else point
                side='target' if point=='GT' else 'prediction'
                item=(native[reference_point]['full_unit_amplitude'][side] if (a,b)==(0,60)
                    else native[reference_point]['amplitude'][side][a//10])
                kind='gesture_pairwise_rms_radians' if group in gestures else 'face_temporal_std_coefficients'
                ref=item[kind][group]
                assert math.isclose(amplitude,ref,rel_tol=plan['computation_parity_rel'],abs_tol=plan['computation_parity_abs']),(point,key,amplitude,ref)
                parity.append(dict(point=point,key=key,amplitude=amplitude,native=ref,error=abs(amplitude-ref)))
    rows=[]
    for point in ('baseline_B1','CFM_proposed_point','joint_proposed_point'):
        for key in amplitudes[point]:
            A0=amplitudes['baseline_B1'][key];G=amplitudes['GT'][key];A=amplitudes[point][key]
            e0=abs(A0-G);e1=abs(A-G)
            lo=max(0.,G-e0);hi=G+e0
            # e1<=e0 is the authoritative pre-existing gate. Near equality,
            # boundary squaring has rounding, never a new scientific tolerance.
            accepted=e1<=e0;flag='PASS' if accepted else 'ABOVE_UPPER' if A>G else 'BELOW_LOWER'
            native_point='baseline_B1' if point=='baseline_B1' else point
            ns=native[native_point]
            group,span=key.split('/');a,b=map(int,span.split(':'))
            kind='gesture_pairwise_rms_radians' if group in gestures else 'face_temporal_std_coefficients'
            def native_amp(w,side):return (w['full_unit_amplitude'][side] if (a,b)==(0,60) else w['amplitude'][side][a//10])[kind][group]
            native_e0=abs(native_amp(native['baseline_B1'],'prediction')-native_amp(ns,'target'))
            native_e1=abs(native_amp(ns,'prediction')-native_amp(ns,'target'))
            assert accepted==(native_e1<=native_e0),'Independent acceptance classification parity'
            rows.append(dict(point=point,key=key,GT_amplitude=G,baseline_amplitude=A0,candidate_amplitude=A,
                energy_lower=lo*lo,energy_upper=hi*hi,candidate_energy=energies[point][key],
                baseline_energy=energies['baseline_B1'][key],baseline_error=e0,candidate_error=e1,
                error_increase=e1-e0,status=flag))
    assert len(parity)==168 and len(rows)==126
    counts={point:{flag:sum(r['point']==point and r['status']==flag for r in rows) for flag in ('PASS','ABOVE_UPPER','BELOW_LOWER')}
        for point in ('baseline_B1','CFM_proposed_point','joint_proposed_point')}
    assert counts['baseline_B1']==dict(PASS=42,ABOVE_UPPER=0,BELOW_LOWER=0)
    rf=[r for r in rows if r['key']=='right_fingers/0:60']
    assert len(rf)==3 and all(r['status']=='ABOVE_UPPER' for r in rf if r['point']!='baseline_B1')
    oldreview=load(FINITE+'/author_review_v1.json');linear=[]
    for point,label in [('CFM_proposed_point','CFM'),('joint_proposed_point','joint')]:
        row=next(r for r in rf if r['point']==point);u=oldreview['proposal_scalar_file_review'][label]['activity']
        lower=row['energy_lower']-row['baseline_energy'];upper=row['energy_upper']-row['baseline_energy']
        linear.append(dict(point=point,allowed_linear_energy_change_lower=lower,allowed_linear_energy_change_upper=upper,
            observed_directional_energy_change=u,violates_upper=u>upper,
            actual_energy_excess_over_upper=row['candidate_energy']-row['energy_upper'],
            linear_strip_is_NOT_finite_guarantee=True))
    assert all(r['violates_upper'] for r in linear)
    for b in inputs:assert binding(b['path'])==b,'All source and archive inputs unchanged'
    assert 'torch' not in sys.modules and not any(m=='models' or m.startswith('models.') for m in sys.modules)
    result=dict(status='RETROSPECTIVE_TWO_SIDED_ACTIVITY_RULE_REJECTS_BOTH_SAVED_POINTS',plan_binding=plan_binding,
        source_binding=binding('assets/audit_e297_activity_interval_v1.py'),independent_amplitude_parity=parity,
        independent_amplitude_parity_count=len(parity),max_amplitude_parity_error=max(r['error'] for r in parity),
        finite_interval_rows=rows,counts=counts,right_fingers_full_rows=rf,right_fingers_linear_strips=linear,
        interpretation='Equivalent expression of the existing amplitude-error gate on three saved native outputs. '
            'Rejection at scale1 is retrospective; no accepted new displacement/quality or preregistered improvement claim.',
        retrospective_rule=True,parameter_updates=0,GPU=False,torch_imported=False,model_loaded=False,
        proposed_weights_or_scale_search=False,training_admitted=False,quality='NOT_EVALUATED',independent_researcher=False,
        wall_seconds=time.monotonic()-start)
    print(json.dumps(dict(status=result['status'],counts=counts,linear_strips=linear,
        max_parity_error=result['max_amplitude_parity_error'],binding=save('activity_interval_review_v1.json',result))))
if __name__=='__main__':main()
