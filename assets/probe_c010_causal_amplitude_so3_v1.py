"""Frozen synthetic noncommutative cases, independent SciPy finite readback.

No model, real motion, AD, optimizer, default inference or old check suite.
The witness constructs target energies; it never supplies a root to the decoder.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT = Path(__file__).resolve().parents[1]
BASE_OUT = ROOT/'logs/c010_causal_amplitude_so3_20261025'
OUT = BASE_OUT/'attempt2'
MODULE = ROOT/'assets/c010_causal_amplitude_so3_v1.py'


def binding(path):
    raw = path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    started = time.monotonic()
    if OUT.exists():
        raise ValueError('Exclusive synthetic geometry output directory required')
    OUT.mkdir()
    import numpy as np
    from scipy.spatial.transform import Rotation

    def wxyz(rot):
        return rot.as_quat()[..., [3,0,1,2]]

    def matrices(quats):
        a = np.asarray(quats,dtype=np.float64)
        return Rotation.from_quat(a[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*a.shape[:-1],3,3)

    def measured(quats):
        matrix = matrices(quats)
        relative = np.swapaxes(matrix[:,None],-1,-2) @ matrix[None,:]
        angles = Rotation.from_matrix(relative.reshape(-1,3,3)).magnitude()
        return float(np.square(angles).mean())

    def measured_entries(history,free):
        a,b = matrices(history)[-1],matrices(free)[0]
        return Rotation.from_matrix(np.swapaxes(a,-1,-2)@b).magnitude().tolist()

    def moved(history,template,axes,scale,shift):
        history,template,axes = map(lambda x:np.asarray(x,dtype=np.float64),(history,template,axes))
        m,joints,_ = template.shape
        anchors = Rotation.from_quat(np.tile(history[-1],(m,1))[:,[1,2,3,0]])
        shape = Rotation.from_rotvec((template*scale).reshape(-1,3))
        shift_rotation = Rotation.from_rotvec(np.tile(axes*shift,(m,1)))
        return wxyz(shift_rotation*anchors*shape).reshape(m,joints,4).tolist()

    h_vectors=[]
    for i in range(30):
        t=i/29
        h_vectors.append([[.035*(j+1)*(t-.5), .025*math.sin(math.pi*t+.2*j), .03*(t-.5)] for j in range(4)])
    h = wxyz(Rotation.from_rotvec(np.asarray(h_vectors).reshape(-1,3))).reshape(30,4,4).tolist()
    template=[]
    blocked=[]
    for i in range(10):
        t=i/9
        template.append([[(.13+.005*j)*(2*t-1), .065*math.sin(math.pi*t+.1*j), .23+.015*j+.025*math.cos(math.pi*t)] for j in range(4)])
        blocked.append([[.2*t, .10*math.sin(math.pi*t), .05*t*t] for j in range(4)])
    axes=np.asarray([[.12*(j-1.5), .09*(-1)**j,1.] for j in range(4)])
    axes=(axes/np.linalg.norm(axes,axis=1)[:,None]).tolist()
    identities=np.tile(np.array([1.,0.,0.,0.]),(30,4,1)).tolist()
    cut_history=json.loads(json.dumps(identities))
    pi_x=wxyz(Rotation.from_rotvec([math.pi,0.,0.])).tolist()
    for i in range(1,30):
        cut_history[i]=[pi_x[:] for _ in range(4)]
    zeros=np.zeros((10,4,3)).tolist()
    witness=moved(h,template,axes,1.08,-.12)
    entry_witness=moved(identities,blocked,axes,1.,.2)
    cut_witness=moved(cut_history,blocked,axes,1.,0.)
    specs=[dict(name='noncommutative_four_joint_constructed_target',history=h,template=template,
                block_energy=measured(witness),cumulative_energy=measured(h+witness),
                witness=dict(scale=1.08,shift=-.12),expected='Record outcome; no tuning if the entry guard rejects'),
           dict(name='finite_amplitude_roots_but_zero_entry_budget',history=identities,template=blocked,
                block_energy=measured(entry_witness),cumulative_energy=measured(identities+entry_witness),
                witness=dict(scale=1.,shift=.2),expected='NO_ENTRY_ADMISSIBLE_ROOT'),
           dict(name='known_pair_floor_rejection',history=h,template=template,
                block_energy=measured(witness),cumulative_energy=0.,expected='CUMULATIVE_TARGET_BELOW_KNOWN_PAIR_FLOOR'),
           dict(name='static_template_nonzero_activity',history=identities,template=zeros,
                block_energy=.01,cumulative_energy=.1,expected='STATIC_TEMPLATE_NONZERO_BLOCK_TARGET'),
           dict(name='principal_cut_domain_rejection',history=cut_history,template=blocked,
                block_energy=measured(cut_witness),cumulative_energy=measured(cut_history+cut_witness),
                expected='CROSS_DISTANCE_AT_PRINCIPAL_CUT')]
    plan=dict(status='FROZEN_NONCOMMUTATIVE_FINITE_GEOMETRY_PLAN',source_bindings=[binding(Path(__file__)),binding(MODULE)],
        cases=specs,shift_axes=axes,readback_atol=1e-10,block_inverse_iterations=64,
        bracket_discovery_iterations=48,per_bracket_root_iterations=64,maximum_evaluations_per_case=350,
        case_and_root_selection='All five fixed cases; root choice after per-joint entry nonincrease minimizes displacement from raw free rotations',
        entry_comparison_tolerance=0,geometric_root_residual_atol=1e-11,budget_seconds=120,
        no_real_motion=True,no_model=True,no_training=True,no_original_quality_gate_change=True,
        no_claim_of_global_feasibility=True,old_checks_rerun=False)
    save('geometry_plan_v1.json',plan)
    spec=importlib.util.spec_from_file_location('c010_noncommutative_geometry',MODULE)
    geo=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geo)
    # Fixed input really exercises noncommuting rotations.
    u=np.asarray(template)
    first=Rotation.from_rotvec(u[0]).as_matrix()
    last=Rotation.from_rotvec(u[-1]).as_matrix()
    commutator=np.linalg.norm(first@last-last@first,axis=(-2,-1))
    assert (commutator>1e-8).all()
    records=[]
    for case in specs:
        if time.monotonic()-started>120:
            raise TimeoutError('Fixed synthetic geometry budget expired')
        before=hashlib.sha256(json.dumps(case['history']).encode()).hexdigest()
        observed=dict(name=case['name'])
        raw=moved(case['history'],case['template'],axes,1.,0.)
        try:
            outcome=geo.decode(case['history'],case['template'],axes,block_energy=case['block_energy'],
                cumulative_energy=case['cumulative_energy'],deadline_monotonic=started+120)
            observed.update(status=outcome['status'],outcome=outcome)
            roots=outcome['roots']
        except geo.GeometryReject as exc:
            observed.update(status=exc.code,evidence=exc.evidence)
            roots=exc.evidence.get('roots',[])
        if case['expected'].startswith(('NO_','CUMULATIVE_','STATIC_','CROSS_')):
            assert observed['status']==case['expected'],(case['name'],observed['status'])
        readback=[]
        for root in roots:
            f=root['free_rotations']
            b=measured(f)
            g=measured(case['history']+list(f))
            entry=measured_entries(case['history'],f)
            baseline=measured_entries(case['history'],raw)
            assert abs(b-case['block_energy'])<1e-10 and abs(g-case['cumulative_energy'])<1e-10
            assert max(abs(a-b) for a,b in zip(entry,root['entry_radians']))<1e-10
            rm,cm=matrices(raw),matrices(f)
            delta=Rotation.from_matrix((np.swapaxes(rm,-1,-2)@cm).reshape(-1,3,3)).magnitude()
            pose=float(np.sqrt(np.square(delta).mean()))
            assert abs(pose-root['pose_displacement_RMS_radians'])<1e-10
            readback.append(dict(shift=root['shift'],block_energy=b,cumulative_energy=g,
                entry_degrees=[v*180/math.pi for v in entry],
                baseline_entry_degrees=[v*180/math.pi for v in baseline],
                accepted_by_runtime_entry_guard=root['entry_nonincrease_each_joint'],
                pose_displacement_RMS_degrees=pose*180/math.pi))
        assert hashlib.sha256(json.dumps(case['history']).encode()).hexdigest()==before
        observed.update(history_unchanged=True,independent_SciPy_readback=readback,
                        no_GT_pose_quality_measured=True)
        save(case['name']+'_v1.json',observed)
        records.append(observed)
    for b in plan['source_bindings']:
        assert binding(Path(b['path']))==b
    assert 'torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules)
    report=dict(status='FIXED_NONCOMMUTATIVE_GEOMETRY_REVIEW_COMPLETE_NOT_MODEL_READY',
        cases=records,commutator_norms=commutator.tolist(),all_histories_unchanged=True,
        accepted_case_count=sum('outcome' in r for r in records),
        model_calls=0,real_motion_reads=0,optimizer_updates=0,new_model_motions=0,
        actual_quality_scores=0,old_screen_status='REGRESSION_STOP',new_training_recipe_selected=False,
        not_general_feasibility_certificate=True,cold_start_missing=True,
        learned_amplitude_predictor_missing=True,differentiation_missing=True,
        world_hand_and_GT_pose_quality_not_measured=True,queued_actions=[],wall_seconds=time.monotonic()-started)
    save('geometry_result_v1.json',report)
    print(json.dumps(dict(status=report['status'],case_statuses=[dict(name=r['name'],status=r['status'],
        roots=r['independent_SciPy_readback']) for r in records],
        commutator_norms=report['commutator_norms'],accepted_cases=report['accepted_case_count'],
        model_calls=0,optimizer_updates=0,wall_seconds=report['wall_seconds']),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
