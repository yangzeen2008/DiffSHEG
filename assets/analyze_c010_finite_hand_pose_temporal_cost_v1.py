"""Attribute the NEW saved R/A/K finite repair's temporal cost; no new motion or GT.

Exact diagnostic identities in the original body-log component convention,
not a causal counterfactual, covariant jerk or replacement quality evaluation.
"""
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN, OUT as FINITE, CE, read, binding, verified
OUT = ROOT/'logs/c010_finite_hand_pose_temporal_cost_CPU_20261027'


def save(name, value):
    with (OUT/name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    assert not OUT.exists(), 'Exclusive new saved-cost diagnosis; no retry or candidate'
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    from utils.c010_arm_opened_bank_adapter import layout
    start = time.monotonic()
    def budget():
        assert time.monotonic()-start < 120 and psutil.Process().memory_info().rss < 512 << 20
    gen = read(RUN/'actual_run/generation_result_v1.json')
    finite = read(FINITE/'generation_result_v1.json')
    quality = read(FINITE/'quality_result_v1.json')
    old_handoff = read(FINITE/'final_handoff_v1.json')
    assert old_handoff['processes_closed'] and quality['status'] == 'JOINT_QUALITY_STOP'
    assert len(gen['cases']) == len(finite['cases']) == 16
    stats = read(CE)['stats']
    paths = [Path(__file__), RUN/'actual_run/generation_result_v1.json',FINITE/'generation_result_v1.json',
             FINITE/'quality_result_v1.json', FINITE/'final_handoff_v1.json',CE,
             ROOT/'utils/rollout_objectives.py',ROOT/'utils/c010_arm_screen_metrics.py',
             ROOT/'datasets/beat_bvh_layout.py']
    paths += [RUN/f'actual_run/case_{i:02d}_metrics_v1.json' for i in range(16)]
    paths += [FINITE/f'case_{i:02d}_metrics_v1.json' for i in range(16)]
    inputs = [binding(p) for p in paths]+list(stats.values())
    inputs += [c['arrays_binding'] for c in gen['cases']]+[c['output'] for c in finite['cases']]
    for b in inputs:
        budget();verified(b)
    channels,names = layout()
    ids = {s:[names.index(s+n) for n in ('Shoulder','Arm','Arm1','Hand')] for s in ('L','R')}
    OUT.mkdir()
    save('plan_v1.json',dict(status='NEW_FINITE_K_SAVED_TEMPORAL_ATTRIBUTION_ONLY',input_bindings=inputs,
        identities=[c['identity'] for c in gen['cases']],tracks=['R','A','K'],joints=ids,
        regions=['full','seam','interior'],seams=[30,40,50],fps=15,
        velocity='Log(Q[t].T @ Q[t+1])*15',jerk='second forward component difference of velocity *15**2',
        split='d=J(A)-J(R),c=J(K)-J(A); E(K)-E(A)=2<JA,c>+<c,c>',
        joint_contribution='per-joint time-mean squared vector divided by four; sums to original arm energy',
        pooling='equal seed means within eight sources; exactly two seeds per source',
        questions=['Where is A-to-K jerk cost incurred: wrist or upstream?',
                   'Is positive cost a correction-energy effect or its cross term with A?',
                   'How much of the original R-to-A energy benefit survives?'],
        checks=dict(saved_self_energy_checks=288,rtol=1e-10,atol=1e-7,
                    independent='explicit quaternion multiplication and atan2 log, no matrix-log call',
                    algebra_rtol=1e-10,algebra_atol=1e-7),
        no_GT_payloads=True,no_full_rescore=True,no_new_candidate=True,no_projection_or_solver=True,
        no_direction_vector_export=True,no_gate_changes=True,new_models=0,updates=0,
        CPU_seconds=120,RSS_bytes=512 << 20,output_bytes=4 << 20,queued_actions=[]))
    mean = np.load(io.BytesIO(verified(stats['aa_mean'])),allow_pickle=False).astype(np.float64)
    std = np.maximum(np.load(io.BytesIO(verified(stats['aa_std'])),allow_pickle=False).astype(np.float64),.01)
    checks, rows, per_joint, margin = [], [], [], []
    endpoints = np.arange(3,60)
    seam = np.logical_or.reduce([(endpoints-3 < b)&(endpoints >= b) for b in (30,40,50)])
    masks = dict(full=np.ones(57,dtype=bool),seam=seam,interior=~seam)

    def energy(x):
        return float(np.mean(np.sum(x*x,axis=-1)))

    def inner(x,y):
        return float(np.mean(np.sum(x*y,axis=-1)))

    def quat_velocity(aa):
        q = Rotation.from_rotvec(aa.reshape(-1,3)).as_quat().reshape(60,47,4)
        av,aw = -q[:-1,:,:3],q[:-1,:,3:]
        bv,bw = q[1:,:,:3],q[1:,:,3:]
        v = aw*bv+bw*av+np.cross(av,bv)
        w = aw*bw-np.sum(av*bv,axis=-1,keepdims=True)
        sign = np.where(w < 0,-1.,1.)
        v,w = v*sign,w*sign
        norm = np.linalg.norm(v,axis=-1,keepdims=True)
        angle = 2*np.arctan2(norm,w)
        scale = np.divide(angle,norm,out=np.full_like(norm,2.),where=norm > 1e-15)
        return v*scale*15

    for i,(base,repair) in enumerate(zip(gen['cases'],finite['cases'])):
        budget()
        assert base['identity'] == repair['identity']
        with np.load(io.BytesIO(verified(base['arrays_binding'])),allow_pickle=False) as z:
            arrays = dict(R=z['reference_committed'][0],A=z['composite_committed'][0])
        with np.load(io.BytesIO(verified(repair['output'])),allow_pickle=False) as z:
            arrays['K'] = z['repaired_committed']
        old = read(RUN/f'actual_run/case_{i:02d}_metrics_v1.json')['tracks']
        saved = dict(R=old['reference'],A=old['composite'],K=read(FINITE/f'case_{i:02d}_metrics_v1.json')['metrics'])
        vectors = {}
        for track,x in arrays.items():
            aa = (x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
            matrices = Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
            v = Rotation.from_matrix((matrices[:-1].swapaxes(-1,-2)@matrices[1:]).reshape(-1,3,3)).as_rotvec().reshape(59,47,3)*15
            independent = quat_velocity(aa)
            assert np.allclose(v,independent,rtol=1e-10,atol=1e-10)
            vectors[track] = np.diff(v,n=2,axis=0)*15**2
            j2 = np.diff(independent,n=2,axis=0)*15**2
            assert np.allclose(vectors[track],j2,rtol=1e-10,atol=1e-8)
            margin.append(float(np.pi-np.max(np.linalg.norm(v,axis=-1))/15))
            for side,joints in ids.items():
                for region,mask in masks.items():
                    e = energy(vectors[track][mask][:,joints])
                    field = 'gesture_jerk/'+region+'/'+('left_arm' if side == 'L' else 'right_arm')
                    declared = saved[track]['self_motion'][field]['prediction_energy']
                    assert math.isclose(e,declared,rel_tol=1e-10,abs_tol=1e-7),(i,track,field,e,declared)
                    checks.append(dict(case=i,track=track,side=side,region=region,absolute_error=abs(e-declared)))
        for side,joints in ids.items():
            for region,mask in masks.items():
                R,A,K = (vectors[t][mask][:,joints] for t in ('R','A','K'))
                c,d = K-A,A-R
                cross,own = 2*inner(A,c),energy(c)
                delta = energy(K)-energy(A)
                assert math.isclose(delta,cross+own,rel_tol=1e-10,abs_tol=1e-7)
                e = {t:energy(vectors[t][mask][:,joints]) for t in ('R','A','K')}
                rows.append(dict(case=i,identity=base['identity'],side=side,region=region,
                    energies=e,repair_cross=cross,repair_energy=own,delta_K_minus_A=delta,
                    A_change_from_R_energy=energy(d),repair_dot_A_change_from_R=inner(c,d)))
                contributions = []
                for j,joint in enumerate(joints):
                    own_j,cross_j = energy(c[:,j])/4,2*inner(A[:,j],c[:,j])/4
                    dj = (energy(K[:,j])-energy(A[:,j]))/4
                    assert math.isclose(dj,own_j+cross_j,rel_tol=1e-10,abs_tol=1e-7)
                    contributions.append(dj)
                    per_joint.append(dict(case=i,side=side,region=region,joint=names[joint],
                        R_energy_contribution=energy(R[:,j])/4,A_energy_contribution=energy(A[:,j])/4,
                        K_energy_contribution=energy(K[:,j])/4,repair_energy_contribution=own_j,
                        repair_cross_contribution=cross_j,delta_K_minus_A=dj))
                assert math.isclose(sum(contributions),delta,rel_tol=1e-10,abs_tol=1e-7)
    assert len(checks) == 288 and len(per_joint) == 384 and len(rows) == 96
    pooled = {}
    for side in ids:
        for region in masks:
            selected = [r for r in rows if r['side'] == side and r['region'] == region]
            assert len(selected) == 16
            for clip in {r['identity']['clip'] for r in selected}:
                assert len([r for r in selected if r['identity']['clip'] == clip]) == 2
            avg = lambda vals:math.fsum(vals)/16
            energies = {t:avg([r['energies'][t] for r in selected]) for t in ('R','A','K')}
            delta = energies['K']-energies['A']
            benefit = energies['R']-energies['A']
            joints = {}
            for joint in [names[j] for j in ids[side]]:
                rr = [r for r in per_joint if (r['side'],r['region'],r['joint']) == (side,region,joint)]
                joints[joint] = {k:avg([r[k] for r in rr]) for k in ('R_energy_contribution','A_energy_contribution',
                    'K_energy_contribution','repair_energy_contribution','repair_cross_contribution','delta_K_minus_A')}
                joints[joint]['share_of_net_increase'] = joints[joint]['delta_K_minus_A']/delta if delta else None
            pooled[side+'_'+region] = dict(energies=energies,RMS={t:math.sqrt(e) for t,e in energies.items()},
                delta_K_minus_A=delta,repair_cross=avg([r['repair_cross'] for r in selected]),
                repair_energy=avg([r['repair_energy'] for r in selected]),
                original_R_to_A_benefit_energy=benefit,retained_benefit_fraction=(energies['R']-energies['K'])/benefit if benefit else None,
                case_increases=sum(r['delta_K_minus_A'] > 0 for r in selected),joints=joints)
    for side,label in (('L','left_arm'),('R','right_arm')):
        p = pooled[side+'_interior']
        original = next(r for r in quality['K_vs_R']['core'] if r['metric'] == 'gesture_jerk/interior/'+label)
        assert math.isclose(p['RMS']['K'],original['candidate'],rel_tol=1e-10)
        assert math.isclose(p['RMS']['R'],original['baseline'],rel_tol=1e-10)
    for b in inputs:
        budget();verified(b)
    assert 'torch' not in sys.modules
    result = dict(status='NEW_FINITE_K_TEMPORAL_COST_ATTRIBUTION_COMPLETE',pooled=pooled,
        per_case=rows,per_joint=per_joint,saved_energy_readback=checks,
        saved_energy_checks=len(checks),independent_quaternion_velocity_checks=48,
        min_adjacent_angle_pi_margin_radians=min(margin),
        max_saved_energy_absolute_error=max(c['absolute_error'] for c in checks),
        limitations=['Algebraic attribution in original body-log axes, not Riemannian covariant jerk',
                     'No branch, objective or history intervention; not independent causal attribution',
                     'No new candidate, perceptual quality, GT or full original rescore'],
        CPU_seconds=time.monotonic()-start,new_models=0,new_fields=0,model_AD=0,model_parameter_updates=0,
        new_poses=0,label_payloads=0,old_score_recomputations=0,queued_actions=[])
    save('result_v1.json',result)
    assert sum(p.stat().st_size for p in OUT.iterdir()) < 4 << 20
    print(json.dumps(dict(status=result['status'],interior={s:pooled[s+'_interior'] for s in ids},
        saved_energy_checks=len(checks),readback_error=result['max_saved_energy_absolute_error'],seconds=result['CPU_seconds']),ensure_ascii=False))


if __name__ == '__main__':
    main()
