"""Saved-output diagnostic of body-component vs common parent-axis differences.

No new motion, target arrays, models, gradients or parameter intervention.
The alternate statistic is NOT world FK jerk or a replacement quality gate.
"""
import ast
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require

RUN = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT = ROOT/'logs/c010_joint_frame_sensitivity_CPU_20261027'
DT = 1/15


def read(path):
    require(Path(path).stat().st_size < 8 << 20, 'Bounded saved metadata')
    return json.loads(Path(path).read_text('utf8'))


def main():
    start = time.monotonic()
    require(not OUT.exists(), 'Exclusive saved-output sensitivity run')
    p = read(RUN/'enabled_protocol_v1.json')
    w = read(RUN/'actual_run/generation_result_v1.json')
    require(w['failure'] is None and w['absolute_steps']==dict(C=64, E=64), 'Completed old endpoints')
    cases = w['branches']['E']['quality_cases']
    require(len(cases)==16 and [r['index'] for r in cases]==list(range(16)), 'Original full panel, no selection')
    layout = ROOT/'datasets/beat_bvh_layout.py'
    paths = [Path(__file__), RUN/'enabled_protocol_v1.json', RUN/'actual_run/generation_result_v1.json',
             RUN/'actual_run/metrics_v1.json', layout]
    bindings = [file_binding(x) for x in paths]+list(p['stats'].values())+[r['arrays_binding'] for r in cases]
    for b in bindings:
        require(file_binding(b['path'])==b, 'Original bound evidence')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'plan_v1.json', dict(
        status='FROZEN_SAVED_OUTPUT_COORDINATE_SENSITIVITY_NOT_QUALITY_CANDIDATE',
        bindings=bindings, identities=[r['identity'] for r in cases], fps=15,
        endpoints=['E9 reference', 'E64 actual candidate'],
        array_keys_read=['reference_committed', 'candidate_committed'],
        regions=['full', 'interior', 'seam'], seams=[30,40,50],
        body_velocity='Log(R[t].T R[t+1])/dt',
        parent_axis_velocity='Log(R[t+1] R[t].T)/dt = R[t] body_velocity',
        jerk='second forward vector difference of velocity /dt**2; same four-frame support',
        common_axis_limit='joint parent coordinate labels held fixed; not articulated world/FK or Riemannian covariant jerk',
        branch_margin='pi - max adjacent principal angle, no unwrapping or case exclusion',
        report='all cases and pooled RMS, convention disagreement and change-sign sensitivity; no perceptual cutoff',
        quality_gate_unchanged=True, no_motion_export=True, new_models=0, new_fields=0,
        new_AD=0, new_updates=0, new_labels=0, training_authorized=False,
        CPU_seconds=120, RSS_bytes=512<<20, output_bytes=4<<20, queued_actions=[]))
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation

    def check():
        require(time.monotonic()-start < 120 and psutil.Process().memory_info().rss < 512<<20,
                'CPU120s/512MiB bound')

    def vec(m):
        return Rotation.from_matrix(m.reshape(-1,3,3)).as_rotvec().reshape(*m.shape[:-2],3)

    def energy(x):
        return float(np.mean(np.sum(x*x,axis=-1)))

    def derived(r):
        b = vec(np.swapaxes(r[:-1],-1,-2)@r[1:])/DT
        a = vec(r[1:]@np.swapaxes(r[:-1],-1,-2))/DT
        direct = np.einsum('tjab,tjb->tja',r[:-1],b)
        require(np.allclose(a,direct,rtol=2e-12,atol=2e-12), 'Independent left/right log conjugacy')
        jb = np.diff(b,n=2,axis=0)/DT**2
        ja = np.diff(a,n=2,axis=0)/DT**2
        # Compare vectors in common parent axes at the middle velocity start.
        rotated = np.einsum('tjab,tjb->tja',r[1:-2],jb)
        return jb,ja,ja-rotated,float(np.max(np.linalg.norm(b*DT,axis=-1))),float(np.max(np.abs(a-direct)))

    # Scientific controls: fixed-axis motion must agree; noncommuting rotations
    # must expose frame sensitivity; both norms invariant to constant basis change.
    times=np.arange(60)*DT
    fixture=Rotation.from_rotvec(np.stack([.2*np.sin(times),np.zeros(60),np.zeros(60)],axis=-1)).as_matrix()[:,None]
    b,a,d,_,_=derived(fixture)
    require(np.max(np.abs(a-b)) < 1e-9 and np.max(np.abs(d)) < 1e-9, 'Commuting-axis control')
    varying=(Rotation.from_rotvec(np.stack([.6*np.sin(times),np.zeros(60),np.zeros(60)],axis=-1))*
             Rotation.from_rotvec(np.stack([np.zeros(60),.7*np.cos(1.3*times),np.zeros(60)],axis=-1))).as_matrix()[:,None]
    b,a,d,_,_=derived(varying)
    require(energy(d)>1e-4, 'Noncommuting positive sensitivity control')
    q=Rotation.from_rotvec([.2,-.3,.4]).as_matrix()
    for transformed in (q@varying, varying@q):
        bb,aa,_,_,_=derived(transformed)
        require(math.isclose(energy(bb),energy(b),rel_tol=1e-10,abs_tol=1e-10) and
                math.isclose(energy(aa),energy(a),rel_tol=1e-10,abs_tol=1e-10),'Constant basis invariance')
    controls=dict(commuting_axis_agreement=True,noncommuting_frame_difference_RMS=math.sqrt(energy(d)),
                  constant_left_and_right_basis_invariance=True)
    names=ast.literal_eval(next(n.value for n in ast.parse(layout.read_text('utf8')).body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    groups={s:[j for j,n in enumerate(names) if 3*j in p['arm_coordinates'] and n.startswith(prefix)]
            for s,prefix in [('left_arm','L'),('right_arm','R')]}
    require(all(len(v)==4 for v in groups.values()), 'Both complete original arm groups')
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64)
    std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    require(mean.shape==std.shape==(141,), 'Original normalization')
    old=read(RUN/'actual_run/metrics_v1.json')['recipes']['E']
    seam=np.array([any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    masks=dict(full=np.ones(57,dtype=bool),interior=~seam,seam=seam)
    rows=[]; max_parity=0.;max_conjugacy=0.
    for c,m in zip(cases,old):
        check()
        require(c['identity']['clip']==m['clip'] and c['identity']['seed']==m['seed'], 'Original score identity')
        endpoint={}
        with np.load(c['arrays_binding']['path'],allow_pickle=False) as z:
            for label,key,score in [('E9','reference_committed','baseline'),('E64','candidate_committed','candidate')]:
                x=z[key]
                require(x.shape==(1,60,192) and np.isfinite(x).all(), 'Saved actual unique committed frames')
                r=Rotation.from_rotvec((x[0,:,:141].astype(np.float64)*std+mean).reshape(-1,3)).as_matrix().reshape(60,47,3,3)
                jb,ja,delta,_,err=derived(r)
                max_conjugacy=max(max_conjugacy,err)
                side={}
                for s,ids in groups.items():
                    angle=np.linalg.norm(vec(np.swapaxes(r[:-1,ids],-1,-2)@r[1:,ids]),axis=-1)
                    for region,mask in masks.items():
                        eb=energy(jb[mask][:,ids]); ea=energy(ja[mask][:,ids]); ed=energy(delta[mask][:,ids])
                        saved=m[score]['self_motion']['gesture_jerk/'+region+'/'+s]['prediction_energy']
                        parity=abs(eb-saved)/max(abs(saved),1e-30); max_parity=max(max_parity,parity)
                        require(parity<2e-10,'Original statistic reproduced, unchanged gate')
                        require(abs(math.sqrt(ea)-math.sqrt(eb)) <= math.sqrt(ed)+1e-9,'Norm discrepancy bound')
                        side[s+'/'+region]=dict(body_energy=eb,parent_axis_energy=ea,frame_difference_energy=ed,
                            parent_over_body_RMS=math.sqrt(ea/eb),frame_difference_over_body_RMS=math.sqrt(ed/eb),
                            max_adjacent_angle_rad=float(angle.max()),min_pi_margin_rad=float(math.pi-angle.max()))
                endpoint[label]=side
        for k in endpoint['E9']:
            base=endpoint['E9'][k]; cand=endpoint['E64'][k]
            db=math.sqrt(cand['body_energy']/base['body_energy'])-1
            da=math.sqrt(cand['parent_axis_energy']/base['parent_axis_energy'])-1
            rows.append(dict(identity=c['identity'],group_region=k,E9=base,E64=cand,
                             body_change_fraction=db,parent_axis_change_fraction=da,change_sign_agrees=(db*da>0 or db==da==0)))
    summaries={}
    for k in endpoint['E9']:
        rs=[r for r in rows if r['group_region']==k]
        def rms(label,field):return math.sqrt(math.fsum(r[label][field] for r in rs)/len(rs))
        eb,cb,ea,ca=(rms(l,f) for l,f in [('E9','body_energy'),('E64','body_energy'),('E9','parent_axis_energy'),('E64','parent_axis_energy')])
        summaries[k]=dict(cases=16,E9_body_RMS=eb,E64_body_RMS=cb,E9_parent_axis_RMS=ea,E64_parent_axis_RMS=ca,
            body_change_percent=(cb/eb-1)*100,parent_axis_change_percent=(ca/ea-1)*100,
            change_sign_agreement_count=sum(r['change_sign_agrees'] for r in rs),
            parent_over_body_RMS_range={l:[min(r[l]['parent_over_body_RMS'] for r in rs),max(r[l]['parent_over_body_RMS'] for r in rs)] for l in ['E9','E64']},
            max_frame_difference_over_body_RMS=max(r[l]['frame_difference_over_body_RMS'] for r in rs for l in ['E9','E64']),
            min_pi_margin_rad=min(r[l]['min_pi_margin_rad'] for r in rs for l in ['E9','E64']))
    for b in bindings:check();require(file_binding(b['path'])==b,'Original evidence preserved after read')
    require(not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'No model or AD imports')
    bounded_json(OUT/'result_v1.json',dict(status='SAVED_JOINT_FRAME_SENSITIVITY_COMPLETE_NO_QUALITY_PROMOTION',
        controls=controls,original_energy_parity_max_relative_error=max_parity,left_right_log_identity_max_abs_error=max_conjugacy,
        summaries=summaries,rows=rows,new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,
        new_quality_candidate=False,quality_gate_unchanged=True,world_or_covariant_jerk_claim=False,
        training_sufficiency_or_unique_cause_established=False,queued_actions=[],
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
    print(json.dumps(dict(status='COMPLETE',summaries={k:v for k,v in summaries.items() if k.endswith('/interior')},
                          parity=max_parity,CPU_seconds=time.monotonic()-start),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
