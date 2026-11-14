"""Original physical quality plus a separate necessary-effect diagnostic."""
import math
import os
from pathlib import Path
from utils import c010_W544_quality_contract_v1 as C
from utils.c010_W544_quality_identity_v1 import evaluate
from utils.c010_es_owned_process import bounded_json,file_binding,require


def strength_case(p,i,arrays,np,physical):
    old=p['historical_cases'][i]['W'];require(file_binding(old['arrays_binding']['path'])==old['arrays_binding'],'SavedW32 raw bytes')
    with np.load(old['arrays_binding']['path'],allow_pickle=False) as z:
        ref=arrays['reference_committed'][0];new=arrays['candidate_committed'][0];previous=z['candidate_committed'][0].copy()
        require(ref.shape==new.shape==previous.shape==(60,192) and np.array_equal(ref,z['reference_committed'][0]),'Exact saved E9 raw parity')
    require(all(np.isfinite(x).all() for x in (ref,new,previous)),'Finite physical strength inputs')
    arm=p['historical_arm_coordinates'];other=[j for j in range(192) if j not in arm]
    require(np.array_equal(ref[:,other],new[:,other]) and np.array_equal(ref[:,other],previous[:,other]),'Protected output also holds against savedW32')
    ids=[j//3 for j in arm[::3]];mask=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    jerk={name:physical(x)[mask][:,ids] for name,x in (('E9',ref),('W32',previous),('W544',new))}
    # Existing canonical arm order is obtained from the layout, never half split.
    import ast
    tree=ast.parse((C.ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8'))
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    def energy(x):return float(np.mean(np.sum(x*x,axis=-1)))
    result={}
    for side,prefix in (('left_arm','L'),('right_arm','R')):
        select=[j for j,k in enumerate(ids) if names[k].startswith(prefix)];require(len(select)==4,'Canonical four joints per arm')
        a,b,c=(jerk[n][:,select] for n in ('E9','W32','W544'))
        result[side]=dict(E9_energy=energy(a),W32_energy=energy(b),W544_energy=energy(c),correction_energy=energy(c-a),incremental_energy=energy(c-b))
    return dict(identity=p['cases'][i]['identity'],arms=result)


def summarize_strength(rows,development):
    from utils.c010_arm_screen_gate import nested_mean
    indexed={(r['identity']['clip'],r['identity']['seed']):r for r in rows}
    clips=[r['clip'] for r in development];seeds={r['clip']:r['noise_seeds'] for r in development}
    require(len(rows)==len(indexed)==16 and set(indexed)=={(c,s) for c in clips for s in seeds[c]},'All16 source/seed weighted strength cases')
    result={}
    for side in ('left_arm','right_arm'):
        pooled={k:nested_mean(indexed,clips,seeds,lambda row,k=k:row['arms'][side][k]) for k in ('E9_energy','W32_energy','W544_energy','correction_energy','incremental_energy')}
        require(all(math.isfinite(x) and x>=0 for x in pooled.values()),'Finite nonnegative pooled energies')
        denominator=pooled['E9_energy'];rho=None if denominator==0 else math.sqrt(pooled['correction_energy']/denominator)
        pooled.update(rho=rho,incremental_rho=None if denominator==0 else math.sqrt(pooled['incremental_energy']/denominator),necessary_norm_floor=.05,
            meets_necessary_norm_floor=rho is not None and rho>=.05)
        result[side]=pooled
    return dict(arms=result,both_arms_meet_necessary_floor=all(x['meets_necessary_norm_floor'] for x in result.values()),
        zero_reference_policy='UNDEFINED_NOT_STRONG',quality_gate_replaced=False,objective_mismatch_proven=False)


def decide(p,rows,strength,*,origin):
    old=C.read(p['saved_W32_metrics_binding']['path']);W32={(r['clip'],r['seed']):r for r in old['cases'] if r['scheme']==C.W}
    c32={(r['clip'],r['seed']):r for r in C.read(p['cached_C32_metrics_binding']['path'])['cases']}
    require(len(rows)==16,'Exact support')
    for row,task in zip(rows,p['cases']):require({k:row[k] for k in task['identity']}==task['identity'],'Exact speaker/windows/seed, fixed order')
    out=evaluate(rows,p['data']['development'],W32,c32,origin=origin)
    support=out['numerical_gate']=='DEVELOPMENT_SCREEN_PASS_ONLY' and out['versus_W32']['dominates']
    out.update(status='SYNTHETIC_RULE_AND_STRENGTH_FIXTURE_ONLY' if origin=='synthetic_fixture' else 'COMPLETE_W544_OPENED_DEVELOPMENT_COMPARISON',
        decision='SYNTHETIC_NO_QUALITY_ADMISSION' if origin=='synthetic_fixture' else 'W544_DEVELOPMENT_SUPPORT_ONLY' if support else 'NO_W544_MATCHED_JOINT_SUPPORT_STOP',
        strength=strength,interpretation='JOINT_DEVELOPMENT_SUPPORT_ONLY' if support else 'WEAK_EFFECT_FAILURE_INCONCLUSIVE' if not strength['both_arms_meet_necessary_floor'] else 'EFFECT_PRESENT_BUT_JOINT_QUALITY_FAILURE_NOT_GLOBAL_TARGET_PROOF',
        producer_authenticated=False,optimizer_updates_during_evaluation=0,automatic_training_extension=False)
    return out


def score_body(p,token,root,index,check,*,origin,load_label,measure,read_arrays,physical,np):
    """Shared body; fixtures use injected synthetic labels/metrics, never real GT."""
    require(origin in ('synthetic_fixture','prospective_quality'),'Explicit score origin')
    rows=[];strength_rows=[];reads=0;attempts=0;failure=None
    try:
        for i,m in enumerate(index['cases']):
            check();arrays=read_arrays(m['arrays_binding']['path'],np);s=strength_case(p,i,arrays,np,physical);strength_rows.append(s)
            attempts+=1;require(attempts<=16,'Unique opened label request cap');label=load_label(m['identity']);reads+=1
            bounded_json(root/f'label_read_{reads:02d}.json',dict(origin=origin,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],ordinal=reads,identity=m['identity']))
            metrics=measure(m,arrays,label)
            for side,x in s['arms'].items():
                for name,key in (('baseline','E9_energy'),('candidate','W544_energy')):
                    a=metrics[name]['self_motion']['gesture_jerk/interior/'+side]['prediction_energy'];b=x[key]
                    require(abs(a-b)<=1e-7+1e-9*abs(a),'Original physical jerk/strength parity')
            rows.append(dict(schema='c010_W544_quality_row_v1',origin=origin,**m['identity'],endpoint_absolute_step=544,restored_absolute_step=32,
                updates_since_resume=512,protected_values_equal=True,**metrics))
        require(len(rows)==reads==16,'All16 measurements and unique opened labels')
        strength=summarize_strength(strength_rows,p['data']['development']);decision=decide(p,rows,strength,origin=origin)
        decision.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'])
        bounded_json(root/'paired_metrics_v1.json',dict(schema='c010_W544_quality_metrics_v1',origin=origin,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],cases=rows,
            unique_opened_label_reads=reads,actual_model_calls=0,AD=0,updates=0))
        bounded_json(root/'strength_v1.json',dict(origin=origin,cases=strength_rows,summary=strength,protocol_sha256=C.digest(p),attempt_nonce=token['nonce']))
        bounded_json(root/'quality_decision_v1.json',decision);check()
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        bounded_json(root/'scorer_status_v1.json',dict(origin=origin,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=failure,
            development_label_read_attempts=attempts,completed_label_payload_reads=reads,development_label_payload_reads=reads if attempts==reads else None,queued_actions=[]))


def score(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    C.admit(p,token['launch_scope']);index,_=C.label_barrier(p,token,root);C.sources(p)
    # Barrier completes before constructing any label reader or reading raw payload.
    import numpy as np
    from scipy.spatial.transform import Rotation
    from assets.analyze_c010_C32_residual_transfer_v1 import old_math
    from utils.c010_arm_zero_update_pipeline import _read_capture_arrays
    from utils.c010_W544_quality_capture_v1 import measure_capture
    from utils.c010_es_bound_inputs import BoundInputs
    inputs=BoundInputs(p,check_budget=check,read_receipt=lambda r:None)
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64);std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    require(mean.shape==std.shape==(141,) and np.isfinite(mean).all() and np.isfinite(std).all(),'Original normalization')
    functions=old_math(np,Rotation)
    def physical(x):
        rotations=functions['axis_angle_rotations'](x[:,:141].astype(np.float64),mean,std)
        return np.diff(functions['velocity'](rotations)*math.pi/180*15,n=2,axis=0)*15**2
    score_body(p,token,root,index,check,origin='prospective_quality',load_label=inputs.development_label,measure=measure_capture,
        read_arrays=_read_capture_arrays,physical=physical,np=np)


def finalize(p,token,root):
    root=Path(root);C.admit(p,token['launch_scope']);C.sources(p);C.label_barrier(p,token,root)
    life=C.read(root/'lifecycle_v1.json');status=C.read(root/'scorer_status_v1.json');metrics=C.read(root/'paired_metrics_v1.json');saved=C.read(root/'quality_decision_v1.json');strength=C.read(root/'strength_v1.json')
    for obj in (life,status,metrics,saved,strength):require(obj['protocol_sha256']==C.digest(p) and obj['attempt_nonce']==token['nonce'],'Common actual evaluation provenance')
    require(life['failure'] is None and life['resources_closed'] is True and not life['remaining_job_PIDs'] and life['completed_cases']==16
        and life['completed_fields']==25600 and life['attempted_fields_exact']==25600,'Complete closed owner')
    require(all(x['origin']=='prospective_quality' for x in (status,metrics,saved,strength)) and status['failure'] is None
        and status['development_label_read_attempts']==status['completed_label_payload_reads']==status['development_label_payload_reads']==16
        and metrics['unique_opened_label_reads']==16 and metrics['AD']==metrics['updates']==0,'Actual complete scorer, never synthetic')
    receipt=C.read(root/'scorer_owner_receipt_v1.json');release=C.read(root/'scorer_release_v1.json')
    require(receipt['failure'] is None and receipt['return_code']==0 and not receipt['kernel_job_remaining'] and not C.Identity(**receipt['child']).alive()
        and release==dict(nonce=token['nonce'],stage='scorer',child=receipt['child'],owner=token['owner']),'Owned CPU scorer normally exited')
    summary=summarize_strength(strength['cases'],p['data']['development']);require(summary==strength['summary'],'Independent pooled strength')
    expected=decide(p,metrics['cases'],summary,origin='prospective_quality');expected.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'])
    require(saved==expected,'Deterministic ordered original quality and incremental gate recomputed')
    for i,task in enumerate(p['cases'],1):
        require(C.read(root/f'label_read_{i:02d}.json')==dict(origin='prospective_quality',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],ordinal=i,identity=task['identity']),'Unique ordered label receipts')
    return dict(schema='c010_W544_quality_completion_v1',status='W544_FIXED16_ZERO_UPDATE_QUALITY_COMPLETE',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
        fields=25600,AD=0,updates=0,resources_closed=True,decision=saved['decision'],default_promotion=False,independent_confirmation=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','capture_index_v1.json','case_exit_index_v1.json','paired_metrics_v1.json','quality_decision_v1.json','strength_v1.json','scorer_status_v1.json','lifecycle_v1.json')])
