"""Original metrics and dedicated 2x2 component comparisons; shared16 labels."""
import math
import os
from pathlib import Path
from utils import c010_branch_intervention_contract_v3 as C
from utils.c010_es_control_evaluation import _metric,_costs,_core
from utils.c010_arm_screen_gate import nested_mean
from utils.c010_es_owned_process import require,file_binding,bounded_json


def factorial(a,b,c,d):
    require(all(type(x) in (int,float) and math.isfinite(x) for x in (a,b,c,d)),'Finite original-metric corners')
    return dict(M00=a,M10=b,M01=c,M11=d,DC_at_AC32=b-a,DC_at_AC544=d-c,AC_at_DC32=c-a,AC_at_DC544=d-b,interaction=math.fsum((d,-b,-c,a)))


def summarize_strength(rows,development):
    indexed={(x['identity']['clip'],x['identity']['seed']):x for x in rows};clips=[x['clip'] for x in development];seeds={x['clip']:x['noise_seeds'] for x in development}
    require(len(rows)==len(indexed)==16 and set(indexed)=={(c,s) for c in clips for s in seeds[c]},'Exactly16 paired strength records per component')
    result={}
    for side in ('left_arm','right_arm'):
        q={key:nested_mean(indexed,clips,seeds,lambda r,key=key:r['arms'][side][key]) for key in ('E9_energy','W32_energy','component_energy','correction_energy','incremental_energy')}
        require(all(math.isfinite(x) and x>=0 for x in q.values()),'Finite pooled physical energies')
        q.update(rho=None if q['E9_energy']==0 else math.sqrt(q['correction_energy']/q['E9_energy']),incremental_rho=None if q['E9_energy']==0 else math.sqrt(q['incremental_energy']/q['E9_energy']),necessary_norm_floor=.05)
        q['meets_necessary_norm_floor']=q['rho'] is not None and q['rho']>=.05;result[side]=q
    return dict(arms=result,both_arms_meet_necessary_floor=all(x['meets_necessary_norm_floor'] for x in result.values()),quality_gate_replaced=False)


def check_metric_identity(p,row,task,origin):
    require(origin in ('synthetic_fixture',C.ORIGIN) and row['origin']==origin and row['schema']=='c010_branch_intervention_metric_row_v1','Dedicated metric identity')
    require(not C.FORBIDDEN_STEP_FIELDS.intersection(row) and row['variant']==task['variant'] and row['case_index']==task['case_index']
        and row['component_identity']==C.component_identity(p,task['variant']) and row['protected_values_equal'] is True
        and {k:row[k] for k in task['identity']}==task['identity'],'Explicit component sources and fixed case, no trained-step alias')


def decide(p,rows,strength_rows,*,origin):
    require(len(rows)==32,'All32 ordered metric records')
    for row,task in zip(rows,p['cases']):check_metric_identity(p,row,task,origin)
    old32={(x['clip'],x['seed']):x for x in C.read(p['saved_W32_metrics_binding']['path'])['cases'] if x['scheme']=='fresh_symmetric_whitened'}
    old544={(x['clip'],x['seed']):x for x in C.read(p['saved_W544_metrics_binding']['path'])['cases']}
    clips=[x['clip'] for x in p['data']['development']];seeds={x['clip']:x['noise_seeds'] for x in p['data']['development']};result={}
    for name in C.VARIANTS:
        selected=[x for x in rows if x['variant']==name];require(len(selected)==16 and [x['case_index'] for x in selected]==list(range(16)),'Fixed16 order per component')
        own={};inc={}
        for x in selected:
            key=x['clip'],x['seed'];a,b=old32[key],old544[key]
            _metric(x['baseline'],'E9');_metric(x['candidate'],'component')
            require(x['baseline']==a['baseline']==b['baseline'],'Original E9 metric parity')
            for field in ('target_sha256','conditions_sha256','noise_sha256'):
                require(x['candidate'][field]==x['baseline'][field]==a['candidate'][field]==b['candidate'][field],'Same original paired metric support')
            require(all(x['candidate']['self_motion'][k]['target_energy']==a['candidate']['self_motion'][k]['target_energy']==b['candidate']['self_motion'][k]['target_energy'] for k in x['candidate']['self_motion']),'Exact shared target energies')
            own[key]=x;inc[key]=dict(baseline=a['candidate'],candidate=x['candidate'],protected_values_equal=True)
        costs,diffs=_costs(own,'baseline','candidate');core=_core(own,clips,seeds);ic,idi=_costs(inc,'baseline','candidate');ix=_core(inc,clips,seeds)
        gate='REGRESSION_STOP' if costs else 'DEVELOPMENT_SCREEN_PASS_ONLY' if all(x['passed'] for x in core) else 'NO_MEANINGFUL_JOINT_GAIN_STOP'
        dominates=not ic and all(x['no_worse'] for x in ix) and any(x['delta']<0 for x in ix)
        strength=summarize_strength(strength_rows[name],p['data']['development'])
        support=gate=='DEVELOPMENT_SCREEN_PASS_ONLY' and dominates and strength['both_arms_meet_necessary_floor']
        result[name]=dict(numerical_gate=gate,core=core,regressions=costs,all_cost_differences=diffs,
            versus_W32=dict(dominates=dominates,core=ix,regressions=ic,all_cost_differences=idi),strength=strength,
            decision='SYNTHETIC_NO_ADMISSION' if origin=='synthetic_fixture' else 'DIAGNOSTIC_JOINT_SUPPORT_ONLY' if support else 'COMPONENT_JOINT_SUPPORT_STOP')
    # Existing W544-vs-W32 scalar records contain exact 00/11 values.
    old=C.read(p['saved_W544_decision_binding']['path'])['versus_W32'];interactions=[];local=[]
    for i,x in enumerate(old['core']):
        b=result[C.VARIANTS[0]]['core'][i];c=result[C.VARIANTS[1]]['core'][i]
        require(x['metric']==b['metric']==c['metric'],'Same original core metric order')
        interactions.append(dict(metric=x['metric'],**factorial(x['baseline'],b['candidate'],c['candidate'],x['candidate'])))
    key=lambda x:(x['clip'],x['seed'],x['metric'])
    a={key(x):x for x in old['all_cost_differences']};bs={key(x):x for x in result[C.VARIANTS[0]]['all_cost_differences']};cs={key(x):x for x in result[C.VARIANTS[1]]['all_cost_differences']}
    require(set(a)==set(bs)==set(cs),'Same full local metric set in all four corners')
    for k,x in a.items():local.append(dict(clip=k[0],seed=k[1],metric=k[2],**factorial(x['baseline'],bs[k]['candidate'],cs[k]['candidate'],x['candidate'])))
    return dict(schema='c010_branch_intervention_decision_v1',origin=origin,status='SYNTHETIC_NO_ACTUAL_INTERVENTION' if origin=='synthetic_fixture' else 'FULL32_COMPONENT_INTERVENTION_COMPARISON_COMPLETE',
        variants=result,core_interactions=interactions,local_interactions=local,interaction_threshold=None,
        decision='SYNTHETIC_NO_ADMISSION' if origin=='synthetic_fixture' else 'COMPONENT_INTERVENTION_DIAGNOSTIC_COMPLETE_NOT_TRAINING_ADMISSION',
        default_promotion=False,independent_confirmation=False,naturalness='NOT_MEASURED',automatic_training_extension=False,queued_actions=[])


def strength_case(p,task,arrays,np,physical):
    old=p['historical_cases'][task['case_index']]['W'];require(file_binding(old['arrays_binding']['path'])==old['arrays_binding'],'Exact saved W32 raw')
    with np.load(old['arrays_binding']['path'],allow_pickle=False) as z:
        ref=arrays['reference_committed'][0];candidate=arrays['candidate_committed'][0];previous=z['candidate_committed'][0].copy();require(np.array_equal(ref,z['reference_committed'][0]),'Exact cached E9 raw parity')
    arm=p['historical_arm_coordinates'];other=[j for j in range(192) if j not in arm]
    require(all(x.shape==(60,192) and np.isfinite(x).all() and np.array_equal(x[:,other],ref[:,other]) for x in (candidate,previous)),'Original shape/protected values against oldW32')
    ids=[j//3 for j in arm[::3]];mask=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    jerk=[physical(x)[mask][:,ids] for x in (ref,previous,candidate)]
    import ast
    tree=ast.parse((C.ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8'));names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    energy=lambda x:float(np.mean(np.sum(x*x,axis=-1)));arms={}
    for side,prefix in (('left_arm','L'),('right_arm','R')):
        select=[k for k,j in enumerate(ids) if names[j].startswith(prefix)];require(len(select)==4,'Canonical arm joints');a,b,c=(x[:,select] for x in jerk)
        arms[side]=dict(E9_energy=energy(a),W32_energy=energy(b),component_energy=energy(c),correction_energy=energy(c-a),incremental_energy=energy(c-b))
    return dict(identity=task['identity'],arms=arms)


def score_body(p,token,root,index,check,*,origin,load_label,measure,read_arrays,strength_measure,np):
    require(origin in ('synthetic_fixture',C.ORIGIN),'Explicit scoring origin');rows={v:[] for v in C.VARIANTS};strength={v:[] for v in C.VARIANTS};reads=attempts=0;failure=None
    try:
        require(len(index['cases'])==32,'Complete raw32 index')
        for i in range(16):
            check();tasks=[p['cases'][i],p['cases'][16+i]];captures=[index['cases'][i],index['cases'][16+i]]
            require(tasks[0]['identity']==tasks[1]['identity'] and all(m['identity']==t['identity'] for m,t in zip(captures,tasks)),'Two components share this one label identity')
            attempts+=1;require(attempts<=16,'No repeated or extra label request');label=load_label(tasks[0]['identity']);reads+=1
            bounded_json(root/f'label_read_{reads:02d}.json',dict(origin=origin,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],ordinal=reads,identity=tasks[0]['identity']))
            for task,m in zip(tasks,captures):
                check();arrays=read_arrays(m['arrays_binding']['path'],np);s=strength_measure(p,task,arrays,np);metrics=measure(m,arrays,label)
                for side,x in s['arms'].items():
                    for name,key in (('baseline','E9_energy'),('candidate','component_energy')):
                        a=metrics[name]['self_motion']['gesture_jerk/interior/'+side]['prediction_energy'];b=x[key];require(abs(a-b)<=1e-7+1e-9*abs(a),'Same original physical jerk and strength')
                strength[task['variant']].append(s)
                rows[task['variant']].append(dict(schema='c010_branch_intervention_metric_row_v1',origin=origin,variant=task['variant'],case_index=i,
                    component_identity=C.component_identity(p,task['variant']),**task['identity'],protected_values_equal=True,**metrics))
        ordered=[x for v in C.VARIANTS for x in rows[v]];require(len(ordered)==32 and reads==16,'All32 metrics after16 unique label reads')
        decision=decide(p,ordered,strength,origin=origin);decision.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'])
        bounded_json(root/'paired_metrics_v1.json',dict(schema='c010_branch_intervention_metrics_v1',origin=origin,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],cases=ordered,unique_opened_label_reads=16,actual_model_calls=0,AD=0,updates=0))
        bounded_json(root/'strength_v1.json',dict(origin=origin,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],variants=strength))
        bounded_json(root/'quality_decision_v1.json',decision);check()
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        bounded_json(root/'scorer_status_v1.json',dict(origin=origin,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=failure,development_label_read_attempts=attempts,completed_label_payload_reads=reads,
            development_label_payload_reads=reads if attempts==reads else None,completed_metric_cases=sum(len(x) for x in rows.values()),queued_actions=[]))


def score(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1';C.admit(p,token['launch_scope']);index,_=C.label_barrier(p,token,root);C.sources(p)
    import numpy as np
    from scipy.spatial.transform import Rotation
    from assets.analyze_c010_C32_residual_transfer_v1 import old_math
    from utils.c010_arm_zero_update_pipeline import _read_capture_arrays
    from utils.c010_branch_intervention_capture_v3 import measure_capture
    from utils.c010_es_bound_inputs import BoundInputs
    inputs=BoundInputs(p,check_budget=check,read_receipt=lambda r:None)
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64);std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01);functions=old_math(np,Rotation)
    require(mean.shape==std.shape==(141,) and np.isfinite(mean).all() and np.isfinite(std).all(),'Original effective physical scales')
    def physical(x):return np.diff(functions['velocity'](functions['axis_angle_rotations'](x[:,:141].astype(np.float64),mean,std))*math.pi/180*15,n=2,axis=0)*15**2
    score_body(p,token,root,index,check,origin=C.ORIGIN,load_label=inputs.development_label,measure=measure_capture,read_arrays=_read_capture_arrays,
        strength_measure=lambda p,t,a,np:strength_case(p,t,a,np,physical),np=np)


def finalize(p,token,root):
    root=Path(root);C.admit(p,token['launch_scope']);C.sources(p)
    life=C.read(root/'lifecycle_v1.json');status=C.read(root/'scorer_status_v1.json');metrics=C.read(root/'paired_metrics_v1.json');saved=C.read(root/'quality_decision_v1.json');strength=C.read(root/'strength_v1.json')
    require(all(x.get('origin')==C.ORIGIN for x in (status,metrics,saved,strength)),'No synthetic or old544 scoring admission');C.label_barrier(p,token,root)
    for x in (life,status,metrics,saved,strength):require(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'],'Common actual intervention identity')
    require(life['failure'] is None and life['resources_closed'] and life['remaining_job_PIDs']==[] and life['completed_cases']==32
        and life['completed_fields']==life['attempted_fields_exact']==51200,'Complete native32 owner')
    require(status['failure'] is None and status['development_label_read_attempts']==status['completed_label_payload_reads']==status['development_label_payload_reads']==16
        and status['completed_metric_cases']==32 and metrics['unique_opened_label_reads']==16 and metrics['AD']==metrics['updates']==0,'Complete shared-label scorer')
    exit=C.read(root/'scorer_owner_receipt_v1.json');release=C.read(root/'scorer_release_v1.json')
    require(exit['failure'] is None and exit['return_code']==0 and exit['kernel_job_remaining']==[] and not C.Identity(**exit['child']).alive()
        and release==dict(nonce=token['nonce'],stage='scorer',child=exit['child'],owner=token['owner']),'Normal CPU scorer native exit')
    expected=decide(p,metrics['cases'],strength['variants'],origin=C.ORIGIN);expected.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce']);require(saved==expected,'Original decisions and four-corner arithmetic recomputed')
    for i,task in enumerate(p['cases'][:16],1):require(C.read(root/f'label_read_{i:02d}.json')==dict(origin=C.ORIGIN,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],ordinal=i,identity=task['identity']),'Unique ordered shared label receipts')
    return dict(schema='c010_branch_intervention_completion_v1',status='FIXED32_ZERO_UPDATE_COMPONENT_INTERVENTION_COMPLETE',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],fields=51200,AD=0,updates=0,
        resources_closed=True,decision=saved['decision'],variant_decisions={v:saved['variants'][v]['decision'] for v in C.VARIANTS},default_promotion=False,independent_confirmation=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','capture_index_v1.json','case_exit_index_v1.json','paired_metrics_v1.json','quality_decision_v1.json','strength_v1.json','scorer_status_v1.json','lifecycle_v1.json')])
