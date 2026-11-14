"""Original fixed scoring, separately attributed old C and fresh E worker."""
import math
from pathlib import Path
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity
from utils import c010_ce64_e59_resume_v1 as R
from utils.c010_ce64_score_v2 import verify_capture


def audit_family(p,root,family,w,check):
    from utils import c010_ce64_score_v2 as native
    if family=='C':return native.audit_family(p,root,family,w,check)
    import ast
    source=(R.ROOT/'utils/c010_ce64_score_v2.py').read_text('utf8')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='audit_family')
    original=ast.get_source_segment(source,node); adapted=original
    changes=[('list(range(32,65))','list(range(59,65))'),('list(range(33,65))','list(range(60,65))'),
        ('if step==32:','if step==59:'),('[step-33]','[step-60]'),
        ('snapshots=33,gradient_traces=32','snapshots=6,gradient_traces=5'),
        ('OWN32_TO64_ADAM_NUMERIC_READBACK_PASS_NOT_QUALITY','OWN59_TO64_ADAM_NUMERIC_READBACK_PASS_NOT_QUALITY')]
    for old,new in changes:
        require(adapted.count(old)==1,'Only named suffix reader schedule/report edits'); adapted=adapted.replace(old,new)
    restored=adapted
    for old,new in reversed(changes):restored=restored.replace(new,old)
    require(restored==original,'Unchanged native Adam equations and tolerances')
    ns=dict(native.__dict__);exec(compile(adapted,'<native_Adam_E59_suffix_reader>','exec'),ns)
    return ns['audit_family'](p,root,family,w,check)


def score(p,token,root,check):
    import os
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    R.sources(p)
    root=Path(root);worker=R.read(root/'generation_result_v1.json');receipt=R.read(root/'worker_owner_receipt_v1.json')
    require(receipt['return_code']==0 and receipt['failure'] is None and not receipt['kernel_job_remaining'] and not Identity(**receipt['child']).alive(),'Whole paired worker exited before any development labels')
    require(worker['failure'] is None and (worker['fields'],worker['AD_completed'],worker['updates'])==(62432,5,5)
        and worker['pending_AD'] is worker['pending_update'] is None and worker['absolute_steps']==dict(C=64,E=64) and worker['development_label_reads']==0,'Complete shared continuation counters')
    require(worker['protocol_sha256']==R.digest(p) and worker['attempt_nonce']==token['nonce'],'Exact attempt')
    carried=R.verify_carried_C(p)
    require(worker['schema']=='c010_CE64_E59_suffix_worker_v1' and worker['origin']=='prospective_E59_suffix_with_readonly_old_C_and_E_prefix'
        and worker['branches']['C']==carried and worker['carried_C_branch_binding']==p['carried_C']['branch_binding']
        and worker['E_parent_restore_calls']==1 and worker['new_worker_identity']==receipt['child']
        and worker['attempt_nonce']!=p['carried_C']['original_attempt_nonce']
        and worker['combined_completed_work']==p['combined_completed_target']
        and worker['prior_completed_work']==dict(fields=51488,AD=32,updates=32,attempt_nonce=p['carried_C']['original_attempt_nonce']),
        'Separate old C origin and exactly one fresh new E worker; no relabeled combined counters')
    require(worker['prior_E_prefix']==dict(confirmed_fields=129600,AD=27,updates=27,
        attempt_nonce=p['carried_E']['attempt_nonce'],audit_binding=p['carried_E']['audit_binding'],
        extra_interrupted_fields='UNKNOWN_NOT_INFERRED')
        and len({token['nonce'],p['carried_E']['attempt_nonce'],p['carried_C']['original_attempt_nonce']})==3,
        'Three separately attributed attempts; no fabricated complete E worker')
    import numpy as np
    import torch
    from utils.c010_arm_zero_update_pipeline import _read_capture_arrays
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_es_control_evaluation import _core,_costs
    from utils.c010_conditional_endpoint_pair import physical_arm_rotations
    from utils.c010_conditional_energy_score import conditional_energy_score,ConditionalPairDeclaration
    from scipy.spatial.transform import Rotation
    from assets.analyze_c010_C32_residual_transfer_v1 import old_math
    audits={family:audit_family(p,Path(p['carried_C']['root']) if family=='C' else root/'E',family,worker['branches'][family],check) for family in ('C','E')}
    # Entire32-capture barrier before the first development label.
    accepted={};references={};array_bindings=[];protections={}
    old_metrics={f:R.read(p['old_metrics'][f]['path'])['cases'] for f in ('C','E')}
    for family in ('C','E'):
        cases=worker['branches'][family]['quality_cases'];require(len(cases)==16 and [m['identity'] for m in cases]==[t['identity'] for t in p['cases']],'All fixed16 and order')
        require(worker['branches'][family]['ES_training_label_reads']==(8 if family=='C' else 9),'Exact training ES label returns')
        for i,m in enumerate(cases):
            check();require(m['family']==family and m['endpoint_update']==64 and m['head_sha256']==worker['branches'][family]['snapshots'][-1]['head_sha256'],'Unique final64 lineage')
            for k in ('arrays_binding','component_manifest_binding'):require(file_binding(m[k]['path'])==m[k],'Immutable capture artifact')
            a,raw,protection=verify_capture(m,p['C32_cases' if family=='C' else 'E32_cases'][i],old_metrics[family][i],np,check)
            protections[family,i]=protection
            require(raw['status']=='COMPLETE_ZERO_UPDATE_CAPTURE' and raw['identity']==m['identity'] and raw['residual_sha256']==m['head_sha256'],'Exact original capture and final64 head')
            old=p['C32_cases' if family=='C' else 'E32_cases'][i]
            require(file_binding(old['arrays_binding']['path'])==old['arrays_binding'],'Original32 raw input')
            with np.load(old['arrays_binding']['path'],allow_pickle=False) as prior:
                require(a['reference_committed'].dtype==prior['reference_committed'].dtype and a['reference_committed'].tobytes()==prior['reference_committed'].tobytes(),'Original E9 reference bytes unchanged')
            accepted[family,i]=a;references[family,i]=raw;array_bindings.append(m['arrays_binding'])
            if family=='E':
                other=references['C',i]
                require(raw['conditions_sha256']==other['conditions_sha256'] and raw['noise_sha256']==other['noise_sha256'],'Matched family condition and noise')
                require(a['reference_committed'].tobytes()==accepted['C',i]['reference_committed'].tobytes(),'Matched family original reference')
    bounded_json(root/'all32_prelabel_barrier_v1.json',dict(status='ALL32_RAW_AND_ADAM_PRELABEL_PASS',development_label_reads=0,arrays=array_bindings,audits=audits,protection=[dict(family=f,index=i,**v) for (f,i),v in protections.items()]))
    reader=BoundInputs(p,check_budget=check,read_receipt=lambda r:None);metrics={};scores={};strength_rows={}
    math_functions=old_math(np,Rotation)
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64);std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    def jerk(x):return np.diff(math_functions['velocity'](math_functions['axis_angle_rotations'](x[:,:141].astype(np.float64),mean,std))*math.pi/180*15,n=2,axis=0)*15**2
    ids=[j//3 for j in p['arm_coordinates'][::3]]
    layout=__import__('ast').parse((R.ROOT/'datasets/beat_bvh_layout.py').read_text('utf8'))
    names=__import__('ast').literal_eval(next(n.value for n in layout.body if isinstance(n,__import__('ast').Assign) and any(isinstance(t,__import__('ast').Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    mask=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    paired_targets={}
    for family in ('C','E'):
        rows=[];strength=[]
        for i,t in enumerate(p['cases']):
            check();a=accepted[family,i];raw=references[family,i];label=reader.development_label(t['identity'])
            bounded_json(root/('label_'+family+'_'+str(i)+'.json'),dict(identity=t['identity'],ordinal=reader.payload_reads,role='post_worker_development_quality'))
            stats={k:np.asarray(v) for k,v in label['statistics'].items()};target=np.asarray(label['target'])
            baseline=produce(a['reference_committed'][0].astype(np.float64),target,stats,label['source'],conditions_sha256=raw['conditions_sha256'],noise_sha256=raw['noise_sha256'])
            candidate=produce(a['candidate_committed'][0].astype(np.float64),target,stats,label['source'],conditions_sha256=raw['conditions_sha256'],noise_sha256=raw['noise_sha256'])
            require(baseline==old_metrics[family][i]['baseline'],'Full original E9 score parity')
            rows.append(dict(**t['identity'],baseline=baseline,candidate=candidate,protected_values_equal=protections[family,i]['protected_values_equal'],endpoint_update=64))
            j0,j1=jerk(a['reference_committed'][0]),jerk(a['candidate_committed'][0]);sides={}
            for side,prefix in [('left_arm','L'),('right_arm','R')]:
                jj=[j for j in ids if names[j].startswith(prefix)];r=j0[mask][:,jj];d=(j1-j0)[mask][:,jj]
                sides[side]=dict(reference_energy=float(np.mean(np.sum(r*r,axis=-1))),correction_energy=float(np.mean(np.sum(d*d,axis=-1))))
            strength.append(dict(identity=t['identity'],arms=sides))
            key=t['identity']['clip']
            if t['identity']['seed']==1234:paired_targets[family,key]=target.copy()
            else:
                first=i-1;require(p['cases'][first]['identity']['clip']==key and p['cases'][first]['identity']['seed']==1234,'Adjacent original paired seeds')
                xs=[accepted[family,j]['candidate_committed'].astype(np.float64) for j in (first,i)]
                require(np.array_equal(paired_targets[family,key],target),'Same paired target')
                ts=[physical_arm_rotations(torch.from_numpy(x),stats['aa_mean'],stats['aa_std']) for x in (*xs,target[None].astype(np.float64))]
                terms=conditional_energy_score(*ts,declaration=ConditionalPairDeclaration((key,)*3,('1234','4321')),differentiable=False)
                scores[family,key]={n:float(getattr(terms,n)) for n in ('score','attraction','repulsion')}
        metrics[family]=rows;strength_rows[family]=strength
    require(reader.payload_reads==32 and not torch.cuda.is_initialized(),'Exactly32 final development label parses, CPU only')
    clips=[r['clip'] for r in p['data']['development']];seeds={r['clip']:r['noise_seeds'] for r in p['data']['development']};decisions={}
    for family in ('C','E'):
        indexed={(r['clip'],r['seed']):r for r in metrics[family]};previous={(r['clip'],r['seed']):r for r in old_metrics[family]}
        own32={k:dict(baseline=previous[k]['candidate'],candidate=v['candidate'],protected_values_equal=True) for k,v in indexed.items()}
        reg,diff=_costs(indexed,'baseline','candidate');core=_core(indexed,clips,seeds);r32,d32=_costs(own32,'baseline','candidate');c32=_core(own32,clips,seeds)
        sides={}
        for side in ('left_arm','right_arm'):
            ref=math.fsum(x['arms'][side]['reference_energy'] for x in strength_rows[family])/16
            correction=math.fsum(x['arms'][side]['correction_energy'] for x in strength_rows[family])/16
            rho=None if ref==0 else math.sqrt(correction/ref)
            sides[side]=dict(rho=rho,necessary_norm_floor=.05,meets_floor=rho is not None and rho>=.05)
        decisions[family]=dict(core=core,regressions=reg,all_cost_differences=diff,versus_own32=dict(core=c32,regressions=r32,all_cost_differences=d32),strength=sides,
            gate='DEVELOPMENT_SCREEN_PASS_ONLY' if not reg and all(x['passed'] for x in core) else 'JOINT_QUALITY_STOP',
            interpretation='WEAK_EFFECT_INCONCLUSIVE' if not all(s['meets_floor'] for s in sides.values()) else 'FINITE_RESULT_NOT_CONVERGENCE')
    cindex={(r['clip'],r['seed']):r for r in metrics['C']};eindex={(r['clip'],r['seed']):r for r in metrics['E']}
    paired={k:dict(baseline=cindex[k]['candidate'],candidate=eindex[k]['candidate'],protected_values_equal=True) for k in cindex}
    reg,diff=_costs(paired,'baseline','candidate');core=_core(paired,clips,seeds)
    result=dict(status='THREE_ATTEMPTS_C64_E64_QUALITY_COMPLETE_NOT_INDEPENDENT_CONFIRMATION',
        work_origin='verified_C64_plus_verified_E32_to59_prefix_plus_new_E59_to64',new_training_fields=62432,new_training_updates=5,
        prior_E_confirmed_fields=129600,prior_E_updates=27,extra_interrupted_fields='UNKNOWN_NOT_INFERRED',
        prior_E_audit_binding=p['carried_E']['audit_binding'],
        prior_C_fields=51488,prior_C_updates=32,carried_C_branch_binding=p['carried_C']['branch_binding'],recipes=decisions,
        E64_vs_C64=dict(core=core,regressions=reg,all_cost_differences=diff),
        finite_E_incremental_support=decisions['E']['gate']=='DEVELOPMENT_SCREEN_PASS_ONLY' and not reg and all(x['no_worse'] for x in core) and any(x['improves_five_percent'] for x in core),
        AD=0,updates=0,development_label_reads=32,default_promotion=False,training_sufficiency_established=False,queued_actions=[])
    bounded_json(root/'metrics_v1.json',dict(recipes=metrics))
    bounded_json(root/'strength_and_ES_v1.json',dict(strength=strength_rows,development_pair_ES=[dict(family=f,clip=c,values=v) for (f,c),v in scores.items()]))
    bounded_json(root/'CPU_readback_v1.json',dict(audits=audits,prior_E_audit_binding=p['carried_E']['audit_binding'],carried_C_branch_binding=p['carried_C']['branch_binding'],new_training_fields=62432,new_training_updates=5,development_label_reads=32,protocol_sha256=R.digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'generation_result_v1.json')))
    bounded_json(root/'quality_result_v1.json',result);return result
