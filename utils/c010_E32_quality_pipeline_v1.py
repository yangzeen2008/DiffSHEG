"""Original fixed16 physical scoring for a separately admitted E32 endpoint."""
from pathlib import Path
import ast
import math
import os
import time

from utils import c010_E32_quality_contract_v1 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require


def generate(p,token,root,check):
    import psutil
    require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'] and psutil.disk_usage(str(root)).free>=p['limits']['minimum_free_output_disk_bytes'],'Quality host/disk floors')
    import torch
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Quality GPU floor')
    torch.cuda.reset_peak_memory_stats()
    from utils.c010_es_bound_inputs import load_original_parents,BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import capture_zero_update_case,_tree_hash
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    root=Path(root);e=None;hooks=[];cases=[];fields=[0];within=[0];failure=None;unchanged=False
    try:
        e=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=check)
        snap=p['endpoint']['snapshot'];require(file_binding(snap['binding']['path'])==snap['binding'],'Actual E32 weight bytes before restore')
        bundle=torch.load(snap['binding']['path'],map_location='cpu',weights_only=True)
        require(bundle['step']==32 and _tree_hash(bundle['head'])==snap['head_sha256'],'Fixed E32 full-head snapshot')
        e.residual.load_state_dict(bundle['head'],strict=True);del bundle
        inputs=BoundInputs(p,check_budget=check,read_receipt=lambda row:None)
        def tick(module,args):
            check();require(fields[0]<25600 and within[0]<1600,'E32 quality exact field cap');fields[0]+=1;within[0]+=1
        hooks=[m.register_forward_pre_hook(tick) for m in (e.reference,e.candidate)]
        for t in p['cases']:
            within[0]=0;check();row=p['data']['development'][t['source_index']]
            features,identity=inputs.conditions(dict(row,noise_seed=t['identity']['seed']),device=e.device)
            require(identity==t['identity'],'Exact development source/noise lookup')
            folder=root/'captures'/str(t['index'])
            raw=capture_zero_update_case(e,features,make_noise_schedule(1,identity['seed'],device=e.device),identity=identity,
                origin='prospective_capture',output_dir=folder,deadline_monotonic=token['worker_deadline'],cancelled=lambda:(root/'STOP').exists())
            require(within[0]==1600 and inputs.payload_reads==0 and raw['residual_sha256']==snap['head_sha256'],'Complete label-free E32 capture')
            m=dict(schema='c010_E32_fixed32_quality_case_v1',index=t['index'],identity=identity,endpoint_update=32,
                head_sha256=snap['head_sha256'],learning_completion_binding=p['endpoint']['completion_binding'],actual_fields=1600,AD=0,updates=0,label_payload_reads=0,
                component_manifest_binding=file_binding(folder/'capture_manifest_v1.json'),arrays_binding=file_binding(folder/'capture_arrays_v1.npz'))
            C.case_check(p,m);cases.append(m);bounded_json(folder/'E32_case_lineage_v1.json',m)
        unchanged=_tree_hash(e.residual.state_dict())==snap['head_sha256'] and model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive']
        require(unchanged and fields[0]==25600 and all(q.grad is None for m in (e.reference,e.candidate,e.residual) for q in m.parameters()),'Whole immutable graph-free E32 generation')
        check()  # Includes the peak after the final forward,not only before it.
        index=dict(schema='c010_E32_quality_index_v1',origin='prospective_quality',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],cases=cases)
        bounded_json(root/'capture_index_v1.json',index)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        for h in hooks:h.remove()
        bounded_json(root/'generation_result_v1.json',dict(schema='c010_E32_quality_generation_v1',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
            failure=failure,actual_fields=fields[0],completed_cases=len(cases),AD=0,updates=0,label_payload_reads=0,states_unchanged=unchanged,quality_evaluated=False,
            peak_GPU_allocated_bytes=0 if not torch.cuda.is_initialized() else torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=0 if not torch.cuda.is_initialized() else torch.cuda.max_memory_reserved()))


def strength_case(p,i,arrays,np,physical):
    old=p['C32_cases'][i]['arrays_binding'];require(file_binding(old['path'])==old,'Saved C32 raw binding')
    with np.load(old['path'],allow_pickle=False) as z:
        ref=arrays['reference_committed'][0];new=arrays['candidate_committed'][0];previous=z['candidate_committed'][0].copy()
        require(np.array_equal(ref,z['reference_committed'][0]),'Exact raw E9 reference versus cached C32')
    require(ref.shape==new.shape==previous.shape==(60,192) and all(np.isfinite(x).all() for x in (ref,new,previous)),'Complete finite arm strength inputs')
    arm=p['arm_coordinates'];other=[j for j in range(192) if j not in arm]
    require(np.array_equal(ref[:,other],new[:,other]) and np.array_equal(ref[:,other],previous[:,other]),'All protected coordinates including C32')
    ids=[j//3 for j in arm[::3]];mask=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    jerk={n:physical(x)[mask][:,ids] for n,x in (('E9',ref),('C32',previous),('E32',new))}
    tree=ast.parse((C.ROOT/'datasets/beat_bvh_layout.py').read_text('utf8'))
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    def energy(x):return float(np.mean(np.sum(x*x,axis=-1)))
    sides={}
    for side,prefix in (('left_arm','L'),('right_arm','R')):
        select=[j for j,k in enumerate(ids) if names[k].startswith(prefix)];require(len(select)==4,'Canonical arm grouping')
        a,b,c=(jerk[n][:,select] for n in ('E9','C32','E32'))
        sides[side]=dict(E9_energy=energy(a),C32_energy=energy(b),E32_energy=energy(c),correction_energy=energy(c-a),incremental_energy=energy(c-b))
    return dict(identity=p['cases'][i]['identity'],arms=sides)


def summarize_strength(rows,development):
    from utils.c010_arm_screen_gate import nested_mean
    indexed={(r['identity']['clip'],r['identity']['seed']):r for r in rows}
    clips=[r['clip'] for r in development];seeds={r['clip']:r['noise_seeds'] for r in development}
    require(len(rows)==len(indexed)==16 and set(indexed)=={(c,s) for c in clips for s in seeds[c]},'Complete strength support')
    sides={}
    for side in ('left_arm','right_arm'):
        values={k:nested_mean(indexed,clips,seeds,lambda r,k=k:r['arms'][side][k]) for k in ('E9_energy','C32_energy','E32_energy','correction_energy','incremental_energy')}
        require(all(math.isfinite(v) and v>=0 for v in values.values()),'Finite nonnegative pooled energies')
        e=values['E9_energy'];rho=None if e==0 else math.sqrt(values['correction_energy']/e)
        values.update(rho=rho,incremental_rho=None if e==0 else math.sqrt(values['incremental_energy']/e),necessary_norm_floor=.05,meets_necessary_norm_floor=rho is not None and rho>=.05)
        sides[side]=values
    return dict(arms=sides,both_arms_meet_necessary_floor=all(x['meets_necessary_norm_floor'] for x in sides.values()),zero_reference_policy='UNDEFINED_NOT_STRONG',quality_gate_replaced=False)


def decide(rows,cached,development,strength,*,origin):
    from utils.c010_es_control_evaluation import _metric,_costs,_core
    require(origin in ('synthetic_fixture','prospective_quality'),'Explicit new score origin')
    clips=[r['clip'] for r in development];seeds={r['clip']:r['noise_seeds'] for r in development};ordered=[(c,s) for c in clips for s in seeds[c]]
    require(len(rows)==len(cached)==16 and [(r['clip'],r['seed']) for r in rows]==ordered,'Exact full16 E32 score order')
    c32={(r['clip'],r['seed']):r for r in cached};require(len(c32)==16 and set(c32)==set(ordered),'No missing/duplicate C32 score')
    own={};paired={}
    for r in rows:
        require(r['schema']=='c010_E32_quality_row_v1' and r['origin']==origin and type(r['endpoint_update']) is int and r['endpoint_update']==32 and r['protected_values_equal'] is True,'Explicit fixed32 E32 row')
        key=r['clip'],r['seed'];old=c32[key]
        for name in ('baseline','candidate'):_metric(r[name],name)
        require(all(r[k]==old[k] for k in ('source_speaker_id','window_indices')) and r['baseline']==old['baseline'],'Exact E9 scoring parity and source identity')
        for k in ('target_sha256','conditions_sha256','noise_sha256'):
            require(r['candidate'][k]==r['baseline'][k]==old['candidate'][k],'Exact target/condition/noise identity')
        require(all(r['candidate']['self_motion'][k]['target_energy']==old['candidate']['self_motion'][k]['target_energy'] for k in r['candidate']['self_motion']),'No changed target energy')
        own[key]=r;paired[key]=dict(baseline=old['candidate'],candidate=r['candidate'],protected_values_equal=old['protected_values_equal'])
    reg,diff=_costs(own,'baseline','candidate');core=_core(own,clips,seeds)
    gate='REGRESSION_STOP' if reg else 'DEVELOPMENT_SCREEN_PASS_ONLY' if all(c['passed'] for c in core) else 'NO_MEANINGFUL_JOINT_GAIN_STOP'
    creg,cdiff=_costs(paired,'baseline','candidate');ccore=_core(paired,clips,seeds)
    support=gate=='DEVELOPMENT_SCREEN_PASS_ONLY' and not creg and all(c['no_worse'] for c in ccore) and any(c['improves_five_percent'] for c in ccore)
    return dict(schema='c010_E32_C32_quality_decision_v1',origin=origin,endpoint_update=32,numerical_gate=gate,
        decision='SYNTHETIC_NO_QUALITY_ADMISSION' if origin=='synthetic_fixture' else 'FINITE_MATCHED_UPDATE_SUPERVISION_PACKAGE_SUPPORT_ONLY' if support else 'NO_E32_MATCHED_JOINT_SUPPORT_STOP',
        core=core,regressions=reg,all_cost_differences=diff,versus_C32=dict(incremental_support=support,regressions=creg,core=ccore,all_cost_differences=cdiff),
        strength=strength,interpretation='FINITE_OPENED_SUPPORT_ONLY' if support else 'WEAK_EFFECT_FAILURE_INCONCLUSIVE' if not strength['both_arms_meet_necessary_floor'] else 'FINITE_CANDIDATE_FAILURE_NOT_UNIVERSAL_TARGET_REFUTATION',
        default_promotion=False,independent_confirmation=False,naturalness='NOT_MEASURED',producer_authenticated=False,automatic_training_extension=False,AD=0,updates=0,queued_actions=[])


def score(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1';root=Path(root)
    index,accepted=C.label_barrier(p,token,root)  # Before arrays, stats or labels.
    import numpy as np
    from scipy.spatial.transform import Rotation
    from utils.c010_arm_zero_update_pipeline import _read_capture_arrays
    from utils.c010_W544_quality_capture_v1 import measure_capture
    from utils.c010_es_bound_inputs import BoundInputs
    from assets.analyze_c010_C32_residual_transfer_v1 import old_math
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64);std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    require(mean.shape==std.shape==(141,) and np.isfinite(mean).all() and np.isfinite(std).all(),'Original fixed physical normalization')
    functions=old_math(np,Rotation)
    def physical(x):
        rotations=functions['axis_angle_rotations'](x[:,:141].astype(np.float64),mean,std)
        return np.diff(functions['velocity'](rotations)*math.pi/180*15,n=2,axis=0)*15**2
    inputs=BoundInputs(p,check_budget=check,read_receipt=lambda row:None);cached=C.read(p['C32_metrics_binding']['path'])['cases']
    rows=[];strength_rows=[];requests=returns=0;failure=None
    try:
        for m in index['cases']:
            check();raw=C.read(m['component_manifest_binding']['path']);arrays=_read_capture_arrays(m['arrays_binding']['path'],np)
            require(raw['identity']==m['identity'] and raw['residual_sha256']==m['head_sha256'],'Generic component belongs to E32 wrapper')
            s=strength_case(p,m['index'],arrays,np,physical);strength_rows.append(s)
            requests+=1;require(requests<=16,'Unique fixed label request cap')
            label=inputs.development_label(m['identity']);returns+=1
            bounded_json(root/f'label_read_{returns:02d}.json',dict(identity=m['identity'],ordinal=returns,protocol_sha256=C.digest(p),attempt_nonce=token['nonce']))
            metrics=measure_capture(dict(protection=raw['recomputed_protection'],conditions_sha256=raw['conditions_sha256'],noise_sha256=raw['noise_sha256']),arrays,label)
            for side,energies in s['arms'].items():
                for name,key in (('baseline','E9_energy'),('candidate','E32_energy')):
                    value=metrics[name]['self_motion']['gesture_jerk/interior/'+side]['prediction_energy'];expected=energies[key]
                    require(abs(value-expected)<=1e-7+1e-9*abs(value),'Original physical jerk and strength parity')
            rows.append(dict(schema='c010_E32_quality_row_v1',origin='prospective_quality',endpoint_update=32,protected_values_equal=True,**m['identity'],**metrics));del arrays
        require(requests==returns==inputs.payload_reads==len(rows)==16,'Complete unique label and metric support')
        strength=summarize_strength(strength_rows,p['data']['development']);decision=decide(rows,cached,p['data']['development'],strength,origin='prospective_quality')
        decision.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'])
        bounded_json(root/'paired_metrics_v1.json',dict(schema='c010_E32_quality_metrics_v1',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],origin='prospective_quality',cases=rows,label_reads=16,AD=0,updates=0))
        bounded_json(root/'strength_v1.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],cases=strength_rows,summary=strength))
        bounded_json(root/'quality_decision_v1.json',decision)
        for b in accepted:require(file_binding(b['path'])==b,'Accepted generation unchanged through score')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:bounded_json(root/'scorer_status_v1.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=failure,label_requests=requests,label_returns=returns,AD=0,updates=0))
