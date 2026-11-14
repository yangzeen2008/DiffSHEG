"""CPU-only audit of the completed CE2 heads, receipts and saved endpoints.

No parent checkpoint, model construction, optimizer, AD, sampler or label read.
Freeze all inputs before reading head tensors or motion payloads. Fixed support:
both recipes x0/4/8 heads, all16 updates,40 monitors,32 saved development cases.
"""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require

ATTEMPT=ROOT/'logs/c010_ce2_fixed_single_attempt_20261024T212119Z'
OUT=ROOT/'logs/c010_ce2_intervention_strength_20261025'
KEYS={'layers.0.weight':(64,512),'layers.0.bias':(64,),
      'layers.2.weight':(24,64),'layers.2.bias':(24,)}


def read(path):
    path=Path(path);require(path.stat().st_size<=8<<20,'Bounded metadata')
    return json.loads(path.read_text(encoding='utf-8'))


def arm_coordinates():
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(
        isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names=ast.literal_eval(node.value)
    arms={'RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand'}
    require(len(names)==47 and len(set(names)&arms)==8,'Canonical eight-arm joints')
    return [3*i+j for i,name in enumerate(names) if name in arms for j in range(3)]


def freeze():
    run=ATTEMPT/'actual_run';receipt=read(ATTEMPT/'automatic_readback_v1/final_readback_v1.json')
    require(receipt['status']=='COMPLETE_COMPARISON_METADATA_READBACK_PASS','Completed existing comparison required')
    plan=read(ATTEMPT/'enabled_protocol_v1.json');worker=read(run/'production_worker_v1.json')
    index=read(run/'production_captures_v1.json');recipes=plan['recipes']
    require(len(index['cases'])==32 and worker['actual_optimizer_updates']==16,'Whole fixed support')
    heads=[]
    for recipe in recipes:
        for step in (0,4,8):
            path=run/(recipe+'_head_'+str(step)+'_receipt_v1.json');record=read(path)
            require(file_binding(record['binding']['path'])==record['binding'],'Saved head binding')
            heads.append(dict(recipe=recipe,step=step,receipt=file_binding(path),tensor=record['binding']))
    readouts=[]
    for path in sorted(run.glob('task_*_readout_v1.json')):
        row=read(path);require(row['kind'].endswith(('_update','_monitor')),'Exact readout role')
        readouts.append(file_binding(path))
    require(len(readouts)==56,'All16 update and40 monitor readouts')
    inputs=[file_binding(p) for p in (ATTEMPT/'enabled_protocol_v1.json',run/'production_worker_v1.json',
        run/'production_captures_v1.json',run/'production_decision_v1.json',
        ATTEMPT/'automatic_readback_v1/final_readback_v1.json',ROOT/'datasets/beat_bvh_layout.py',
        ROOT/'utils/c010_original_endpoint_driver.py',ROOT/'utils/c010_arm_dual_executor.py')]
    inputs+=readouts+[h['receipt'] for h in heads]+[h['tensor'] for h in heads]
    inputs += [m['arrays_binding'] for m in index['cases']]
    OUT.mkdir(exist_ok=False)
    frozen=dict(schema='c010_ce2_intervention_strength_plan_v1',status='FROZEN_CPU_READ_ONLY',
        attempt=str(ATTEMPT),recipes=recipes,heads=heads,inputs=inputs,reader=file_binding(__file__),
        arm_coordinates=arm_coordinates(),parameter_keys={k:list(v) for k,v in KEYS.items()},
        comparisons=[[0,4],[4,8],[0,8]],committed_shape=[1,60,192],response_units='normalized192_output_not_physical_quality',
        response_reference='committed E9 within-case temporal-centered arm RMS; not a replacement quality metric',
        quantization_description='changed entries and median nonzero difference in local reference float32ULPs',
        gradient_clip_description='count recorded preclip norms above0.5 only; no replayed gradients or Adam moments',
        no_hidden_or_stage_activations_archived=True,no_step4_development_trajectories_archived=True,
        wall_seconds=90,RSS_bytes=2<<30,output_bytes=32<<20,
        new_model_calls=0,new_optimizer_instances=0,new_updates=0,new_AD=0,new_sampling=0,
        labels_or_parent_checkpoint_reads=0,no_source_or_seed_selection=True)
    bounded_json(OUT/'frozen_plan_v1.json',frozen)
    print(json.dumps(dict(status='FROZEN',input_bindings=len(inputs),head_count=6,capture_count=32)))


def analyze():
    start=time.monotonic();plan=read(OUT/'frozen_plan_v1.json')
    require(file_binding(__file__)==plan['reader'],'Frozen reader')
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import numpy as np
    import psutil
    process=psutil.Process();peak=[process.memory_info().rss]
    def check():
        peak[0]=max(peak[0],process.memory_info().rss)
        require(time.monotonic()-start<plan['wall_seconds'] and peak[0]<=plan['RSS_bytes'],'Audit CPU bounds')
    for b in plan['inputs']:
        require(file_binding(b['path'])==b,'Frozen existing input changed');check()
    import torch
    torch.set_num_threads(2)
    require(not torch.cuda.is_initialized(),'No CUDA context')
    run=ATTEMPT/'actual_run';original=read(ATTEMPT/'enabled_protocol_v1.json')
    bank={};export={}
    for h in plan['heads']:
        check();state=torch.load(h['tensor']['path'],map_location='cpu',weights_only=True)
        require(set(state)==set(KEYS),'Head-only tensor state')
        arrays={}
        for key,shape in KEYS.items():
            t=state[key];require(tuple(t.shape)==shape and t.dtype==torch.float32 and t.device.type=='cpu','Exact head tensor')
            a=t.detach().numpy().copy();require(np.isfinite(a).all(),'Finite saved head')
            arrays[key]=a;export[h['recipe']+'__'+str(h['step'])+'__'+key]=a
        bank[h['recipe'],h['step']]=arrays
    for key in KEYS:require(np.array_equal(bank[plan['recipes'][0],0][key],bank[plan['recipes'][1],0][key]),'Same actual initial heads')
    def norm(x):return float(np.sqrt(np.sum(np.asarray(x,dtype=np.float64)**2)))
    def movement(a,b):
        a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);d=b-a;n=norm(a)
        return dict(elements=int(a.size),before_L2=n,after_L2=norm(b),delta_L2=norm(d),
            delta_RMS=float(np.sqrt(np.mean(d*d))),max_abs_delta=float(np.max(np.abs(d))),
            changed_elements=int(np.count_nonzero(d)),relative_delta_L2=None if n==0 else norm(d)/n)
    movements=[]
    for recipe in plan['recipes']:
        require(all(np.count_nonzero(bank[recipe,0][k])==0 for k in ('layers.2.weight','layers.2.bias')),'Actual zero last affine')
        for a,b in plan['comparisons']:
            before=bank[recipe,a];after=bank[recipe,b]
            movements.append(dict(recipe=recipe,before_step=a,after_step=b,
                blocks={k:movement(before[k],after[k]) for k in KEYS},
                whole=movement(np.concatenate([before[k].ravel() for k in KEYS]),np.concatenate([after[k].ravel() for k in KEYS]))))
    with (OUT/'heads_cpu_float32_v1.npz').open('xb') as stream:np.savez_compressed(stream,**export)
    worker=read(run/'production_worker_v1.json');index=read(run/'production_captures_v1.json')
    updates=[]
    for b in plan['inputs']:
        if Path(b['path']).name.startswith('task_') and Path(b['path']).name.endswith('_readout_v1.json'):
            row=read(b['path'])
            if row['kind'].endswith('_update'):
                g=row['values']['gradient_L2'];require(math.isfinite(g) and g>0,'Finite nonzero recorded norm')
                updates.append(dict(recipe=row['recipe'],step=row['step'],preclip_gradient_L2=g,
                    recorded_norm_above_clip_threshold=g>original['optimizer']['max_grad_norm']))
    updates.sort(key=lambda r:(r['recipe'],r['step']))
    monitors=worker['monitors'];base={(x['kind'],x['source_index']):x['values'] for x in monitors if x['step']==0}
    trends=[]
    for row in monitors:
        if row['step']==0:continue
        before=base[row['kind'],row['source_index']];after=row['values']
        trends.append(dict(recipe=row['recipe'],step=row['step'],kind=row['kind'],source_index=row['source_index'],
            baseline=before,candidate=after,percent_changes={k:None if before[k]==0 else 100*(after[k]-before[k])/abs(before[k]) for k in before}))
    arm=plan['arm_coordinates'];protected=[i for i in range(192) if i not in arm]
    references={};responses=[]
    def response(a,b):
        x=a[...,arm];y=b[...,arm];delta=y.astype(np.float64)-x.astype(np.float64)
        centered=x.astype(np.float64)-x.astype(np.float64).mean(axis=1,keepdims=True)
        activity=float(np.sqrt(np.mean(centered**2)));rms=float(np.sqrt(np.mean(delta**2)))
        changed=delta!=0;ulp=np.abs(np.nextafter(x,y)-x).astype(np.float64)
        require(np.all(ulp[changed]>0),'Local F32 quantization spacing')
        return dict(elements=int(delta.size),delta_RMS=rms,max_abs_delta=float(np.max(np.abs(delta))),
            changed_elements=int(np.count_nonzero(changed)),reference_temporal_centered_RMS=activity,
            response_percent_of_reference_centered_RMS=None if activity==0 else 100*rms/activity,
            median_ULPs_among_changed=None if not changed.any() else float(np.median(np.abs(delta[changed])/ulp[changed])))
    for m in index['cases']:
        check();require(file_binding(m['arrays_binding']['path'])==m['arrays_binding'],'Bound saved output')
        with np.load(m['arrays_binding']['path'],allow_pickle=False) as z:
            a=z['reference_committed'];b=z['candidate_committed']
        require(a.shape==b.shape==(1,60,192) and a.dtype==b.dtype==np.float32 and np.isfinite(a).all() and np.isfinite(b).all(),'Existing committed outputs only')
        require(np.array_equal(a[...,protected],b[...,protected]),'Protected168 unchanged')
        key=m['identity']['clip'],m['identity']['seed']
        if key in references:require(np.array_equal(references[key],a),'Same actual reference across recipes')
        else:references[key]=a.copy()
        responses.append(dict(recipe=m['recipe'],identity=m['identity'],capture_binding=m['arrays_binding'],
            full=response(a,b),first30=response(a[:,:30],b[:,:30]),later30=response(a[:,30:],b[:,30:])))
    response_summary={}
    for recipe in plan['recipes']:
        rows=[r['full'] for r in responses if r['recipe']==recipe];require(len(rows)==16,'All16 fixed cases')
        ratios=[r['response_percent_of_reference_centered_RMS'] for r in rows if r['response_percent_of_reference_centered_RMS'] is not None]
        ulps=[r['median_ULPs_among_changed'] for r in rows if r['median_ULPs_among_changed'] is not None]
        response_summary[recipe]=dict(cases=16,sources=8,delta_RMS_min_median_max=[float(f([r['delta_RMS'] for r in rows])) for f in (np.min,np.median,np.max)],
            response_percent_min_median_max=None if not ratios else [float(f(ratios)) for f in (np.min,np.median,np.max)],
            undefined_zero_activity_cases=16-len(ratios),zero_numeric_response_cases=16-len(ulps),
            changed_elements=sum(r['changed_elements'] for r in rows),elements=sum(r['elements'] for r in rows),
            case_median_ULPs_min_median_max=None if not ulps else [float(f(ulps)) for f in (np.min,np.median,np.max)])
    for b in plan['inputs']:require(file_binding(b['path'])==b,'Read-only input changed after analysis')
    check();require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No CUDA or model/trainer import')
    result=dict(status='CPU_INTERVENTION_STRENGTH_DESCRIBED_NOT_CAUSAL_CAPACITY_OR_TRAINING_PROOF',
        movements=movements,updates=updates,monitor_trends=trends,responses=responses,response_summary=response_summary,
        actual_initial_heads_equal=True,all_six_heads_finite=True,all_32_protected_outputs_unchanged=True,
        learning_rate=original['optimizer']['learning_rate'],updates_per_recipe=8,clip_threshold=original['optimizer']['max_grad_norm'],
        hidden_or_instantaneous_residual_values_observed=False,Adam_moments_or_per_step_parameter_deltas_observed=False,
        step4_development_trajectory_observed=False,normalized_response_is_not_physical_quality=True,
        new_model_calls=0,new_updates=0,new_AD=0,new_sampling=0,parent_checkpoint_reads=0,label_reads=0,
        CUDA_initialized=False,seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak[0],
        frozen_plan_binding=file_binding(OUT/'frozen_plan_v1.json'),head_export_binding=file_binding(OUT/'heads_cpu_float32_v1.npz'))
    bounded_json(OUT/'analysis_result_v1.json',result)
    require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<=plan['output_bytes'],'Output size bound')
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],response_summary=response_summary),ensure_ascii=False))


def verify():
    import numpy as np
    plan=read(OUT/'frozen_plan_v1.json');result=read(OUT/'analysis_result_v1.json')
    require('torch' not in sys.modules,'Separate NumPy scalar readback')
    require(file_binding(result['head_export_binding']['path'])==result['head_export_binding'],'Export bytes')
    errors=[];checked=0
    def close(a,b):
        nonlocal checked
        require(abs(a-b)<=1e-12+1e-9*abs(b),'Independent scalar recomputation differs');errors.append(abs(a-b));checked+=1
    with np.load(result['head_export_binding']['path'],allow_pickle=False) as z:
        for row in result['movements']:
            for key in KEYS:
                a=z[row['recipe']+'__'+str(row['before_step'])+'__'+key].ravel()
                b=z[row['recipe']+'__'+str(row['after_step'])+'__'+key].ravel()
                diffs=[float(y)-float(x) for x,y in zip(a,b)]
                square=math.fsum(x*x for x in diffs);metric=row['blocks'][key]
                close(math.sqrt(square),metric['delta_L2']);close(math.sqrt(square/len(diffs)),metric['delta_RMS'])
                close(max(abs(x) for x in diffs),metric['max_abs_delta'])
                require(sum(x!=0 for x in diffs)==metric['changed_elements'],'Changed head elements')
    arm=plan['arm_coordinates']
    for row in result['responses']:
        require(file_binding(row['capture_binding']['path'])==row['capture_binding'],'Original endpoint bytes')
        with np.load(row['capture_binding']['path'],allow_pickle=False) as z:
            a=z['reference_committed'][...,arm].ravel();b=z['candidate_committed'][...,arm].ravel()
        diffs=[float(y)-float(x) for x,y in zip(a,b)]
        close(math.sqrt(math.fsum(x*x for x in diffs)/len(diffs)),row['full']['delta_RMS'])
        close(max(abs(x) for x in diffs),row['full']['max_abs_delta'])
        require(sum(x!=0 for x in diffs)==row['full']['changed_elements'],'Changed endpoint elements')
    require(file_binding(__file__)==plan['reader'],'Source stayed frozen')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='NUMPY_MATH_FSUM_READBACK_PASS',scalar_checks=checked,
        max_absolute_difference=max(errors),torch_imported=False,new_model_calls=0,new_updates=0,new_sampling=0,
        not_an_independent_torch_deserializer=True,result_binding=file_binding(OUT/'analysis_result_v1.json')))
    print(json.dumps(dict(status='NUMPY_MATH_FSUM_READBACK_PASS',scalar_checks=checked,max_absolute_difference=max(errors))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('freeze','analyze','verify'));a=p.parse_args()
    {'freeze':freeze,'analyze':analyze,'verify':verify}[a.mode]()
