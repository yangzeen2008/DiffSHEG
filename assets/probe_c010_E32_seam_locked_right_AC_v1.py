"""One post-hoc saved-output test; no model, sampling, training or gain search."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
from assets import analyze_c010_E32_cancelled_AC_value_v1 as old

SOURCE=ROOT/'logs/c010_E32_cancelled_AC_value_CPU_20261026'
OUT=ROOT/'logs/c010_E32_seam_locked_right_AC_CPU_20261026'
BLOCKS=[(0,30),(30,40),(40,50),(50,60)]


def freeze():
    import numpy as np
    p=old.read(SOURCE/'frozen_plan_v1.json')
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8'))
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    right=[i for i in p['arm_coordinates'] if names[i//3].startswith('R')]
    require(len(right)==12,'Canonical right arm')
    # Minimal union of frames entering any stencil crossing a true seam.
    locked=sorted({f for end in range(3,60) if any(end-3<s<=end for s in [30,40,50]) for f in range(end-3,end+1)})
    require(locked==[*range(27,33),*range(37,43),*range(47,53)],'Exact seam-stencil union')
    with np.load(SOURCE/'direction_v1.npz',allow_pickle=False) as z:original=z['restoration_direction']
    v=np.zeros_like(original);free=[]
    for a,b in BLOCKS:
        ids=[i for i in range(a,b) if i not in locked];free+=ids
        values=original[np.ix_(ids,right)];v[np.ix_(ids,right)]=values-values.mean(axis=0,keepdims=True)
    scale=float(np.sqrt(np.mean(v[:,p['arm_coordinates']]**2)));require(scale>0,'Nonzero unique support/mean projection')
    u=v/scale
    inputs=p['inputs']+[file_binding(SOURCE/'direction_v1.npz'),file_binding(SOURCE/'local_value_result_v1.json'),
        file_binding(ROOT/'logs/c010_E32_AC_tradeoff_localization_CPU_20261026/result_v1.json'),file_binding(Path(__file__))]
    for x in inputs:require(file_binding(x['path'])=={k:x[k] for k in ('path','bytes','sha256')},'Freeze sources')
    OUT.mkdir(exist_ok=False)
    with (OUT/'projected_direction_v1.npz').open('xb') as f:np.savez_compressed(f,restoration_direction=v,unit_direction=u)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_E32_posthoc_seam_locked_right_AC_plan_v1',
        inherited=p,inputs=inputs,identity=p['identity'],right_coordinates=right,locked_frames=locked,free_frames=free,
        blocks=BLOCKS,scale=scale,direction_binding=file_binding(OUT/'projected_direction_v1.npz'),
        construction='Unique Euclidean projection of saved right-arm restoration: zero at all seam-stencil frames, zero mean on remaining coordinates of each commit.',
        no_taper_or_width_parameter=True,only_one_posthoc_direction=True,no_gain_search=True,
        exploratory_posthoc=True,same_case_labels_previously_seen=True,independent_validation=False,
        endpoint_probes_not_rollouts=True,history_chain_not_replayed=True,parameter_realizability='NOT_ESTABLISHED',
        points=p['points'],model_calls=0,new_sampling=0,AD=0,updates=0,queued_actions=[]))
    print('FROZEN_ONE_POSTHOC_RIGHT_ARM_SEAM_LOCKED_DIRECTION')


def analyze():
    os.environ['CUDA_VISIBLE_DEVICES']='-1';start=time.monotonic()
    import numpy as np
    import psutil
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_es_bound_inputs import BoundInputs
    p=old.read(OUT/'frozen_plan_v1.json');base=p['inherited'];peak=0
    def check():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        require(time.monotonic()-start<180 and peak<2<<30,'CPU post-hoc bound')
    for b in p['inputs']:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Saved inputs')
    require(file_binding(p['direction_binding']['path'])==p['direction_binding'],'Frozen projected direction')
    with np.load(base['capture_binding']['path'],allow_pickle=False) as z:x=z['candidate_committed'][0].astype(np.float64)
    with np.load(p['direction_binding']['path'],allow_pickle=False) as z:u=z['unit_direction']
    mask=np.zeros((60,192),dtype=bool);mask[np.ix_(p['free_frames'],p['right_coordinates'])]=True
    require(not np.any(u[~mask]),'Only declared right free support changes')
    qp=old.read(old.RUN/'enabled_quality_protocol_v2.json');reader=BoundInputs(qp,check_budget=check,read_receipt=lambda x:None)
    label=reader.development_label(p['identity']);require(reader.payload_reads==1,'One exposed CPU label')
    anchor=old.read(SOURCE/'virtual_metric_evaluations_v1.json')['metrics']['anchor']
    names=['anchor','plus_h','minus_h','plus_half','minus_half'];metrics={}
    for name,alpha in zip(names,p['points']):
        check();point=x.copy();point[mask]+=alpha*u[mask]
        require(point[~mask].tobytes()==x[~mask].tobytes(),'All locked frames and other coordinates remain bytewise exact')
        m=produce(point,np.asarray(label['target']),{k:np.asarray(v) for k,v in label['statistics'].items()},label['source'],
            conditions_sha256=anchor['conditions_sha256'],noise_sha256=anchor['noise_sha256'])
        if name=='anchor':require(m==anchor,'Same real anchor, unchanged scoring')
        for domain in old.DOMAINS:
            for k,value in m[domain].items():
                if '/seam/' in k:require(value==anchor[domain][k],'All original explicit seam costs exact')
        metrics[name]=m
    maps=[old.flat(metrics[n]) for n in names];core=[old.core(metrics[n],p['identity']) for n in names]
    rows=[old.describe(k,*(m[k] for m in maps),base) for k in maps[0]]
    primary=[old.describe(k,*(m[k] for m in core),base) for k in core[0]]
    own=[]
    for side in ['left_arm','right_arm']:
        for region in ['full','interior','seam']:
            k='gesture_jerk/'+region+'/'+side;values=[math.sqrt(metrics[n]['self_motion'][k]['prediction_energy']) for n in names]
            own.append(old.describe(k,*values,base))
    counts={s:sum(x['sign']==s for x in rows) for s in ['increase','decrease','flat_at_declared_resolution','numerically_unresolved']}
    import torch
    require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ['models','trainers'] for k in sys.modules),'No CUDA/model')
    bounded_json(OUT/'virtual_metric_evaluations_v1.json',dict(origin='POSTHOC_ENDPOINT_PROBES_NOT_ROLLOUT',points=p['points'],metrics=metrics,quality_admission=False))
    result=dict(status='ONE_POSTHOC_SEAM_LOCKED_RIGHT_OUTPUT_PROBE_COMPLETE_NOT_REPAIR',core=primary,costs=rows,
        own_jerk=own,cost_sign_counts=counts,explicit_seam_costs_unchanged=True,
        real_anchor_exact=True,exploratory_posthoc=True,independent_validation=False,
        model_calls=0,new_sampling=0,AD=0,updates=0,optimizer_instances=0,label_payload_reads=1,
        CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak,CUDA_initialized=False,
        no_virtual_motion_export=True,history_chain_not_replayed=True,queued_actions=[])
    for b in p['inputs']:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Sources retained')
    require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<8<<20,'Post-hoc output bound')
    bounded_json(OUT/'result_v1.json',result)
    print(json.dumps(dict(status=result['status'],core=primary,own_jerk=own,counts=counts),ensure_ascii=False))


def readback():
    import numpy as np
    p=old.read(OUT/'frozen_plan_v1.json');r=old.read(OUT/'result_v1.json');e=old.read(OUT/'virtual_metric_evaluations_v1.json')['metrics']
    with np.load(p['direction_binding']['path'],allow_pickle=False) as z:v=z['restoration_direction'];u=z['unit_direction']
    mask=np.zeros((60,192),dtype=bool);mask[np.ix_(p['free_frames'],p['right_coordinates'])]=True
    require(not np.any(v[~mask]) and not np.any(u[~mask]),'Support protection independently read back')
    for a,b in p['blocks']:require(float(np.max(np.abs(v[a:b].mean(axis=0))))<1e-15,'Every commit mean preserved')
    names=['anchor','plus_h','minus_h','plus_half','minus_half'];h=p['points'][1];checks=0;max_error=0.
    for row in r['costs']:
        domain,key=row['metric'].split('/',1);x=[e[n][domain][key] for n in names]
        for value,expected in [(math.fsum([x[1],-x[2]])/(2*h),row['central_h']),(math.fsum([x[3],-x[4]])/h,row['central_half_h'])]:
            err=abs(value-expected);require(err<1e-10+1e-11*abs(expected),'Independent FD arithmetic');max_error=max(max_error,err);checks+=1
        if '/seam/' in key:require(all(v==x[0] for v in x),'Explicit seam fields unchanged in all probes')
    for b in p['inputs']:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Frozen inputs retained')
    require('torch' not in sys.modules,'No Torch in independent scalar reader')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='POSTHOC_PROJECTED_SUPPORT_AND_SCALARS_PASS',checks=checks,
        max_error=max_error,AD=0,updates=0,model_calls=0,label_payload_reads=0,
        limitation='This reader checks support and saved differences, not independent physical geometry or actual model realizability.',
        bindings=[file_binding(OUT/n) for n in ['frozen_plan_v1.json','result_v1.json','virtual_metric_evaluations_v1.json','projected_direction_v1.npz']]))
    print('POSTHOC_SUPPORT_AND_SCALAR_READBACK_PASS '+str(checks))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for name in ['freeze','analyze','readback']:g.add_argument('--'+name,action='store_true')
    a=parser.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:readback()
