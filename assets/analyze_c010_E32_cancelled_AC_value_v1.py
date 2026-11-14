"""Saved single-case output sensitivity, NOT an inference candidate or repair."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require

TRACE=ROOT/'logs/c010_E32_stage_trace_20261026'
RUN=ROOT/'logs/c010_E32_authorized_single_20261026T060759Z'
OUT=ROOT/'logs/c010_E32_cancelled_AC_value_CPU_20261026'
H=1e-5
DOMAINS=('native173','segment_errors','world_hand_errors')


def read(path):
    path=Path(path);require(path.stat().st_size<8<<20,'Bounded saved JSON')
    return json.loads(path.read_text(encoding='utf8'))


def freeze():
    from utils import c010_arm_screen_metrics as M
    p=read(RUN/'enabled_quality_protocol_v2.json');stage=read(TRACE/'actual_run/stage_analysis_v1.json')
    hand=read(TRACE/'final_handoff_v2.json');require(hand['resources_closed'] and hand['original_capture_arrays_bytewise_equal']==34,'Complete fixed trace')
    identity=stage['identity'];source=p['data']['development'][0]
    labels=[x for x in source['label_bindings_copied_from_manifest'] if x['identity']==identity]
    require(len(labels)==1 and identity==p['cases'][0]['identity'],'Exactly the already exposed traced case')
    paths=[Path(__file__),TRACE/'final_handoff_v2.json',TRACE/'actual_run/stage_analysis_v1.json',
        TRACE/'actual_run/capture/capture_arrays_v1.npz',RUN/'enabled_quality_protocol_v2.json',RUN/'quality_actual/paired_metrics_v1.json',
        ROOT/'utils/c010_arm_screen_metrics.py',ROOT/'utils/c010_es_control_evaluation.py',
        ROOT/'assets/analyze_c010_real_pair_endpoint_directions_v1.py',ROOT/'assets/analyze_c010_C32_residual_transfer_v1.py',
        ROOT/'assets/analyze_v5_physical_motion_spectrum.py']+[ROOT/n for n in M.FROZEN_MATH]
    bindings=[file_binding(x) for x in paths]+[stage['derived_binding'],labels[0]]+list(p['stats'].values())
    bindings=list({b['path']:b for b in bindings}.values())
    for b in bindings:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Freeze bound inputs')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_E32_one_saved_cancelled_AC_value_plan_v1',
        identity=identity,inputs=bindings,label_binding=labels[0],stats=p['stats'],arm_coordinates=p['arm_coordinates'],
        derived_binding=stage['derived_binding'],capture_binding=file_binding(TRACE/'actual_run/capture/capture_arrays_v1.npz'),
        direction='V=-AC(sum of actual parent-response integrals), each fixed commit block separately; only24 arm coordinates.',
        direction_scale='Divide V by its per-coordinate RMS over60x24; positive perturbation restores the observed cancelled AC.',
        points=[0,H,-H,H/2,-H/2],FD_atol=1e-6,FD_rtol=1e-5,sign_atol=1e-8,sign_metric_rtol=1e-7,
        direction_and_radii_selected_before_label_read=True,no_scale_search=True,
        domain='Original five core values plus all173+64+52 per-case costs, unchanged math.',
        virtual_output_not_rollout=True,history_chain_not_replayed=True,parameter_direction_realizability='NOT_ESTABLISHED',
        no_virtual_animation_or_motion_export=True,real_quality_admission=False,
        CPU_seconds=180,RSS_bytes=2<<30,output_bytes=8<<20,new_model_calls=0,new_sampling=0,
        model_AD=0,endpoint_math_AD=0,updates=0,expected_exposed_label_payload_reads=1,queued_actions=[]))
    print('FROZEN_ONE_DIRECTION_TWO_FIXED_RADII_NO_LABEL_READ')


def flat(m):return {domain+'/'+k:float(v) for domain in DOMAINS for k,v in m[domain].items()}


def core(m,identity):
    from utils.c010_es_control_evaluation import _core
    key=identity['clip'],identity['seed']
    rows={key:dict(baseline=m,candidate=m)}
    return {r['metric']:float(r['baseline']) for r in _core(rows,[key[0]],{key[0]:[key[1]]})}


def describe(name,base,plus,minus,ph,mh,p):
    a=(plus-minus)/(2*H);b=(ph-mh)/H
    tolerance=p['FD_atol']+p['FD_rtol']*max(abs(a),abs(b))
    stable=abs(a-b)<=tolerance;sign_tol=p['sign_atol']+p['sign_metric_rtol']*abs(base)
    sign='numerically_unresolved'
    if stable and min(a,b)>sign_tol and plus>base and ph>base:sign='increase'
    elif stable and max(a,b)<-sign_tol and plus<base and ph<base:sign='decrease'
    elif stable and max(abs(a),abs(b))<=sign_tol:sign='flat_at_declared_resolution'
    return dict(metric=name,anchor=base,central_h=a,central_half_h=b,central_agreement=stable,
        sign_tolerance=sign_tol,positive_h_change=plus-base,positive_half_h_change=ph-base,
        relative_positive_h_change=None if base==0 else (plus-base)/base,sign=sign)


def analyze():
    os.environ['CUDA_VISIBLE_DEVICES']='-1';start=time.monotonic()
    import numpy as np
    import psutil
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_es_bound_inputs import BoundInputs
    p=read(OUT/'frozen_plan_v1.json');peak=0
    def check():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        require(time.monotonic()-start<p['CPU_seconds'] and peak<p['RSS_bytes'] and not (OUT/'STOP').exists(),'CPU sensitivity bounds')
    def unchanged():
        for b in p['inputs']:check();require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Saved sensitivity input changed')
    unchanged();arm=p['arm_coordinates']
    with np.load(p['capture_binding']['path'],allow_pickle=False) as z:x=z['candidate_committed'][0].astype(np.float64)
    v=np.zeros_like(x)
    with np.load(p['derived_binding']['path'],allow_pickle=False) as z:
        for w,(a,b) in enumerate([(0,30),(30,40),(40,50),(50,60)]):
            response=z[f'w{w}_response'].sum(axis=0)
            v[a:b,arm]=-(response-response.mean(axis=0,keepdims=True))
    scale=float(np.sqrt(np.mean(v[:,arm]**2)));require(scale>0 and np.isfinite(v).all(),'Nonzero fixed cancelled-AC direction')
    u=v/scale;other=[i for i in range(192) if i not in arm]
    require(not np.any(u[:,other]) and all(float(np.max(np.abs(u[a:b,arm].mean(axis=0))))<1e-12
        for a,b in [(0,30),(30,40),(40,50),(50,60)]),'Only arms, zero temporal mean in each commit')
    # Publish the direction before reading its unique already exposed label.
    with (OUT/'direction_v1.npz').open('xb') as f:np.savez_compressed(f,restoration_direction=v,unit_direction=u)
    bounded_json(OUT/'direction_receipt_v1.json',dict(scale=scale,binding=file_binding(OUT/'direction_v1.npz'),
        positive_h_fraction_of_observed_restoration=H/scale,label_payload_reads=0,AD=0,updates=0))
    qp=read(RUN/'enabled_quality_protocol_v2.json');inputs=BoundInputs(qp,check_budget=check,read_receipt=lambda x:None)
    label=inputs.development_label(p['identity']);require(inputs.payload_reads==1,'Exactly one exposed label, never a training input')
    bounded_json(OUT/'label_read_v1.json',dict(identity=p['identity'],payload_reads=1,binding=p['label_binding'],new_sampling=0))
    original=next(r for r in read(RUN/'quality_actual/paired_metrics_v1.json')['cases'] if all(r[k]==p['identity'][k] for k in p['identity']))
    evaluations={}
    for name,alpha in [('anchor',0),('plus_h',H),('minus_h',-H),('plus_half',H/2),('minus_half',-H/2)]:
        check();point=x+alpha*u
        require(np.array_equal(point[:,other],x[:,other]),'All168 protected endpoint coordinates exact')
        m=produce(point,np.asarray(label['target']),{k:np.asarray(v) for k,v in label['statistics'].items()},label['source'],
            conditions_sha256=original['candidate']['conditions_sha256'],noise_sha256=original['candidate']['noise_sha256'])
        if name=='anchor':require(m==original['candidate'],'Exact original real-point metric readback')
        evaluations[name]=m
    names=['anchor','plus_h','minus_h','plus_half','minus_half']
    maps=[flat(evaluations[n]) for n in names];cores=[core(evaluations[n],p['identity']) for n in names]
    require(len(maps[0])==289 and all(set(m)==set(maps[0]) for m in maps),'Full unchanged per-case cost domain')
    rows=[describe(k,*(m[k] for m in maps),p) for k in maps[0]]
    primary=[describe(k,*(m[k] for m in cores),p) for k in cores[0]]
    import torch
    require(not torch.cuda.is_initialized(),'No CUDA')
    require(not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No model/trainer imports')
    counts={s:sum(r['sign']==s for r in rows) for s in ['increase','decrease','flat_at_declared_resolution','numerically_unresolved']}
    jerk=[r for r in primary if r['metric'].startswith('gesture_jerk')]
    bounded_json(OUT/'virtual_metric_evaluations_v1.json',dict(origin='SAVED_ENDPOINT_SENSITIVITY_NOT_ROLLOUT',
        virtual_point_radii=dict(zip(names,[0,H,-H,H/2,-H/2])),metrics=evaluations,quality_admission=False,
        history_recomputed=False,new_model_calls=0,new_sampling=0,AD=0,updates=0))
    unchanged();check()
    result=dict(status='ONE_SAVED_RESTORATION_DIRECTION_LOCAL_VALUE_COMPLETE_NOT_REPAIR',
        identity=p['identity'],direction_binding=file_binding(OUT/'direction_v1.npz'),restoration_RMS=scale,
        core=primary,costs=rows,cost_sign_counts=counts,both_jerks_decrease=all(r['sign']=='decrease' for r in jerk),
        any_robust_cost_increase=counts['increase']>0,real_anchor_exactly_reproduced=True,
        virtual_metric_evaluations=4,real_anchor_readback_evaluations=1,label_payload_reads=inputs.payload_reads,
        new_model_calls=0,new_sampling=0,model_AD=0,endpoint_math_AD=0,new_optimizer_instances=0,updates=0,
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak,CUDA_initialized=False,
        history_chain_not_replayed=True,parameter_realizability='NOT_ESTABLISHED',quality_gate_unchanged=True,
        no_virtual_motion_export=True,queued_actions=[])
    require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<p['output_bytes'],'Output cap')
    bounded_json(OUT/'local_value_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],core=primary,counts=counts,CPU_seconds=result['CPU_seconds']),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',action='store_true');g.add_argument('--analyze',action='store_true');a=parser.parse_args()
    if a.freeze:freeze()
    else:analyze()
