"""Actual64 saved updates on one fixed32 hidden panel; no parent/AD/learning.

Reuses frozen affine readout math, never rolls out a model or reads GT fields.
"""
import argparse
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_x2_learning_contract_v1 as L
from utils.c010_es_owned_process import bounded_json,file_binding,require

TRAIN=ROOT/'logs/c010_x2_learning_real_20261025T095851Z'
OLD=ROOT/'logs/c010_whitened_finite_design_20261025'
OUT=ROOT/'logs/c010_UW_actual_update_coherence_20261025'
U,W='fresh_unwhitened','fresh_symmetric_whitened'


def freeze():
    p=L.load(TRAIN/'enabled_protocol_v1.json');L.sources(p);w=L.read(TRAIN/'actual_run/worker_result_v1.json');done=L.read(TRAIN/'actual_run/completion_v1.json');reader=L.read(TRAIN/'actual_run/CPU_readback_v1.json')
    require(done['status']=='X2_FIXED_PAIR_COMPLETE_OPTIMIZATION_PASS_NOT_QUALITY' and done['quality_eligible'] is True
        and reader['status']=='NEW_V_ADAM_AND_PAIR_ARTIFACT_READBACK_PASS_NOT_QUALITY'
        and sum(x['independent_Adam_steps'] for x in reader['schemes'])==64,'Existing complete actual64 learning/readback')
    for b in done['bindings']:require(file_binding(b['path'])==b,'Existing accepted learning bytes')
    extract=L.read(OLD/'extraction_receipt_v1.json');rule=L.read(OLD/'frozen_scale_rule_v1.json')
    require(extract['status']=='BOUND_SMALL_HEAD_ARRAYS_EXTRACTED_NOT_LEARNING' and rule['heads'][1]['binding']==w['lineages'][W]['base_head']['binding']==w['lineages'][U]['base_head']['binding'],'Frozen feature extraction belongs to shared actual C32 base')
    require(len(w['traces'])==64 and all([x['step'] for x in w['traces'] if x['scheme']==s]==list(range(1,33)) for s in (U,W)),'All actual steps, not checkpoint selection')
    inputs=[file_binding(x) for x in (__file__,TRAIN/'enabled_protocol_v1.json',TRAIN/'actual_run/worker_result_v1.json',TRAIN/'actual_run/completion_v1.json',TRAIN/'actual_run/CPU_readback_v1.json',OLD/'extraction_receipt_v1.json',OLD/'frozen_scale_rule_v1.json',OLD/'finite_scale_result_v1.json',ROOT/'utils/c010_split_V_optimizer_v1.py',ROOT/'utils/c010_whitened_arm_executor_v3.py',ROOT/'logs/c010_UW_saved_transfer_v2_20261025/final_handoff_v1.json')]
    inputs += [x['binding'] for x in w['traces']]+[w['observations_binding'],extract['arrays_binding'],w['lineages'][W]['geometry']['binding']]
    for b in inputs:require(file_binding(b['path'])==b,'Freeze bytes before payload')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_actual_UW_update_coherence_plan_v1',inputs=inputs,traces=w['traces'],observations=w['observations_binding'],features=extract['arrays_binding'],geometry=w['lineages'][W]['geometry']['binding'],
        schemes=[U,W],fixed_panel='shared_zero_s0, all4 train sources x8 fixed draws; frozen H and actual mask; equal draw weights with free-frame normalization',
        all_steps=list(range(1,33)),report_prefixes=[0,8,16,24,32],coherence='norm(sum of fixed-panel step readouts) / sum(norm(each fixed-panel step readout))',
        parameter_delta_convention='archived FP32 subtraction per actual step; sum evaluated in FP64; endpoint checked against archived FP32 DC/AC outputs',
        gradient_alignment='saved raw gradient dot actual deltaV, per actual update; first-order training bridge only, not finite/deployment quality',
        geometry_definition='same saved feature affine/SILU, identity U roots or saved SPD roots rounded to actual FP32 buffers, then FP64 arithmetic',
        not_a_new_Adam_recurrence_check=True,no_new_direction_or_scale_search=True,no_new_model_or_candidate=True,
        no_GT_or_pred_or_xt_or_prefix_payload_read=True,CPU_seconds=180,RSS_bytes=2<<30,output_bytes=64<<20,
        new_parent_fields=0,new_AD=0,new_optimizer_instances=0,new_updates=0,new_sampling=0,label_payload_reads=0,queued_actions=[]))
    print(dict(status='FROZEN_ACTUAL64_FIXED_PANEL_COHERENCE',steps=64,train_hidden_draws=32))


def analyze():
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
    started=time.monotonic()
    import numpy as np
    import psutil
    p=L.read(OUT/'frozen_plan_v1.json');proc=psutil.Process();peak=0
    def check():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);require(time.monotonic()-started<180 and peak<2<<30 and not (OUT/'STOP').exists(),'CPU-only analysis budget/STOP')
    for b in p['inputs']:check();require(file_binding(b['path'])==b,'Frozen actual updates unchanged')
    with np.load(p['features']['path'],allow_pickle=False) as z:weight=z['step32_0'].astype(np.float64);bias=z['step32_1'].astype(np.float64)
    require(weight.shape==(64,512) and bias.shape==(64,),'Saved C32 feature shapes')
    with np.load(p['geometry']['path'],allow_pickle=False) as z:rootsW=[z[n].astype(np.float32).astype(np.float64) for n in ('DC_root','AC_root')]
    features=[[],[]];scales=[];expected={s:[[],[]] for s in (U,W)};panel=[]
    with np.load(p['observations']['path'],allow_pickle=False) as z:
        for source in range(4):
            for draw in range(8):
                check();key=f'shared_zero_s0_r{source}_d{draw}';h=z[key+'_hidden'];mask=z[key+'_mask'];n=int(mask[0,:,0].sum())
                require(h.shape==(1,34,512) and h.dtype==np.float32 and mask.shape==(1,34,192) and mask.dtype==bool and n in (0,20)
                    and np.array_equal(mask,np.broadcast_to((np.arange(34)<n)[None,:,None],mask.shape)),'Actual whole-prefix mask and saved hidden')
                pre=h.astype(np.float64)@weight.T+bias;a=pre/(1+np.exp(-pre));mean=a[:,n:].mean(1,keepdims=True);free=(np.arange(34)>=n)[None,:,None]
                features[0].append((np.concatenate((np.broadcast_to(mean,a.shape),np.ones((1,34,1))),-1)*free)[0]);features[1].append(((a-mean)*free)[0]);scales.append(1/math.sqrt(32*(34-n)*24));panel.append(dict(source=source,draw=draw,free_frames=34-n))
                for s in (U,W):
                    prefix=f'{s}_s32_r{source}_d{draw}'
                    require(np.array_equal(h,z[prefix+'_hidden']) and np.array_equal(mask,z[prefix+'_mask']),'Same fixed hidden/mask at recorded endpoints')
                    for k,name in enumerate(('DC','AC')):expected[s][k].append(z[prefix+'_'+name][0].astype(np.float64))
    features=[np.stack(x) for x in features];scale=np.array(scales)[:,None,None];report={};saved={'panel_scales':np.array(scales)};parity=[]
    def norm(v):return float(np.linalg.norm(v))
    for si,s in enumerate((U,W)):
        check();traces=[x for x in p['traces'] if x['scheme']==s];delta=[[],[]];raw=[[],[]];updates=[]
        for row in traces:
            with np.load(row['binding']['path'],allow_pickle=False) as z:
                for k,shape in enumerate(((24,65),(24,64))):
                    d=z['delta_'+str(k)];g=z['raw_'+str(k)];require(d.shape==g.shape==shape and d.dtype==g.dtype==np.float32 and np.isfinite(d).all() and np.isfinite(g).all(),'Actual finite deltas and gradients');delta[k].append(d.astype(np.float64));raw[k].append(g.astype(np.float64))
            dots=[float(np.sum(raw[k][-1]*delta[k][-1])) for k in (0,1)]
            updates.append(dict(step=row['step'],source_index=(row['step']-1)%4,gradient_dot_delta_DC=dots[0],gradient_dot_delta_AC=dots[1],gradient_dot_delta_total=math.fsum(dots),raw_gradient_L2=row['raw_gradient_L2'],clip_scale=row['clip_scale'],actual_preupdate_hidden_response_RMS=row['fixed_hidden_finite_response_RMS']))
        delta=[np.stack(x) for x in delta];raw=[np.stack(x) for x in raw];roots=[np.eye(65),np.eye(64)] if s==U else rootsW;responses=[]
        for k in (0,1):
            geom=features[k]@roots[k].T;unscaled=np.einsum('btf,sof->sbto',geom,delta[k],optimize=True);responses.append((unscaled*scale).reshape(32,-1))
            end=unscaled.sum(0);want=np.stack(expected[s][k])
            for j in range(32):
                err=float(np.linalg.norm(end[j]-want[j])/max(np.linalg.norm(want[j]),1e-30));parity.append(err);require(err<=math.sqrt(np.finfo(np.float32).eps),'Summed actual finite deltas agree with observed endpoint branch within existing FP32 envelope')
            saved[f's{si}_response_{k}']=responses[k];saved[f's{si}_delta_{k}']=delta[k];saved[f's{si}_raw_{k}']=raw[k]
        blocks={}
        for name,vectors in (('DC',responses[0]),('AC',responses[1]),('total',responses[0]+responses[1])):
            cumulative=np.cumsum(vectors,axis=0);stepnorm=np.linalg.norm(vectors,axis=1);path=math.fsum(float(x) for x in stepnorm);net=norm(cumulative[-1]);coherence=net/path
            require(coherence<=1+1e-12,'Triangle coherence bound');cycle=[vectors[j::4].sum(0) for j in range(4)];cycle_norm=[norm(x) for x in cycle]
            blocks[name]=dict(step_RMS=stepnorm.tolist(),all_prefix_net_RMS=[0.]+np.linalg.norm(cumulative,axis=1).tolist(),path_RMS_sum=path,endpoint_net_RMS=net,net_over_path=coherence,
                sum_step_energies=math.fsum(float(x*x) for x in stepnorm),cross_step_energy=net*net-math.fsum(float(x*x) for x in stepnorm),
                blocks8=[dict(steps=[a+1,a+8],mean_step_RMS=float(np.mean(stepnorm[a:a+8])),net_increment_RMS=norm(vectors[a:a+8].sum(0))) for a in (0,8,16,24)],
                source_update_contributions_RMS=cycle_norm,net_over_source_group_paths=net/math.fsum(cycle_norm),source_group_pairwise_cosines=[[float(np.dot(a,b)/(norm(a)*norm(b))) for b in cycle] for a in cycle])
        cross=float(np.dot(responses[0].sum(0),responses[1].sum(0)));require(abs(cross)<1e-13,'Fixed-panel DC and centered AC orthogonal')
        report[s]=dict(blocks=blocks,updates=updates,gradient_dot_delta_total_negative=sum(x['gradient_dot_delta_total']<0 for x in updates),gradient_dot_delta_AC_negative=sum(x['gradient_dot_delta_AC']<0 for x in updates),
            final_AC_energy_fraction=blocks['AC']['endpoint_net_RMS']**2/(blocks['DC']['endpoint_net_RMS']**2+blocks['AC']['endpoint_net_RMS']**2),DC_AC_inner_product=cross)
    worker=L.read(TRAIN/'actual_run/worker_result_v1.json');monitors=[]
    for s in (U,W):
        for source in range(4):
            base=next(x['values'] for x in worker['monitors'] if x['scheme']=='shared_zero' and x['source_index']==source)
            values={step:next(x['values'] for x in worker['monitors'] if x['scheme']==s and x['step']==step and x['source_index']==source) for step in (8,16,32)}
            monitors.append(dict(scheme=s,source=source,baseline=base,steps=[dict(step=step,values=values[step],relative_final_loss_decrease_percent=100*(base['final_loss']-values[step]['final_loss'])/base['final_loss']) for step in (8,16,32)]))
    with (OUT/'derived_readout_vectors_v1.npz').open('xb') as f:np.savez(f,**saved)
    for b in p['inputs']:check();require(file_binding(b['path'])==b,'Immutable saved inputs after analysis')
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No model/trainer/Torch imports')
    require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<64<<20,'Output budget')
    result=dict(schema='c010_actual_update_coherence_v1',status='ACTUAL64_FIXED_HIDDEN_READOUT_COHERENCE_COMPLETE_NOT_DEPLOYMENT_OR_TRAINING_SUFFICIENCY',schemes=report,panel=panel,monitors=monitors,
        endpoint_branch_parity_checks=len(parity),endpoint_branch_parity_max_relative_error=max(parity),derived_binding=file_binding(OUT/'derived_readout_vectors_v1.npz'),plan_binding=file_binding(OUT/'frozen_plan_v1.json'),
        CPU_seconds=time.monotonic()-started,sampled_peak_RSS_bytes=peak,linear_step_branch_panel_readouts=2*32*2*32,new_parent_fields=0,new_AD=0,new_optimizer_instances=0,new_updates=0,new_sampling=0,label_payload_reads=0,
        new_candidates_constructed=False,quality_STOP_preserved=True,independent_confirmation=False,queued_actions=[])
    bounded_json(OUT/'analysis_result_v1.json',result)
    print(dict(status=result['status'],seconds=result['CPU_seconds'],parity_error=max(parity),coherence={s:{k:v['net_over_path'] for k,v in q['blocks'].items()} for s,q in report.items()}))


def readback():
    start=time.monotonic()
    import numpy as np
    p=L.read(OUT/'frozen_plan_v1.json');r=L.read(OUT/'analysis_result_v1.json');require(file_binding(r['derived_binding']['path'])==r['derived_binding'],'Bound fixed-panel vectors');count=0;largest=0.
    def equal(a,b):
        nonlocal count,largest
        count+=1;largest=max(largest,abs(a-b)/max(1.,abs(b)));require(abs(a-b)<=1e-12+1e-10*abs(b),'Independent scalar trajectory readback')
    with np.load(r['derived_binding']['path'],allow_pickle=False) as z:
        for si,s in enumerate((U,W)):
            arrays=[z[f's{si}_response_{k}'] for k in (0,1)]
            for label,values in (('DC',arrays[0]),('AC',arrays[1]),('total',arrays[0]+arrays[1])):
                block=r['schemes'][s]['blocks'][label];norms=[]
                for i,row in enumerate(values):
                    n=math.sqrt(math.fsum(float(x)*float(x) for x in row));norms.append(n);equal(n,block['step_RMS'][i])
                path=math.fsum(norms);equal(path,block['path_RMS_sum'])
                for n in (8,16,24,32):
                    v=[math.fsum(float(x) for x in col) for col in values[:n].T];norm=math.sqrt(math.fsum(x*x for x in v));equal(norm,block['all_prefix_net_RMS'][n])
                equal(norm/path,block['net_over_path'])
            for k in (0,1):
                raw=z[f's{si}_raw_{k}'];delta=z[f's{si}_delta_{k}']
                for step in range(32):equal(math.fsum(float(x)*float(y) for x,y in zip(raw[step].flat,delta[step].flat)),r['schemes'][s]['updates'][step]['gradient_dot_delta_'+('DC','AC')[k]])
    for b in p['inputs']:require(file_binding(b['path'])==b,'Original inputs unchanged after readback')
    require(time.monotonic()-start<90 and 'torch' not in sys.modules,'Bounded model-free readback')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='ACTUAL64_FIXED_PANEL_SCALAR_READBACK_PASS',checked=count,maximum_relative_or_unit_absolute_difference=largest,geometry_independently_recomputed=False,
        analysis_binding=file_binding(OUT/'analysis_result_v1.json'),CPU_seconds=time.monotonic()-start,new_parent_fields=0,new_AD=0,new_updates=0,label_payload_reads=0))
    print(dict(status='ACTUAL64_SCALAR_READBACK_PASS',checked=count,largest=largest))


if __name__=='__main__':
    q=argparse.ArgumentParser();g=q.add_mutually_exclusive_group(required=True)
    for mode in ('freeze','analyze','readback'):g.add_argument('--'+mode,action='store_true')
    a=q.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:readback()
