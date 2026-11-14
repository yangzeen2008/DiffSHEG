"""New evidence: archived absolute33..115 finite updates, without model execution.

Reuses the accepted W32 fixed-panel definitions. Does not qualify a partial endpoint.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require

RUN=ROOT/'logs/c010_W32_plus512_real_20261025T163112Z'
OLD=ROOT/'logs/c010_UW_actual_update_coherence_20261025'
OUT=ROOT/'logs/c010_stopped83_fixed_panel_v2_20261026'
W='fresh_symmetric_whitened';NAMES=('V_DC','V_AC');SHAPES=((24,65),(24,64))
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def verify(bindings):
    for b in bindings:require(file_binding(b['path'])==b,'Frozen input bytes unchanged')


def freeze():
    stop=read(RUN/'stopped_handoff_v1.json');old=read(OLD/'frozen_plan_v1.json');r=read(OLD/'analysis_result_v1.json')
    p=read(RUN/'enabled_protocol_v3.json');token=read(RUN/'actual_run/owner_token_v1.json')
    require(stop['actual_updates_exact']==83 and stop['partial_snapshots']==84 and stop['last_published_absolute_step']==115
        and stop['no_completed_training_endpoint'] is True and stop['quality_evaluated'] is False,'Only the saved incomplete attempt')
    verify(stop['bindings']+stop['snapshot_journal_bindings'])
    require(p['source_lineage']['geometry']['binding']==old['geometry'],'Same saved W geometry')
    inputs=[file_binding(x) for x in (ROOT/'logs/c010_stopped83_fixed_panel_20261026/failure_v1.json',__file__,RUN/'stopped_handoff_v1.json',RUN/'enabled_protocol_v3.json',RUN/'actual_run/owner_token_v1.json',OLD/'frozen_plan_v1.json',OLD/'analysis_result_v1.json',OLD/'scalar_readback_v1.json')]
    inputs += [old[k] for k in ('features','geometry','observations')]+[r['derived_binding'],p['source_endpoint']['binding']]
    snapshots=[];steps=[]
    for i,b in enumerate(stop['snapshot_journal_bindings']):
        x=read(b['path']);row=x['row']
        require(x['index']==i and row['absolute_step']==32+i and x['protocol_sha256']==token['protocol_sha256']
            and x['attempt_nonce']==token['nonce'] and row['source_endpoint_binding']==p['source_endpoint']['binding'],'Continuous bound snapshot provenance')
        require(Path(row['binding']['path']).resolve()==RUN/'actual_run'/W/f'absolute_{32+i:06d}.pt','Exact partial snapshot location')
        snapshots.append(row);inputs += [b,row['binding']]
    for i in range(1,84):
        bindings=[]
        for kind in ('update_returned','vjp_done'):
            path=RUN/'actual_run'/f'journal_{kind}_{i:06d}.json';x=read(path)
            require(x['index']==i and x['absolute_step']==32+i and x['protocol_sha256']==token['protocol_sha256'] and x['attempt_nonce']==token['nonce'],'Completed saved update/VJP identity')
            bindings.append(file_binding(path))
        path=RUN/'actual_run'/f'journal_fields_done_{i+3:06d}.json';x=read(path);task=x['task']
        require(task['kind']=='update' and task['relative_step']==i and task['absolute_step']==32+i and task['source_index']==(i-1)%4 and x['fields']==8
            and x['protocol_sha256']==token['protocol_sha256'] and x['attempt_nonce']==token['nonce'],'Exact associated training task')
        b=file_binding(RUN/'actual_run'/W/f'gradient_absolute_{32+i:06d}.npz')
        inputs+=bindings+[file_binding(path),b];steps.append(dict(relative_step=i,absolute_step=32+i,source_index=task['source_index'],binding=b))
    require(len(snapshots)==84,'All published partial snapshots')
    inputs=list({b['path']:b for b in inputs}.values());verify(inputs)
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_stopped83_fixed_panel_plan_v1',inputs=inputs,snapshots=snapshots,steps=steps,
        observations=old['observations'],features=old['features'],geometry=old['geometry'],old_derived=r['derived_binding'],lineage=p['source_lineage'],source_endpoint=p['source_endpoint'],
        fixed_panel='Existing shared_zero_s0 4 training sources x8 draws; original free mask; equal draw weights; same affine/SILU and FP32-rounded SPD roots',
        actual_range=[33,115],all_steps=list(range(33,116)),report_absolute_steps=[32,48,64,80,96,112,115],
        readout='Archived finite V deltas projected onto one fixed hidden panel; normalized FM residual RMS, never deployed motion/jerk',
        old32_reused_not_recomputed=True,whole_history='Old accepted 32 readout vectors plus new83, without new model/gradient calls',
        snapshots_cpu_only=True,no_Adam_recurrence_replay=True,no_endpoint_selection=True,no_quality_or_operation_gate=True,
        payload_allowlist='Saved snapshot parameters; new trace raw/clipped/delta only; old observations hidden/mask only; old feature/geometry and accepted readout arrays',
        FP32_delta_rounding='Each trace exactly equals its consecutive FP32 snapshot subtraction; FP64 sum compared with direct endpoint difference using measured per-step subtraction error triangle bound',CPU_seconds=180,RSS_bytes=2<<30,output_bytes=64<<20,new_parent_fields=0,new_AD=0,new_optimizer_instances=0,new_updates=0,new_sampling=0,label_payload_reads=0,queued_actions=[]))
    print('FROZEN_NEW83_PARTIAL_TRAJECTORY_NOT_QUALITY')


def analyze():
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1';started=time.monotonic()
    import numpy as np
    import psutil
    import torch
    torch.set_num_threads(1)
    p=read(OUT/'frozen_plan_v1.json');peak=0;proc=psutil.Process()
    def check():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        require(time.monotonic()-started<p['CPU_seconds'] and peak<p['RSS_bytes'] and not (OUT/'STOP').exists(),'Bounded CPU analysis')
    verify(p['inputs']);check()
    with np.load(p['features']['path'],allow_pickle=False) as z:weight=z['step32_0'].astype(np.float64);bias=z['step32_1'].astype(np.float64)
    with np.load(p['geometry']['path'],allow_pickle=False) as z:roots=[z[n].astype(np.float32).astype(np.float64) for n in ('DC_root','AC_root')]
    require(weight.shape==(64,512) and bias.shape==(64,) and [x.shape for x in roots]==[(65,65),(64,64)],'Accepted feature/geometry shapes')
    features=[[],[]];scales=[]
    with np.load(p['observations']['path'],allow_pickle=False) as z:
        for source in range(4):
            for draw in range(8):
                check();key=f'shared_zero_s0_r{source}_d{draw}';h=z[key+'_hidden'];mask=z[key+'_mask'];n=int(mask[0,:,0].sum())
                require(h.shape==(1,34,512) and h.dtype==np.float32 and np.isfinite(h).all() and mask.shape==(1,34,192) and mask.dtype==bool
                    and n in (0,20) and np.array_equal(mask,np.broadcast_to((np.arange(34)<n)[None,:,None],mask.shape)),'Original fixed hidden/mask')
                pre=h.astype(np.float64)@weight.T+bias;a=pre/(1+np.exp(-pre));mean=a[:,n:].mean(1,keepdims=True);free=(np.arange(34)>=n)[None,:,None]
                features[0].append((np.concatenate((np.broadcast_to(mean,a.shape),np.ones((1,34,1))),-1)*free)[0]);features[1].append(((a-mean)*free)[0]);scales.append(1/math.sqrt(32*(34-n)*24))
    geom=[np.stack(features[k])@roots[k].T for k in (0,1)];scale=np.array(scales)[:,None,None]
    def parameters(row):
        check();b=torch.load(row['binding']['path'],map_location='cpu',weights_only=True)
        require(b['schema']=='c010_W32_extension_Adam_snapshot_v1' and b['origin']=='prospective_learning' and b['scheme']==W
            and b['absolute_step']==row['absolute_step'] and b['relative_step']==row['absolute_step']-32 and b['lineage']==p['lineage']
            and b['source_endpoint_binding']==p['source_endpoint']['binding'] and set(b['new_parameters'])==set(NAMES),'CPU-only partial snapshot contents')
        values=[]
        for name,shape in zip(NAMES,SHAPES):
            q=b['new_parameters'][name];require(q.device.type=='cpu' and q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all(),'Finite CPU saved parameter');values.append(q.numpy().copy())
        return values
    initial=previous=parameters(p['snapshots'][0]);deltas=[[],[]];raw=[[],[]];step_rows=[];rounding=[[],[]]
    for row,snapshot in zip(p['steps'],p['snapshots'][1:]):
        current=parameters(snapshot);dots=[]
        with np.load(row['binding']['path'],allow_pickle=False) as z:
            require(set(z.files)=={k+'_'+str(i) for k in ('raw','clipped','delta') for i in (0,1)}|{k+'_'+str(i) for k in ('hidden','mask') for i in range(8)},'Complete saved update trace')
            for k,shape in enumerate(SHAPES):
                d=z[f'delta_{k}'];g=z[f'raw_{k}'];c=z[f'clipped_{k}']
                require(d.shape==g.shape==c.shape==shape and d.dtype==g.dtype==c.dtype==np.float32 and all(np.isfinite(x).all() for x in (d,g,c)),'Finite recorded step arrays')
                require(np.array_equal(d,current[k]-previous[k]),'Each archived delta equals its bound consecutive snapshot difference')
                rounding[k].append(float(np.linalg.norm(d.astype(np.float64)-(current[k].astype(np.float64)-previous[k].astype(np.float64)))))
                deltas[k].append(d.astype(np.float64));raw[k].append(g.astype(np.float64));dots.append(float(np.sum(g.astype(np.float64)*d.astype(np.float64))))
        step_rows.append(dict(absolute_step=row['absolute_step'],source_index=row['source_index'],gradient_dot_delta_DC=dots[0],gradient_dot_delta_AC=dots[1],gradient_dot_delta_total=math.fsum(dots)))
        previous=current
    deltas=[np.stack(x) for x in deltas];raw=[np.stack(x) for x in raw];responses=[];telescoping=[]
    for k in (0,1):
        want=previous[k].astype(np.float64)-initial[k].astype(np.float64);err=float(np.linalg.norm(deltas[k].sum(0)-want))
        bound=math.fsum(rounding[k]);require(err<=bound+1e-15*max(1.,float(np.linalg.norm(want))),'Actual finite delta telescope within measured FP32 subtraction rounding bound');telescoping.append(dict(absolute_L2_error=err,relative_L2_error=err/max(float(np.linalg.norm(want)),1e-30),measured_rounding_L2_triangle_bound=bound))
        responses.append((np.einsum('btf,sof->sbto',geom[k],deltas[k],optimize=True)*scale).reshape(83,-1))
    with np.load(p['old_derived']['path'],allow_pickle=False) as z:old=[z[f's1_response_{k}'].copy() for k in (0,1)]
    require(all(x.shape==(32,responses[0].shape[1]) and np.isfinite(x).all() for x in old),'Accepted old32 fixed-panel vectors')
    def norm(x):return float(np.linalg.norm(x))
    reports={};saved={}
    for name,k in (('DC',0),('AC',1),('total',None)):
        v=responses[k] if k is not None else responses[0]+responses[1];prior=old[k] if k is not None else old[0]+old[1]
        cumulative=np.cumsum(v,axis=0);priornet=prior.sum(0);whole=cumulative+priornet;stepnorm=np.linalg.norm(v,axis=1)
        path=math.fsum(float(x) for x in stepnorm);net=norm(cumulative[-1]);oldpath=math.fsum(norm(x) for x in prior)
        require(net<=path+1e-12 and norm(whole[-1])<=path+oldpath+1e-12,'Coherence triangle bounds')
        reports[name]=dict(new83_net_RMS=net,new83_path_sum=path,new83_net_over_path=net/path,
            old32_net_RMS=norm(priornet),whole115_net_RMS=norm(whole[-1]),whole115_net_over_path=norm(whole[-1])/(oldpath+path),
            whole115_over_old32_norm=norm(whole[-1])/norm(priornet),new83_cosine_to_old32=float(np.dot(priornet,cumulative[-1])/(norm(priornet)*net)),
            step_RMS=stepnorm.tolist(),new83_prefix_net_RMS=np.linalg.norm(cumulative,axis=1).tolist(),whole_prefix_net_RMS=np.linalg.norm(whole,axis=1).tolist(),
            reported_prefixes=[dict(absolute_step=a,whole_RMS=norm(priornet) if a==32 else norm(whole[a-33])) for a in p['report_absolute_steps']],
            first16_net_RMS=norm(v[:16].sum(0)),last16_net_RMS=norm(v[-16:].sum(0)),last16_over_first16=norm(v[-16:].sum(0))/norm(v[:16].sum(0)),
            whole_prefix_norm_decreases=int(np.count_nonzero(np.diff(np.r_[norm(priornet),np.linalg.norm(whole,axis=1)])<0)),
            blocks=[dict(absolute_steps=[33+a,32+min(a+16,83)],count=min(16,83-a),net_increment_RMS=norm(v[a:a+16].sum(0))) for a in range(0,83,16)])
        if k is not None:saved[f'response_{k}']=v;saved[f'delta_{k}']=deltas[k];saved[f'raw_{k}']=raw[k];saved[f'old32_net_{k}']=priornet
    dc=responses[0].sum(0);ac=responses[1].sum(0);cross=float(np.dot(dc,ac));require(abs(cross)<1e-12,'DC/centered AC orthogonal')
    check();verify(p['inputs'])
    require(not torch.cuda.is_initialized() and not any(n=='models' or n.startswith('models.') for n in sys.modules),'No CUDA or model imports')
    path=OUT/'derived_vectors_v1.npz'
    with path.open('xb') as stream:np.savez_compressed(stream,**saved)
    result=dict(schema='c010_stopped83_fixed_panel_result_v1',status='NEW83_SAVED_UPDATE_TRAJECTORY_ANALYZED_NOT_QUALITY_OR_TRAINING_COMPLETION',
        plan_binding=file_binding(OUT/'frozen_plan_v1.json'),derived_binding=file_binding(path),actual_saved_updates=83,verified_consecutive_snapshot_deltas=166,snapshots_read=84,
        reports=reports,steps=step_rows,gradient_dot_delta_total_negative=sum(x['gradient_dot_delta_total']<0 for x in step_rows),gradient_dot_delta_AC_negative=sum(x['gradient_dot_delta_AC']<0 for x in step_rows),
        telescope_L2_errors=telescoping,DC_AC_inner_product=cross,CPU_seconds=time.monotonic()-started,peak_RSS_bytes=peak,
        old32_vectors_reused=True,torch_used_for_CPU_weights_only_deserialization=True,CUDA_initialized=False,
        new_parent_fields=0,new_AD=0,new_optimizer_instances=0,new_updates=0,new_sampling=0,label_payload_reads=0,
        no_new_candidate=True,operation_gate_evaluated=False,quality_evaluated=False,partial_endpoint_eligible=False,full512_completed=False,training_authorized=False,queued_actions=[])
    bounded_json(OUT/'analysis_result_v1.json',result)
    require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<p['output_bytes'],'Output limit')
    print(dict(status=result['status'],seconds=result['CPU_seconds'],AC={k:reports['AC'][k] for k in ('new83_net_over_path','whole115_over_old32_norm','last16_over_first16','whole_prefix_norm_decreases')},negative_total=result['gradient_dot_delta_total_negative'],negative_AC=result['gradient_dot_delta_AC_negative']))


def readback():
    started=time.monotonic()
    import numpy as np
    p=read(OUT/'frozen_plan_v1.json');r=read(OUT/'analysis_result_v1.json');verify([r['plan_binding'],r['derived_binding']]);checks=0;maximum=0.
    def eq(a,b):
        nonlocal checks,maximum
        checks+=1;maximum=max(maximum,abs(a-b)/max(1.,abs(b)));require(abs(a-b)<=1e-12+1e-10*abs(b),'Independent scalar readback')
    def norm(v):return math.sqrt(math.fsum(float(x)*float(x) for x in v))
    with np.load(r['derived_binding']['path'],allow_pickle=False) as z:
        for name,k in (('DC',0),('AC',1),('total',None)):
            v=z[f'response_{k}'] if k is not None else z['response_0']+z['response_1'];base=z[f'old32_net_{k}'] if k is not None else z['old32_net_0']+z['old32_net_1'];q=r['reports'][name]
            norms=[norm(row) for row in v]
            for a,b in zip(norms,q['step_RMS']):eq(a,b)
            path=math.fsum(norms);net=np.array([math.fsum(float(x) for x in col) for col in v.T]);eq(norm(net),q['new83_net_RMS']);eq(path,q['new83_path_sum']);eq(norm(net)/path,q['new83_net_over_path']);eq(norm(base+net),q['whole115_net_RMS'])
            for n in (16,32,48,64,80,83):eq(norm(base+np.array([math.fsum(float(x) for x in col) for col in v[:n].T])),q['whole_prefix_net_RMS'][n-1])
        for k in (0,1):
            for step in range(83):eq(math.fsum(float(x)*float(y) for x,y in zip(z[f'raw_{k}'][step].flat,z[f'delta_{k}'][step].flat)),r['steps'][step]['gradient_dot_delta_'+('DC','AC')[k]])
    verify(p['inputs']);require(time.monotonic()-started<90 and 'torch' not in sys.modules,'Bounded independent scalar arithmetic without Torch')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='NEW83_SCALAR_READBACK_PASS_NOT_QUALITY',checks=checks,maximum_relative_or_unit_absolute_error=maximum,
        analysis_binding=file_binding(OUT/'analysis_result_v1.json'),CPU_seconds=time.monotonic()-started,geometry_independently_recomputed=False,
        new_parent_fields=0,new_AD=0,new_updates=0,label_payload_reads=0,queued_actions=[]))
    print(dict(status='NEW83_SCALAR_READBACK_PASS_NOT_QUALITY',checks=checks,maximum_error=maximum))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for name in ('freeze','analyze','readback'):g.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.freeze:freeze()
    elif args.analyze:analyze()
    else:readback()
