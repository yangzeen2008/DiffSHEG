"""New real U32 cache analysis only; no optimizer, AD, parent or motion sampling."""
import argparse
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_split_learning_contract_v1 as L
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    start=time.monotonic();root=ROOT/'logs/c010_split_learning_real_20261025T084954Z';run=root/'actual_run'
    p=L.load(root/'enabled_protocol_v1.json');L.sources(p);w=L.read(run/'worker_result_v1.json')
    partial=root/'independent_partial_CPU_readback_v1/partial_readback_v1.json';audit=L.read(partial)
    require(w['updates']==32 and w['scheme_updates']=={L.SCHEMES[0]:32,L.SCHEMES[1]:0}
        and audit['status']=='COMPLETED_U_ARTIFACT_READBACK_PASS_INCOMPLETE_PAIR_REMAINS_STOP','Only the preserved completed U half')
    endpoint=next(r['binding'] for r in w['snapshots'] if r['step']==32)
    scale=ROOT/'logs/c010_whitened_finite_design_20261025/finite_scale_result_v1.json'
    head=ROOT/'logs/c010_whitened_finite_design_20261025/saved_head_arrays_v1.npz'
    inputs=[file_binding(run/'worker_result_v1.json'),file_binding(partial),file_binding(scale),file_binding(head),endpoint,w['observations_binding']]+[r['binding'] for r in w['traces']]
    for b in inputs:require(file_binding(b['path'])==b,'Original new-U evidence bytes')
    out=ROOT/'logs/c010_real_U32_response_20261025';out.mkdir(exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    import numpy as np
    import psutil
    import torch
    from utils.c010_arm_dual_executor import arm_coordinates
    torch.set_num_threads(1);peak=[0]
    def check():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<120 and peak[0]<(1536<<20),'Read-only U analysis budget')
    bundle=torch.load(endpoint['path'],map_location='cpu',weights_only=True)
    require(bundle['origin']=='prospective_learning' and bundle['step']==32 and bundle['scheme']==L.SCHEMES[0],'Actual U32 snapshot')
    params=[bundle['new_parameters'][k].numpy().astype(np.float64) for k in ('V_DC','V_AC')];del bundle
    with np.load(head,allow_pickle=False) as z:weight=z['step32_0'].astype(np.float64);bias=z['step32_1'].astype(np.float64)
    deltas=[]
    for trace in w['traces']:
        check()
        with np.load(trace['binding']['path'],allow_pickle=False) as z:deltas.append([z['delta_'+str(i)].astype(np.float64) for i in range(2)])
    telescope=[]
    for i in range(2):
        summed=np.sum([r[i] for r in deltas],axis=0);error=float(np.max(np.abs(summed-params[i])))
        bound=16*np.finfo(np.float32).eps*float(np.max(np.sum([np.abs(r[i]) for r in deltas],axis=0)))+np.finfo(np.float32).tiny
        require(error<=bound,'Saved real finite steps telescope to endpoint within FP32 subtraction envelope');telescope.append(error)
    arms=np.asarray(arm_coordinates());protected=np.asarray([i for i in range(192) if i not in set(arms)])
    summary=[];maximum_formula_error=0.;maximum_observed_error=0.;saved_vectors={}
    task_sources={t['step']:t['source_index'] for t in p['tasks'] if t['scheme']==L.SCHEMES[0] and t['kind']=='update'}
    def energy(a):return float(np.mean(np.square(a)))
    with np.load(w['observations_binding']['path'],allow_pickle=False) as z:
        require(len(z.files)==576,'Exactly64 original-bridge observation sets')
        for source in range(4):
            check();dcE=[];acE=[];cross=[];stepE=np.zeros((32,3),np.float64);draws=[]
            for draw in range(8):
                key=f'fresh_unwhitened_s32_r{source}_d{draw}';initial=f'shared_zero_s0_r{source}_d{draw}'
                h=z[key+'_hidden'];mask=z[key+'_mask'];n=int(mask[0,:,0].sum())
                require(n in (0,20) and np.array_equal(mask,np.broadcast_to((np.arange(34)<n)[None,:,None],mask.shape)),'Actual free support')
                for suffix in ('hidden','mask','xt','time','prefix','base'):
                    require(np.array_equal(z[key+'_'+suffix],z[initial+'_'+suffix]),'Same frozen monitor feature/context')
                pre=h.astype(np.float64)@weight.T+bias;a=pre/(1+np.exp(-pre));mu=a[:,n:].mean(1,keepdims=True)
                fd=np.concatenate((np.broadcast_to(mu,a.shape),np.ones((1,34,1))),-1);fa=a-mu
                dc=(fd@params[0].T)[:,n:];ac=(fa@params[1].T)[:,n:]
                require(np.max(np.abs(ac.mean(1)))<1e-12,'AC stays mean-zero on actual free support')
                for suffix,value in (('DC',dc),('AC',ac)):
                    actual=z[key+'_'+suffix][:,n:];err=float(np.linalg.norm(actual-value));maximum_formula_error=max(maximum_formula_error,err)
                    require(err<=math.sqrt(np.finfo(np.float32).eps)*max(float(np.linalg.norm(value)),1e-30),'Independent endpoint response formula')
                oldpred=z[initial+'_pred'];pred=z[key+'_pred'];delta=z[key+'_DC']+z[key+'_AC']
                require(np.array_equal(pred[...,protected],oldpred[...,protected]),'All168 protected coordinates unchanged')
                observed=pred[...,arms].astype(np.float64)-oldpred[...,arms].astype(np.float64)
                err=np.abs(observed-delta.astype(np.float64));maximum_observed_error=max(maximum_observed_error,float(err.max()))
                bound=8*np.finfo(np.float32).eps*(np.abs(oldpred[...,arms])+2*np.abs(z[key+'_base'])+np.abs(delta)+np.finfo(np.float32).tiny)
                require(np.all(err<=bound),'Observed bridge field increment follows learned response within FP32 addition envelope')
                d,e=energy(dc),energy(ac);dcE.append(d);acE.append(e);cross.append(float(np.mean(dc*ac)))
                draws.append(dict(draw=draw,free_frames=34-n,DC_RMS=math.sqrt(d),AC_RMS=math.sqrt(e)))
                saved_vectors[f's{source}_d{draw}_DC']=dc;saved_vectors[f's{source}_d{draw}_AC']=ac
                for step,parts in enumerate(deltas):
                    dcstep=(fd@parts[0].T)[:,n:];acstep=(fa@parts[1].T)[:,n:]
                    stepE[step]+=np.asarray([energy(dcstep),energy(acstep),energy(dcstep+acstep)])/8
            d=math.fsum(dcE)/8;e=math.fsum(acE)/8;c=math.fsum(cross)/8
            require(abs(c)<=1e-12*max(d+e,1e-30),'Finite DC/AC energy orthogonality')
            total=math.sqrt(d+e+2*c);path=np.sqrt(stepE).sum(0)
            efficiencies=[math.sqrt(d)/path[0],math.sqrt(e)/path[1],total/path[2]]
            require(all(v<=1+1e-6 for v in efficiencies),'Fixed-context triangle inequality')
            old=next(r['values'] for r in w['monitors'] if r['scheme']=='shared_zero' and r['source_index']==source)
            final=next(r['values'] for r in w['monitors'] if r['scheme']==L.SCHEMES[0] and r['step']==32 and r['source_index']==source)
            owntraces=[r for r in w['traces'] if task_sources[r['step']]==source]
            summary.append(dict(source_index=source,draws=draws,endpoint_DC_RMS=math.sqrt(d),endpoint_AC_RMS=math.sqrt(e),endpoint_total_RMS=total,
                endpoint_AC_energy_fraction=e/(d+e),fixed_monitor_context_path_RMS_sums=dict(DC=float(path[0]),AC=float(path[1]),total=float(path[2])),
                fixed_monitor_context_endpoint_over_path=dict(DC=efficiencies[0],AC=efficiencies[1],total=efficiencies[2]),
                per_update_own_context_RMS=[r['fixed_hidden_finite_response_RMS'] for r in owntraces],
                original_loss_terms={k:dict(baseline=v,final=final[k],decrease=v-final[k]) for k,v in old.items()},
                original_operation_check=audit['U_original_operation_checks'][source]))
    vectorfile=out/'independent_endpoint_vectors_v1.npz'
    with vectorfile.open('xb') as stream:np.savez_compressed(stream,**saved_vectors)
    B=L.read(scale)['anchor_B'];response=[r['fixed_hidden_finite_response_RMS'] for r in w['traces']]
    for b in inputs:require(file_binding(b['path'])==b,'Real evidence unchanged')
    L.sources(p);check();require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No GPU/model/trainer analysis')
    result=dict(schema='c010_real_U32_response_analysis_v1',status='SAVED_REAL_U32_RESPONSE_ANALYZED_NOT_QUALITY',sources=summary,
        real_data_scope='U only, four original GT/noisy-GT monitor sources; no W or own-history action evidence',
        own_context_step_RMS=dict(minimum=min(response),maximum=max(response),anchor_B=B,ratio_to_anchor_minimum=min(response)/B,ratio_to_anchor_maximum=max(response)/B,
            anchor_is_not_per_step_target_or_cap=True),clipping=dict(steps=32,clipped_steps=sum(r['clip_scale']<1 for r in w['traces']),minimum_scale=min(r['clip_scale'] for r in w['traces']),maximum_scale=max(r['clip_scale'] for r in w['traces'])),
        step_telescope_maximum_absolute_errors=telescope,maximum_independent_formula_L2_error=maximum_formula_error,maximum_observed_field_increment_absolute_error=maximum_observed_error,
        new_neural_forwards=0,new_AD=0,new_optimizer_instances=0,new_updates=0,new_sampling=0,new_label_payload_reads=0,
        quality_evaluated=False,learning_rate_changed=False,operation_gate_changed=False,no_W_counterfactual_claim=True,
        elapsed_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak[0],input_bindings=inputs,vector_binding=file_binding(vectorfile),script_binding=file_binding(__file__),queued_actions=[])
    bounded_json(out/'analysis_result_v1.json',result)
    print(dict(status=result['status'],sources=[{k:r[k] for k in ('source_index','endpoint_DC_RMS','endpoint_AC_RMS','endpoint_AC_energy_fraction','fixed_monitor_context_endpoint_over_path')} for r in summary],own_context_step_RMS=result['own_context_step_RMS'],elapsed_seconds=result['elapsed_seconds']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--analyze',action='store_true',required=True);parser.parse_args();main()
