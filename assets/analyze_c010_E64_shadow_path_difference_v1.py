"""Subtract saved E32/E64 observed paths using the new common-hidden bridge.

v64-v32 = (r64(h64)-r32(h64)) + (r32(h64)-r32(h32))
          + (base64-base32) + FP32 field-addition roundoff.
This is on-path coordinate accounting, not independent causal intervention or
additive SO3 jerk attribution. No model, checkpoint, target or new label read.
"""
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
from utils.c010_E32_stage_observer_v1 import project
OLD=ROOT/'logs/c010_E32_stage_trace_20261026/actual_run'
NEW=ROOT/'logs/c010_E64_shadow_observation_single_20261026T201329Z/actual_run'
OUT=ROOT/'logs/c010_E64_shadow_difference_accounting_CPU_20261027'


def read(p):return json.loads(Path(p).read_text('utf8'))


def main():
    require(not OUT.exists(),'One saved-path difference account');start=time.monotonic()
    old,new=read(OLD/'generation_result_v1.json'),read(NEW/'generation_result_v1.json')
    for g in (old,new):
        require(g['failure'] is None and g['fields']==1600 and g['arrays_equal_to_original']==34,'Both real observations completed')
        require(file_binding(g['trace_binding']['path'])==g['trace_binding'],'Original observed field archive binding')
    require(new['shadow_head32_calls']==new['same_hidden_checks']==800,'New common-hidden bridge verified')
    p=read(NEW.parent/'enabled_protocol_v1.json');old_analysis=read(OLD/'stage_analysis_v1.json')
    require(p['case']['identity']==old_analysis['identity'],'Same fixed old first case')
    paths=[OLD/'generation_result_v1.json',OLD/'stage_analysis_v1.json',OLD/'completion_v1.json',
        OLD/'trace_arrays_v1.npz',OLD/'capture/capture_arrays_v1.npz',NEW/'generation_result_v1.json',
        NEW/'stage_analysis_v1.json',NEW/'completion_v1.json',NEW/'trace_arrays_v1.npz',NEW/'capture/capture_arrays_v1.npz',
        NEW.parent/'enabled_protocol_v1.json',Path(__file__),ROOT/'utils/c010_E32_stage_observer_v1.py']
    bindings=[file_binding(x) for x in paths];OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'plan_v1.json',dict(status='SAVED_TWO_PATHS_THREE_TERM_ACCOUNTING_ONLY',bindings=bindings,
        identity=p['case']['identity'],CPU_seconds=60,RSS_bytes=512<<20,output_bytes=32<<20,
        new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,independent_causal_effects=False))
    import numpy as np
    import psutil
    def check():require(time.monotonic()-start<60 and psutil.Process().memory_info().rss<512<<20,'CPU60s/512MiB bound')
    with np.load(OLD/'trace_arrays_v1.npz',allow_pickle=False) as a,np.load(NEW/'trace_arrays_v1.npz',allow_pickle=False) as b:
        for key in ('reference_state','reference_field','model_times','solver_grid'):
            require(a[key].dtype==b[key].dtype and a[key].shape==b[key].shape and a[key].tobytes()==b[key].tobytes(),
                'Exact common reference path, time and solver grid')
        values={tag:{key:z[key] for key in ('candidate_state','candidate_field','candidate_base','candidate_residual')}
            for tag,z in [('32',a),('64',b)]}
        shadow=b['candidate_shadow32'];grid=b['solver_grid'].astype(np.float64)
    raws={}
    for tag,folder in [('32',OLD),('64',NEW)]:
        with np.load(folder/'capture/capture_arrays_v1.npz',allow_pickle=False) as z:
            raws[tag]={key:z[key] for key in ['candidate_window_'+str(i) for i in range(4)]+['candidate_committed']}
    h=np.diff(grid);rk=np.array([1.,2.,2.,1.]);arm=p['arm_coordinates'];rows=[];derived={};max_replay=0.;max_closure=0.
    def ac(x):return x-x.mean(axis=-2,keepdims=True)
    def cosine(x,y):
        norm=float(np.linalg.norm(x)*np.linalg.norm(y));return None if norm==0 else float(np.sum(x*y))/norm
    for w in range(4):
        check();a=0 if w==0 else 20;b=30
        v32={k:v[w,:,:,a:b] for k,v in values['32'].items()}
        v64={k:v[w,:,:,a:b] for k,v in values['64'].items()}
        r64=v64['candidate_residual'].astype(np.float64);r32=v32['candidate_residual'].astype(np.float64)
        common=shadow[w,:,:,a:b].astype(np.float64)
        d=r64-common;head=common-r32;base=v64['candidate_base'].astype(np.float64)-v32['candidate_base'].astype(np.float64)
        actual_field=v64['candidate_field'].astype(np.float64)-v32['candidate_field'].astype(np.float64)
        field_round=actual_field-d-head-base
        integrate=lambda x:(x*rk[None,:,None,None]).sum(axis=1)*h[:,None,None]/6
        ds,hs,bs=integrate(d),integrate(head),integrate(base)
        ends={}
        for tag,v in [('32',v32),('64',v64)]:
            states=v['candidate_state'];fields=v['candidate_field']
            expected=states[:,0]+(h/6).astype(np.float32)[:,None,None]*(fields[:,0]+2*fields[:,1]+2*fields[:,2]+fields[:,3])
            terminal=raws[tag]['candidate_window_'+str(w)][0,a:b][:,arm]
            next_states=np.concatenate([states[1:,0],terminal[None]],axis=0)
            error=float(np.max(np.abs(expected-next_states)));max_replay=max(max_replay,error)
            require(error<=2e-7,'Original per-path FP32 RK4 replay tolerance')
            ends[tag]=next_states.astype(np.float64)
        initial=v64['candidate_state'][:,0].astype(np.float64)-v32['candidate_state'][:,0].astype(np.float64)
        require(not np.any(initial[0]),'Same free initial noise in each observed window')
        observed=ends['64']-ends['32'];rounding=observed-initial-ds-hs-bs
        D,H,B=ds.sum(axis=0),hs.sum(axis=0),bs.sum(axis=0);E=rounding.sum(axis=0);end=observed[-1]
        closure=float(np.max(np.abs(end-D-H-B-E)));max_closure=max(max_closure,closure)
        require(closure<1e-10,'Learned increment plus head-context, base-context and roundoff telescope')
        cumulative=[]
        for k in range(1,51):
            direct=ac(ds[:k].sum(axis=0));feedback=ac((hs[:k]+bs[:k]).sum(axis=0))
            cumulative.append(dict(completed_steps=k,AC_context_dot_direct=float(np.sum(direct*feedback))))
        directAC=project(D,np)['AC_RMS'];headAC=project(H,np)['AC_RMS'];baseAC=project(B,np)['AC_RMS'];finalAC=project(end,np)['AC_RMS']
        rows.append(dict(window=w,free_local_frames=[a,b],learned_direct_integral=project(D,np),
            head_input_response_integral=project(H,np),parent_response_integral=project(B,np),
            combined_response_integral=project(H+B,np),arithmetic_remainder=project(E,np),actual_endpoint_increment=project(end,np),
            AC_parent_vs_learned_cosine=cosine(ac(B),ac(D)),AC_head_input_vs_learned_cosine=cosine(ac(H),ac(D)),
            AC_combined_response_vs_learned_cosine=cosine(ac(H+B),ac(D)),
            final_AC_over_direct_AC=None if directAC==0 else finalAC/directAC,
            head_response_AC_over_direct_AC=None if directAC==0 else headAC/directAC,
            parent_response_AC_over_direct_AC=None if directAC==0 else baseAC/directAC,
            first_full_current_state_bitwise_equal=np.array_equal(values['64']['candidate_state'][w,0,0],values['32']['candidate_state'][w,0,0]),
            first_parent_response_RMS=math.sqrt(float(np.mean(base[0,0]**2))),
            negative_cumulative_AC_response_steps=sum(x['AC_context_dot_direct']<0 for x in cumulative),cumulative=cumulative))
        for key,value in [('learned',ds),('head_response',hs),('parent_response',bs),('rounding',rounding),('observed_end',observed)]:
            derived['w'+str(w)+'_'+key]=value
    with (OUT/'derived_difference_accounting_v1.npz').open('xb') as f:np.savez_compressed(f,**derived)
    for binding in bindings:require(file_binding(binding['path'])==binding,'Original old and new trace files preserved')
    require(not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'No model, optimizer or checkpoint reader')
    check()
    result=dict(status='TWO_SAVED_ACTUAL_PATHS_WITH_COMMON_HIDDEN_BRIDGE_ACCOUNTED_NOT_INDEPENDENT_CAUSAL_EFFECTS',
        identity=p['case']['identity'],windows=rows,common_reference_path_bitwise_equal=True,
        maximum_FP32_replay_absolute_error=max_replay,maximum_telescoping_absolute_error=max_closure,
        interpretation='Three additive field differences on the two actually observed paths, plus FP32 arithmetic. Parent response mixes state, history and coupling; components are not independently removable trajectories or additive physical jerk effects.',
        causal_history_only_attribution=False,quality_evaluated=False,original_quality_STOP_unchanged=True,
        new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,queued_actions=[],
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        bindings=[file_binding(OUT/'plan_v1.json'),file_binding(OUT/'derived_difference_accounting_v1.npz')])
    bounded_json(OUT/'result_v1.json',result)
    print(json.dumps(dict(status=result['status'],FP32_replay_error=max_replay,closure_error=max_closure,
        windows=[{k:r[k] for k in ('window','AC_parent_vs_learned_cosine','head_response_AC_over_direct_AC','parent_response_AC_over_direct_AC','final_AC_over_direct_AC','negative_cumulative_AC_response_steps')} for r in rows],
        CPU_seconds=result['CPU_seconds'],new_models=0,new_updates=0),ensure_ascii=False))


if __name__=='__main__':main()
