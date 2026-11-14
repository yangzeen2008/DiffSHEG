"""CPU scalar readback and all50-step summaries of the single saved E32 trace."""
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def main():
    start=time.monotonic()
    import numpy as np
    out=ROOT/'logs/c010_E32_stage_trace_20261026';root=out/'actual_run'
    read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
    p=read(out/'enabled_protocol_v1.json');r=read(root/'stage_analysis_v1.json');g=read(root/'generation_result_v1.json');c=read(root/'completion_v1.json')
    require(c['resources_closed'] and c['fields']==1600 and g['states_unchanged'] and g['label_payload_reads']==0,'Actual closed zero-update trace')
    for b in c['bindings']+p['input_bindings']+[g['trace_binding'],r['derived_binding']]:require(file_binding(b['path'])==b,'All analysis inputs bound')
    for stage in ['worker','scorer']:
        e=read(root/(stage+'_owner_receipt_v1.json'));require(e['return_code']==0 and e['failure'] is None and not e['kernel_job_remaining'] and not Identity(**e['child']).alive(),'Exact stage exited')
    cap=read(root/'capture/capture_manifest_v1.json');capture_binding=file_binding(root/'capture/capture_arrays_v1.npz')
    require({k:capture_binding[k] for k in ('bytes','sha256')}==cap['arrays_binding'],'Exact generic capture bytes at the fixed in-run path')
    require(cap['executor_counts']['stage_protected_values']==4569600,'Protected stage ownership observed')
    checks=0;largest=0.
    def equal(a,b):
        nonlocal checks,largest
        checks+=1;err=abs(a-b);largest=max(largest,err)
        require(err<1e-12,'Alternative scalar fsum RK4 readback')
    def rms(x):return math.sqrt(float(np.mean(x*x)))
    def ac(x):return x-x.mean(axis=-2,keepdims=True)
    def cosine(a,b):
        den=float(np.linalg.norm(a)*np.linalg.norm(b));return None if den==0 else float(np.sum(a*b))/den
    def fractions(x):
        e=float(np.mean(x*x));return None if e==0 else 1-float(np.mean(ac(x)**2))/e
    result=[]
    with np.load(g['trace_binding']['path'],allow_pickle=False) as z,np.load(r['derived_binding']['path'],allow_pickle=False) as v,np.load(capture_binding['path'],allow_pickle=False) as raw:
        grid=z['solver_grid'].astype(np.float64);h=np.diff(grid);weights=[1.,2.,2.,1.];alpha=(-h[:,None])*np.array(weights)[None,:]/6
        equal(float(alpha.sum()),1.)
        for w,row in enumerate(r['windows']):
            a,b=row['committed_frames'];D=v[f'w{w}_direct'];B=v[f'w{w}_response'];E=v[f'w{w}_roundoff'];end=v[f'w{w}_observed_end_delta']
            # Every saved per-step, per-coordinate direct/response integral is
            # independently summed from the actual raw fields with math.fsum.
            residual=z['candidate_residual'][w,:,:,a:b].astype(np.float64)
            cb=z['candidate_base'][w,:,:,a:b].astype(np.float64);rf=z['reference_field'][w,:,:,a:b].astype(np.float64)
            for step in range(50):
                for frame in range(b-a):
                    for coord in range(24):
                        equal(math.fsum(weights[k]*float(residual[step,k,frame,coord]) for k in range(4))*float(h[step])/6,float(D[step,frame,coord]))
                        equal(math.fsum(weights[k]*(float(cb[step,k,frame,coord])-float(rf[step,k,frame,coord])) for k in range(4))*float(h[step])/6,float(B[step,frame,coord]))
                require(time.monotonic()-start<90,'Bounded scalar readback')
            for frame in range(b-a):
                for coord in range(24):equal(math.fsum(float(D[k,frame,coord]+B[k,frame,coord]+E[k,frame,coord]) for k in range(50)),float(end[-1,frame,coord]))
            cumulative=[]
            for k in range(1,51):
                d=D[:k].sum(axis=0);f=B[:k].sum(axis=0)
                cumulative.append(dict(completed_steps=k,tau=float(grid[k]),direct_AC_RMS=rms(ac(d)),
                    response_AC_RMS=rms(ac(f)),sum_AC_RMS=rms(ac(d+f)),AC_cosine=cosine(ac(d),ac(f)),
                    direct_DC_RMS=rms(d.mean(axis=0)),response_DC_RMS=rms(f.mean(axis=0)),
                    DC_cosine=cosine(d.mean(axis=0),f.mean(axis=0))))
            weighted_total=float(np.sum(alpha*np.mean(residual**2,axis=(-2,-1))))
            weighted_ac=float(np.sum(alpha*np.mean(ac(residual)**2,axis=(-2,-1))))
            initial_equal=np.array_equal(z['candidate_state'][w,0,0],z['reference_state'][w,0,0])
            require(initial_equal,'Actual paired initial arm states equal')
            history=raw['candidate_prefix_'+str(w)][0,:20][:,p['arm_coordinates']].astype(np.float64)-raw['reference_prefix_'+str(w)][0,:20][:,p['arm_coordinates']].astype(np.float64)
            initial_base=cb[0,0]-rf[0,0]
            result.append(dict(window=w,committed_frames=[a,b],initial_arm_states_bitwise_equal=initial_equal,
                initial_history_RMS=rms(history),initial_parent_field_difference_RMS=rms(initial_base),
                initial_parent_field_difference_constant_fraction=fractions(initial_base),
                weighted_instant_residual_AC_RMS=math.sqrt(weighted_ac),weighted_instant_residual_constant_fraction=1-weighted_ac/weighted_total,
                integrated_direct_AC_over_weighted_instant_AC=row['direct_integral']['AC_RMS']/math.sqrt(weighted_ac),
                final_AC_over_direct_integral_AC=row['actual_final_delta']['AC_RMS']/row['direct_integral']['AC_RMS'],
                cumulative_AC_opposing_steps=sum(x['AC_cosine'] is not None and x['AC_cosine']<0 for x in cumulative),
                cumulative_DC_same_direction_steps=sum(x['DC_cosine'] is not None and x['DC_cosine']>0 for x in cumulative),
                all50_cumulative=cumulative))
    require('torch' not in sys.modules and not any(k.startswith('models.') for k in sys.modules),'No framework or model in scalar reader')
    for b in p['input_bindings']:require(file_binding(b['path'])==b,'Original inputs retained')
    final=dict(status='SINGLE_E32_ALL50_SCALAR_INTEGRAL_READBACK_PASS',checks=checks,maximum_absolute_difference=largest,
        CPU_seconds=time.monotonic()-start,windows=result,model_calls=0,AD=0,updates=0,target_payload_reads=0,
        interpretation='History-only difference at the paired first field is local to equal current state with different own prefixes. Later parent response mixes state/history effects; normalized AC accounting is not physical jerk attribution.',
        same_four_windows_are_dependent=True,no_new_quality_score=True,queued_actions=[],
        bindings=[file_binding(root/n) for n in ['completion_v1.json','stage_analysis_v1.json','trace_arrays_v1.npz','derived_integrals_v1.npz']]+[file_binding(Path(__file__))])
    bounded_json(out/'scalar_readback_and_all50_v1.json',final)
    print(json.dumps(dict(status=final['status'],checks=checks,max_error=largest,CPU_seconds=final['CPU_seconds'],windows=[{k:v for k,v in w.items() if k!='all50_cumulative'} for w in result]),ensure_ascii=False))


if __name__=='__main__':main()
