"""Independent math.fsum readback of saved two-path field accounting.

Compute parent-path integration roundoff separately from field-addition
roundoff, rather than defining it only as the unexplained endpoint remainder.
"""
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
OLD=ROOT/'logs/c010_E32_stage_trace_20261026/actual_run'
NEW=ROOT/'logs/c010_E64_shadow_observation_single_20261026T201329Z/actual_run'
OUT=ROOT/'logs/c010_E64_shadow_difference_accounting_CPU_20261027'


def read(p):return json.loads(Path(p).read_text('utf8'))


def main():
    start=time.monotonic();require(not (OUT/'scalar_readback_v1.json').exists(),'One independent numerical readback')
    plan=read(OUT/'plan_v1.json');result=read(OUT/'result_v1.json')
    for b in plan['bindings']:require(file_binding(b['path'])==b,'Exact original fields and analysis source')
    import numpy as np
    import psutil
    def check():require(time.monotonic()-start<60 and psutil.Process().memory_info().rss<512<<20,'CPU60s/512MiB readback')
    with np.load(OLD/'trace_arrays_v1.npz',allow_pickle=False) as z:
        old={k:z[k].astype(np.float64) for k in ('candidate_state','candidate_field','candidate_base','candidate_residual')}
    with np.load(NEW/'trace_arrays_v1.npz',allow_pickle=False) as z:
        new={k:z[k].astype(np.float64) for k in ('candidate_state','candidate_field','candidate_base','candidate_residual','candidate_shadow32')}
        grid=z['solver_grid'].astype(np.float64)
    p=read(NEW.parent/'enabled_protocol_v1.json');arm=p['arm_coordinates']
    tails={}
    for tag,folder in [('32',OLD),('64',NEW)]:
        with np.load(folder/'capture/capture_arrays_v1.npz',allow_pickle=False) as z:
            tails[tag]=[z['candidate_window_'+str(w)][0].astype(np.float64)[:,arm] for w in range(4)]
    derived=np.load(OUT/'derived_difference_accounting_v1.npz',allow_pickle=False)
    rk=[1.,2.,2.,1.];checks=0;max_error=0.;windows=[]
    def equal(actual,expected):
        nonlocal checks,max_error
        error=abs(actual-expected);max_error=max(max_error,error);checks+=1
        require(error<1e-12,'Independent scalar arithmetic parity')
    def projection(x):
        frames=len(x);cols=len(x[0]);total=math.fsum(v*v for row in x for v in row)/(frames*cols)
        means=[math.fsum(row[j] for row in x)/frames for j in range(cols)]
        ac=math.fsum((row[j]-means[j])**2 for row in x for j in range(cols))/(frames*cols)
        return dict(RMS=math.sqrt(total),AC_RMS=math.sqrt(ac))
    for w,row in enumerate(result['windows']):
        check();a=0 if w==0 else 20;b=30;n=b-a
        arrays={key:[[0.]*24 for _ in range(n)] for key in ('D','H','B','R','end')}
        for i in range(n):
            for j in range(24):
                terms={k:[] for k in ('D','H','B','F32','F64','add')}
                for k in range(50):
                    scale=float(grid[k+1]-grid[k])/6
                    for s,weight in enumerate(rk):
                        index=(w,k,s,a+i,j);v=scale*weight
                        r64=float(new['candidate_residual'][index]);r32=float(old['candidate_residual'][index]);shadow=float(new['candidate_shadow32'][index])
                        d=r64-shadow;h=shadow-r32
                        base=float(new['candidate_base'][index])-float(old['candidate_base'][index])
                        f32=float(old['candidate_field'][index]);f64=float(new['candidate_field'][index])
                        for key,value in [('D',d),('H',h),('B',base),('F32',f32),('F64',f64),('add',f64-f32-d-h-base)]:
                            terms[key].append(v*value)
                sums={k:math.fsum(v) for k,v in terms.items()}
                delta32=float(tails['32'][w][a+i,j]-old['candidate_state'][w,0,0,a+i,j])
                delta64=float(tails['64'][w][a+i,j]-new['candidate_state'][w,0,0,a+i,j])
                independent_rounding=(delta64-sums['F64'])-(delta32-sums['F32'])+sums['add']
                for key,value in [('D',sums['D']),('H',sums['H']),('B',sums['B']),('R',independent_rounding),('end',delta64-delta32)]:
                    arrays[key][i][j]=value
                for key,suffix in [('D','learned'),('H','head_response'),('B','parent_response'),('R','rounding')]:
                    archived=math.fsum(float(v) for v in derived['w'+str(w)+'_'+suffix][:,i,j])
                    equal(arrays[key][i][j],archived)
                equal(arrays['end'][i][j],float(derived['w'+str(w)+'_observed_end'][-1,i,j]))
        for key,field in [('D','learned_direct_integral'),('H','head_input_response_integral'),('B','parent_response_integral'),('R','arithmetic_remainder'),('end','actual_endpoint_increment')]:
            pr=projection(arrays[key]);equal(pr['RMS'],row[field]['RMS']);equal(pr['AC_RMS'],row[field]['AC_RMS'])
        round_ac=projection(arrays['R'])['AC_RMS'];direct_ac=projection(arrays['D'])['AC_RMS']
        windows.append(dict(window=w,independent_roundoff_AC=round_ac,roundoff_AC_over_direct_AC=round_ac/direct_ac,
            parent_AC_over_roundoff_AC=row['parent_response_integral']['AC_RMS']/round_ac))
    derived.close()
    for b in plan['bindings']:require(file_binding(b['path'])==b,'Originals preserved after numerical readback')
    require(not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'No model/checkpoint/trainer')
    check()
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='FSUM_FIELD_DECOMPOSITION_AND_INDEPENDENT_ROUNDOFF_READBACK_PASS',
        scalar_checks=checks,maximum_absolute_error=max_error,windows=windows,
        independent_roundoff_definition='Difference of each actual endpoint displacement minus its own actual-field integral, plus independently integrated field-addition residual',
        new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,CPU_seconds=time.monotonic()-start,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset,bindings=[file_binding(OUT/'result_v1.json'),file_binding(Path(__file__))]))
    print(json.dumps(dict(status='FSUM_READBACK_PASS',checks=checks,max_error=max_error,windows=windows,CPU_seconds=time.monotonic()-start)))


if __name__=='__main__':main()
