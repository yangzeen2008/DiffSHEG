"""Rounding-only proxy of the already fixed clipped fresh-Adam rule.

No alternative optimizer/scale, field calls, AD, parameter updates or labels.
Tests cached matrices/gradients/affine arithmetic, not GPU or sampler execution.
"""
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import file_binding,bounded_json,require

BASE=ROOT/'logs/c010_C32_whitened_fresh_Adam_clipped_v2_20261025'
SPECTRUM=ROOT/'logs/c010_C32_split_block_spectrum_20261025'
OUT=BASE/'FP32_cached_roundtrip_v1'


def read(p):return json.loads(Path(p).read_text('utf-8'))


def main():
    start=time.monotonic()
    import numpy as np
    import psutil
    peak=0
    def check():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        require(time.monotonic()-start<90 and peak<2<<30,'FP32 cached proxy90seconds/2GiB')
    plan=read(BASE/'frozen_plan_v1.json');result=read(BASE/'analysis_result_v1.json');s=read(SPECTRUM/'analysis_result_v1.json')
    require(result['decision']=='LOCAL_FRESH_ADAM_COMPARISON_PASS_NOT_TRAINING_OR_QUALITY_ADMISSION','Same fixed clipped rule')
    bindings=[file_binding(p) for p in (Path(__file__),BASE/'frozen_plan_v1.json',BASE/'analysis_result_v1.json',SPECTRUM/'analysis_result_v1.json')]
    bindings+=[plan['spectrum_arrays'],plan['branch_arrays'],plan['original_gradients'],result['arrays_binding']]
    for b in bindings:require(file_binding(b['path'])==b,'Same cached FP32 inputs')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'fixed_precision_scope_v1.json',dict(bindings=bindings,
        scope='quantize cached feature geometry/gradients and symmetric root; clipped Adam/affine ops float32; compare unit RMS rays and strict original gates',
        relative_error_gate='sqrt(eps32)',gate_classifications_must_match=True,
        no_GPU_or_original_hidden_SiLU_replay=True,no_new_candidate_or_epsilon_choice=True,new_fields=0,new_AD=0,new_updates=0))
    roots={};sources=[];fail=[]
    with np.load(plan['spectrum_arrays']['path'],allow_pickle=False) as sp,np.load(plan['branch_arrays']['path'],allow_pickle=False) as b,np.load(plan['original_gradients']['path'],allow_pickle=False) as g,np.load(result['arrays_binding']['path'],allow_pickle=False) as saved:
        for block in ('DC','AC'):
            a=sp[block+'_weighted_features'].astype(np.float32).astype(np.float64)
            _,sigma,vt=np.linalg.svd(a,full_matrices=False);rank=s['geometry'][block]['rank'];v=vt[:rank].T;kappa=float(np.sum(a*a))/rank
            c=(v/sigma[:rank])@v.T+(np.eye(a.shape[1])-v@v.T)/math.sqrt(kappa)
            roots[block]=c.astype(np.float32)
        for source in result['sources']:
            check();i=source['source_index'];raw=dict(DC=np.column_stack((b[f'source{i}_direction0'],b[f'source{i}_direction1'])).astype(np.float32),AC=b[f'source{i}_direction2'].astype(np.float32))
            measures={}
            for scheme in ('fresh_unwhitened','fresh_symmetric_whitened'):
                negative={block:value if scheme=='fresh_unwhitened' else value@roots[block] for block,value in raw.items()}
                norm=np.sqrt(sum(np.sum(x*x,dtype=np.float32) for x in negative.values()),dtype=np.float32)
                clip=np.minimum(np.float32(1),np.float32(plan['max_grad_norm'])/(norm+np.float32(plan['clip_implementation_epsilon'])))
                d={}
                for block,x in negative.items():
                    x=x*clip;value=x/(np.abs(x)+np.float32(plan['eps']))
                    d[block]=value if scheme=='fresh_unwhitened' else value@roots[block]
                directions=[]
                for draw in range(8):
                    key=f'r{i}_d{draw}';fd=sp[key+'_DC_features'].astype(np.float32);fa=sp[key+'_AC_features'].astype(np.float32)
                    value=(fd@d['DC'].T+fa@d['AC'].T).astype(np.float64)
                    directions.append((key,b[key+'_mask'],value))
                budget=math.sqrt(sum(float(np.mean(value[mask]**2)) for key,mask,value in directions)/8)
                errors=[];slopes={term:0. for term in source['measures'][scheme]['term_derivatives']}
                for key,mask,value in directions:
                    unit=value/budget;reference=saved[key+'_'+scheme+'_unit_output']
                    errors.append(float(np.mean((unit[mask]-reference[mask])**2)))
                    for term in slopes:slopes[term]+=float(np.sum(g[key+'_term_'+term][0]*unit))/8
                error=math.sqrt(sum(errors)/8)
                if error>math.sqrt(np.finfo(np.float32).eps):fail.append(f'source{i}_{scheme}_direction_error')
                measures[scheme]=dict(unit_direction_relative_error=error,term_derivatives=slopes)
            for term in measures['fresh_unwhitened']['term_derivatives']:
                old=result['sources'][i]['measures']['fresh_symmetric_whitened']['term_derivatives'][term]-result['sources'][i]['measures']['fresh_unwhitened']['term_derivatives'][term]
                new=measures['fresh_symmetric_whitened']['term_derivatives'][term]-measures['fresh_unwhitened']['term_derivatives'][term]
                if (old>0)!=(new>0):fail.append(f'source{i}_{term}_comparative_gate_changed')
                if (result['sources'][i]['measures']['fresh_symmetric_whitened']['term_derivatives'][term]>0)!=(measures['fresh_symmetric_whitened']['term_derivatives'][term]>0):fail.append(f'source{i}_{term}_ascent_gate_changed')
            sources.append(dict(source_index=i,measures=measures))
    for binding in bindings:check();require(file_binding(binding['path'])==binding,'Precision check did not mutate inputs')
    require('torch' not in sys.modules,'No GPU/framework/optimizer');check()
    r=dict(status='FP32_CACHED_CLIPPED_ADAM_PROXY_PASS' if not fail else 'FP32_CACHED_CLIPPED_ADAM_PROXY_STOP',
        failures=fail,sources=sources,relative_error_budget=math.sqrt(np.finfo(np.float32).eps),
        CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak,
        not_GPU_or_sampler_or_hidden_recompute_validation=True,actual_Adam_steps=0,new_fields=0,new_AD=0,new_updates=0,
        original_quality_STOP_preserved=True,default_promotion=False,queued_actions=[])
    bounded_json(OUT/'precision_result_v1.json',r)
    print(json.dumps(dict(status=r['status'],failures=fail,errors=[{name:x['unit_direction_relative_error'] for name,x in s['measures'].items()} for s in sources])))


if __name__=='__main__':main()
