"""CPU closed-form contrast: output gradient -> single-head -> mean-head.

Uses already verified hidden/head/gradient arrays only. No neural-field calls,
autograd, labels, weight updates or deployed motion candidates.
"""
import ast
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_C32_DC_AC_diagnostic_v1 as D
from utils.c010_es_owned_process import file_binding,bounded_json,require

BASE=ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z'
OUT=BASE/'cached_mapping_comparison_v1'


def main():
    start=time.monotonic()
    import numpy as np
    import psutil
    peak=0
    def check():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        require(time.monotonic()-start<90 and peak<2<<30,'CPU mapping90seconds/2GiB')
    root=BASE/'actual_run';w=D.read(root/'worker_result_v1.json');r=D.read(BASE/'independent_CPU_readback_v1/readback_result_v1.json')
    audit=ROOT/'assets/audit_c010_C32_DC_AC_saved_v1.py'
    plan=D.read(BASE/'independent_CPU_readback_v1/frozen_CPU_plan_v1.json')
    require(file_binding(audit) in plan['bindings'] and r['analytic_JVP_checks']==64
            and r['mapped_parameter_blocks_checked']==48,'Previously checked real cached head math')
    bindings=[file_binding(p) for p in (audit,Path(__file__),root/'worker_result_v1.json',BASE/'independent_CPU_readback_v1/readback_result_v1.json')]+[w['arrays_binding']]
    for b in bindings:require(file_binding(b['path'])==b,'Verified cached inputs')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'fixed_CPU_scope_v1.json',dict(bindings=bindings,
        question='Is DC concentration present for each individual JJTg, or only after averaging eight parameter gradients?',
        cases=32,source_groups=4,projection='same full34 DC; free14/34 suffix sensitivity separately',
        head_math='reuse analytic VJP source checked on actual32 gradients and analytic JVP checked on64 actual tangents',
        new_fields=0,new_AD=0,new_updates=0,new_sampling=0,label_reads=0,CPU_seconds=90,RSS_bytes=2<<30))
    node=next(n for n in ast.walk(ast.parse(audit.read_text('utf-8'))) if isinstance(n,ast.FunctionDef) and n.name=='vjp')
    ns=dict(np=np);exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(audit),'exec'),ns)
    vjp=ns['vjp'];sources=[]
    def fraction(a):
        total=float(np.mean(a*a));require(total>0,'Nonzero descriptive direction')
        return float(np.mean(a.mean(axis=1,keepdims=True)**2))/total
    with np.load(w['arrays_binding']['path'],allow_pickle=False) as z:
        head=[z['head_'+str(k)].astype(np.float64) for k in range(4)]
        for source in w['source_results']:
            rows=[]
            for c in source['cases']:
                check();prefix=c['prefix'];g=z[prefix+'_gout'].astype(np.float64);x=z[prefix+'_hidden'].astype(np.float64)
                gp=vjp(x,head,g);norm=math.sqrt(sum(float(np.sum(a*a)) for a in gp));require(norm>0,'Individual nonzero gradient')
                single=D.analytic_jvp(np,x,head,[-a/norm for a in gp])
                batch=z[prefix+'_JVP_negative_source_gradient'].astype(np.float64);known=c['known_prefix_frames']
                rows.append(dict(draw=c['draw'],known_prefix_frames=known,
                    output_gradient_DC_fraction=fraction(g),single_parameter_gradient_JVP_DC_fraction=fraction(single),
                    batch_parameter_gradient_JVP_DC_fraction=fraction(batch),
                    free_output_gradient_DC_fraction=fraction(g[:,known:]),
                    free_single_parameter_gradient_JVP_DC_fraction=fraction(single[:,known:]),
                    free_batch_parameter_gradient_JVP_DC_fraction=fraction(batch[:,known:]),
                    individual_loss_directional_derivative=float(np.sum(g*single)),parameter_gradient_norm=norm))
                require(abs(rows[-1]['individual_loss_directional_derivative']+norm)<1e-9+1e-9*norm,'Exact analytic single-example chain rule')
            keys=[k for k in rows[0] if k.endswith('_fraction')]
            sources.append(dict(source_index=source['source_index'],cases=rows,
                median_fractions={k:float(np.median([c[k] for c in rows])) for k in keys},
                single_more_DC_than_output=sum(c['single_parameter_gradient_JVP_DC_fraction']>c['output_gradient_DC_fraction'] for c in rows),
                free_single_more_DC_than_output=sum(c['free_single_parameter_gradient_JVP_DC_fraction']>c['free_output_gradient_DC_fraction'] for c in rows)))
    for b in bindings:require(file_binding(b['path'])==b,'Read-only cached inputs unchanged')
    require('torch' not in sys.modules,'No framework/AD import');check()
    result=dict(status='COMPLETE_CACHED_ANALYTIC_MAPPING_CONTRAST_NOT_CAPACITY_OR_QUALITY_PROOF',sources=sources,
        new_fields=0,new_AD=0,new_updates=0,new_sampling=0,label_reads=0,CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak,
        limitation='Each tested JJTg direction is local to the current head/hidden/gradient; not an audit of every parameter direction or architecture capacity.',
        original_scorer_STOP_preserved=True,default_promotion=False,queued_actions=[])
    bounded_json(OUT/'mapping_result_v1.json',result)
    print(json.dumps([dict(source=x['source_index'],medians=x['median_fractions'],single_more_DC_than_output=x['single_more_DC_than_output'],free_single_more_DC_than_output=x['free_single_more_DC_than_output']) for x in sources]))


if __name__=='__main__':main()
