"""Independent CPU-only readback of one finished C32 derivative worker.

Preserves its original scorer STOP. Float64 DC/AC projections are recomputed
from saved float32 gradients; GPU projection differences are bounded explicitly.
No model, Torch, AD, weights mutation, sampling, or label payload access.
"""
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_C32_DC_AC_diagnostic_v1 as D
from utils.c010_es_owned_process import file_binding,bounded_json,require,Identity,output_sizes

ATTEMPT=ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z'
OUT=ATTEMPT/'independent_CPU_readback_v1'
read=D.read


def main():
    start=time.monotonic()
    import numpy as np
    import psutil
    process=psutil.Process();peak=0
    def check():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        require(time.monotonic()-start<90 and peak<2<<30 and not (OUT/'STOP').exists(),'Independent CPU90seconds/2GiB')
    p=D.load(ATTEMPT/'enabled_protocol_v1.json');D.sources_check(p);root=ATTEMPT/'actual_run'
    worker=read(root/'worker_result_v1.json');life=read(root/'lifecycle_v1.json');token=read(root/'owner_token_v1.json')
    require(worker['failure'] is None and worker['fields']==32 and worker['AD_requests']==448
            and worker['VJP_requests']==384 and worker['JVP_requests']==64 and worker['updates']==worker['optimizer_instances']==0
            and worker['old_bridge_reproduced'] and worker['head_parents_unchanged'],'Actual complete zero-update worker')
    require(worker['protocol_sha256']==D.digest(p) and worker['attempt_nonce']==token['nonce'],'Exact original diagnostic')
    require(life['resources_closed'] and not life['remaining_job_PIDs'] and life['failure']['message']=='Owned scorer exited with 1','Preserve original scorer failure and cleanup')
    require(not Identity(**token['owner']).alive() and read(root/'watchdog_receipt_v1.json')['reason'] is None,'Original owner gone and watchdog clean')
    for mode in ('worker','scorer'):
        receipt=read(root/(mode+'_owner_receipt_v1.json'))
        require(not Identity(**receipt['child']).alive() and not receipt['kernel_job_remaining'],'Exact old stage exited')
    bindings=[file_binding(root/name) for name in ('owner_token_v1.json','worker_result_v1.json','lifecycle_v1.json',
        'worker_owner_receipt_v1.json','scorer_owner_receipt_v1.json','scorer_stderr.txt','watchdog_receipt_v1.json')]
    bindings+=[worker['arrays_binding'],file_binding(__file__),file_binding(ATTEMPT/'enabled_protocol_v1.json')]
    for b in bindings:require(file_binding(b['path'])==b,'Before-payload CPU input binding')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_CPU_plan_v1.json',dict(status='FROZEN_AFTER_ROUNDING_ERROR_LOCALIZATION_BEFORE_FULL_CPU_SUMMARY',
        bindings=bindings,CPU_seconds=90,RSS_bytes=2<<30,output_bytes=8<<20,
        projection='float64 temporal mean across34; secondary actual free suffix of14/34 frames with known-prefix contribution preserved',
        roundoff='u=2^-24,gamma34=34u/(1-34u); DC bound gamma34*mean(abs(g)); AC also includes float32 subtraction roundoff',
        independent_analytic_JVP_and_VJP=True,original_scorer_STOP_must_remain=True,
        new_fields=0,new_AD=0,new_updates=0,new_sampling=0,label_reads=0))
    u=2**-24;gamma=34*u/(1-34*u);sources=[];worst=0.;ratios=[];jvp_errors=[];vjp_errors=[];checked=0
    def vjp(x,head,g):
        w1,b1,w2,b2=head;h=x@w1.T+b1;s=1/(1+np.exp(-h));a=h*s
        dh=(g@w2)*s*(1+h*(1-s))
        return [np.einsum('bto,bti->oi',dh,x),dh.sum(axis=(0,1)),np.einsum('bto,bti->oi',g,a),g.sum(axis=(0,1))]
    with np.load(worker['arrays_binding']['path'],allow_pickle=False) as z:
        head=[z['head_'+str(k)].astype(np.float64) for k in range(4)]
        past=[z['past_direction_'+str(k)].astype(np.float64) for k in range(4)]
        for row in worker['source_results']:
            check();source=row['source_index'];cases=[];param_total=[];param_dc=[]
            direction=[z[f'source{source}_negative_gradient_{k}'].astype(np.float64) for k in range(4)]
            for case in row['cases']:
                check();prefix=case['prefix'];g=z[prefix+'_gout'].astype(np.float64);gd=g.mean(axis=1,keepdims=True);ga=g-gd
                x=z[prefix+'_hidden'].astype(np.float64)
                dcerr=gamma*np.mean(np.abs(g),axis=1,keepdims=True)
                acerr=dcerr+u/(1-u)*(np.abs(g)+np.abs(gd)+dcerr)
                dc_energy=float(np.sum(np.broadcast_to(gd,g.shape)**2));ac_energy=float(np.sum(ga**2))
                known=case['known_prefix_frames'];require(known in (0,20),'Original contiguous prefix support')
                free=g[:,known:];free_dc=free.mean(axis=1,keepdims=True);free_ac=free-free_dc
                free_dc_energy=float(np.sum(np.broadcast_to(free_dc,free.shape)**2));free_ac_energy=float(np.sum(free_ac**2))
                param_total.append(vjp(x,head,g));param_dc.append(vjp(x,head,np.broadcast_to(gd,g.shape)))
                term={}
                for key in p['original_terms']:
                    a=z[prefix+'_term_'+key].astype(np.float64);b=a.mean(axis=1,keepdims=True)
                    term[key]=dict(DC_energy=float(np.sum(np.broadcast_to(b,a.shape)**2)),AC_energy=float(np.sum((a-b)**2)))
                dirs={}
                for name,d in (('negative_source_gradient',direction),('past_31_32_direction',past)):
                    actual=z[prefix+'_JVP_'+name].astype(np.float64);expected=D.analytic_jvp(np,x,head,d)
                    jvp_errors.append(float(np.max(np.abs(expected-actual))))
                    require(np.allclose(expected,actual,rtol=2e-4,atol=2e-7),'Independent analytic NumPy JVP')
                    measured=case['directions'][name];exact={}
                    for key,a,e in (('DC_derivative',gd,dcerr),('AC_derivative',ga,acerr),('total_derivative',g,np.zeros_like(g))):
                        value=float(np.sum(a*actual));error=abs(value-measured[key]);worst=max(worst,error)
                        # The tiny double-reduction allowance is relative to the absolute dot-product sum, never its cancellation-prone signed value.
                        bound=float(np.sum(np.broadcast_to(e,g.shape)*np.abs(actual)))+1e-10*(1+float(np.sum(np.abs(a*actual))))
                        require(error<=bound,'Explicit projection-rounding envelope');ratios.append(error/bound);checked+=1;exact[key]=value
                    known_derivative=float(np.sum(g[:,:known]*actual[:,:known]));jfree=actual[:,known:]
                    exact.update(response_DC_energy=float(np.mean(actual.mean(axis=1,keepdims=True)**2)),
                        response_total_energy=float(np.mean(actual**2)),known_prefix_derivative=known_derivative,
                        free_DC_derivative=float(np.sum(free_dc*jfree)),free_AC_derivative=float(np.sum(free_ac*jfree)),
                        term_derivatives={key:float(np.sum(z[prefix+'_term_'+key].astype(np.float64)*actual)) for key in p['original_terms']})
                    require(abs(exact['DC_derivative']+exact['AC_derivative']-exact['total_derivative'])<1e-10,'Float64 signed split closure')
                    require(abs(known_derivative+exact['free_DC_derivative']+exact['free_AC_derivative']-exact['total_derivative'])<1e-10,'Actual prefix/free signed closure')
                    dirs[name]=exact
                cases.append(dict(draw=case['draw'],known_prefix_frames=known,DC_energy=dc_energy,AC_energy=ac_energy,
                    free_DC_energy=free_dc_energy,free_AC_energy=free_ac_energy,known_gradient_squared_L2=float(np.sum(g[:,:known]**2)),
                    terms=term,directions=dirs))
            avg=lambda values:[sum(v[k] for v in values)/8 for k in range(4)]
            total=avg(param_total);dcparam=avg(param_dc);acparam=[a-b for a,b in zip(total,dcparam)]
            for label,values in (('total',total),('DC',dcparam),('AC',acparam)):
                for k,value in enumerate(values):
                    old=z[f'source{source}_parameter_{label}_{k}'].astype(np.float64)
                    vjp_errors.append(float(np.max(np.abs(value-old))))
                    require(np.allclose(value,old,rtol=1e-4,atol=2e-5),'Independent analytic NumPy mapped VJP')
            dc=sum(c['DC_energy'] for c in cases);ac=sum(c['AC_energy'] for c in cases)
            dirs={}
            for name in ('negative_source_gradient','past_31_32_direction'):
                keys=('total_derivative','DC_derivative','AC_derivative','response_DC_energy','response_total_energy',
                    'known_prefix_derivative','free_DC_derivative','free_AC_derivative')
                r={k:sum(c['directions'][name][k] for c in cases)/8 for k in keys}
                r.update(response_DC_energy_fraction=r['response_DC_energy']/r['response_total_energy'],
                    signed_DC_share=None if r['total_derivative']==0 else r['DC_derivative']/r['total_derivative'],
                    signed_AC_share=None if r['total_derivative']==0 else r['AC_derivative']/r['total_derivative'],
                    term_derivatives={key:sum(c['directions'][name]['term_derivatives'][key] for c in cases)/8 for key in p['original_terms']})
                dirs[name]=r
            free_summary=[]
            for known in (0,20):
                selected=[c for c in cases if c['known_prefix_frames']==known]
                if not selected:continue
                a=sum(c['free_DC_energy'] for c in selected);b=sum(c['free_AC_energy'] for c in selected)
                free_summary.append(dict(known_prefix_frames=known,cases=len(selected),free_frames=34-known,
                    DC_energy_fraction=a/(a+b),DC_to_AC_per_degree_RMS=math.sqrt((33-known)*a/b),
                    known_gradient_squared_L2=sum(c['known_gradient_squared_L2'] for c in selected)))
            norm=math.sqrt(sum(float(np.sum(a*a)) for a in total))
            require(abs(dirs['negative_source_gradient']['total_derivative']+norm)<1e-4+1e-5*norm,'Independent full source chain rule')
            terms={}
            for key in p['original_terms']:
                a=sum(c['terms'][key]['DC_energy'] for c in cases);b=sum(c['terms'][key]['AC_energy'] for c in cases)
                terms[key]=dict(squared_L2_mean=(a+b)/8,DC_energy_fraction=None if a+b==0 else a/(a+b),DC_to_AC_per_degree_RMS=None if b==0 else math.sqrt(33*a/b))
            sources.append(dict(source_index=source,DC_energy_fraction=dc/(dc+ac),AC_energy_fraction=ac/(dc+ac),
                DC_to_AC_per_degree_RMS=math.sqrt(33*dc/ac),parameter_gradient_L2=norm,
                parameter_DC_L2=math.sqrt(sum(float(np.sum(a*a)) for a in dcparam)),
                parameter_AC_L2=math.sqrt(sum(float(np.sum(a*a)) for a in acparam)),
                parameter_DC_AC_dot=sum(float(np.sum(a*b)) for a,b in zip(dcparam,acparam)),
                free_support=free_summary,terms=terms,directions=dirs,cases=cases))
    for b in bindings:check();require(file_binding(b['path'])==b,'Original failure/inputs unchanged')
    D.sources_check(p);require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No framework/model import')
    check()
    result=dict(status='INDEPENDENT_CPU_DERIVATIVE_READBACK_COMPLETE_ORIGINAL_SCORER_STOP_PRESERVED',sources=sources,
        original_actual_fields=32,original_actual_VJP_requests=384,original_actual_JVP_requests=64,
        new_CPU_fields=0,new_CPU_AD=0,new_CPU_updates=0,new_sampling=0,label_payload_reads=0,
        rounding_checks=checked,maximum_projection_derivative_absolute_difference=worst,
        maximum_fraction_of_rounding_envelope=max(ratios),analytic_JVP_checks=len(jvp_errors),
        maximum_analytic_JVP_difference=max(jvp_errors),mapped_parameter_blocks_checked=len(vjp_errors),maximum_analytic_VJP_difference=max(vjp_errors),
        CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak,original_resources_closed=True,
        original_scorer_STOP_preserved=True,no_original_completion_created=not (root/'completion_v1.json').exists(),
        quality_evaluated=False,default_promotion=False,queued_actions=[],input_plan_binding=file_binding(OUT/'frozen_CPU_plan_v1.json'))
    bounded_json(OUT/'readback_result_v1.json',result)
    total,logs=output_sizes(OUT);require(total<8<<20,'Independent CPU output8MiB')
    print(json.dumps({k:result[k] for k in ('status','rounding_checks','maximum_projection_derivative_absolute_difference','maximum_fraction_of_rounding_envelope','maximum_analytic_JVP_difference','maximum_analytic_VJP_difference','CPU_seconds')}))
    print(json.dumps([dict(source=r['source_index'],DC_fraction=r['DC_energy_fraction'],per_degree_ratio=r['DC_to_AC_per_degree_RMS'],free_support=r['free_support'],directions=r['directions']) for r in sources]))


if __name__=='__main__':main()
