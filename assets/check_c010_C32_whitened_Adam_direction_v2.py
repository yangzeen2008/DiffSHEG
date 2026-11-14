"""One closed-form fresh-Adam direction check in symmetric whitened blocks.

No optimizer is instantiated, no parameter is assigned, no AD/model/labels.
Each of4 source checks starts from separate hypothetical zero moments. This
does not simulate a four-source Adam sequence or any finite parameter update.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import file_binding,bounded_json,require,output_sizes

SPECTRUM=ROOT/'logs/c010_C32_split_block_spectrum_20261025'
BASE=ROOT/'logs/c010_C32_split_affine_feasibility_20261025'
OLD=ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z'
TRAIN=ROOT/'logs/c010_C32_resource_ready_20261025T043205Z'
OUT=ROOT/'logs/c010_C32_whitened_fresh_Adam_clipped_v2_20261025'
TERMS=('loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec',
    'loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec')


def read(p):return json.loads(Path(p).read_text('utf-8'))


def freeze():
    s=read(SPECTRUM/'analysis_result_v1.json');a=read(BASE/'analysis_result_v1.json');w=read(OLD/'actual_run/worker_result_v1.json')
    require(s['decision']=='LOCAL_SPECTRUM_COMPARISON_PASS_NOT_QUALITY_OR_TRAINING_ADMISSION','Completed prior spectrum-only comparison')
    t=read(TRAIN/'enabled_protocol_v1.json');require(t['optimizer']['eps']==1e-8 and t['optimizer']['max_grad_norm']==.5,'Original Adam epsilon and clipping')
    bindings=[file_binding(p) for p in (Path(__file__),SPECTRUM/'analysis_result_v1.json',SPECTRUM/'independent_readback_v1.json',
        BASE/'analysis_result_v1.json',OLD/'actual_run/worker_result_v1.json',TRAIN/'enabled_protocol_v1.json')]
    bindings += [s['arrays_binding'],a['arrays_binding'],w['arrays_binding']]
    for b in bindings:require(file_binding(b['path'])==b,'Bound fresh-Adam diagnostic inputs')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_C32_fixed_whitened_fresh_Adam_direction_plan_v2',bindings=bindings,
        spectrum_arrays=s['arrays_binding'],branch_arrays=a['arrays_binding'],original_gradients=w['arrays_binding'],
        parameterization='U=V C with C the unique symmetric positive definite square root of frozen P; zero increments, original features frozen',
        direction='raw=-G_U; Gneg_V=raw C; jointly clip all3096 V coordinates at0.5 using maxnorm/(L2+1e-6); dU=[clipped/(abs(clipped)+eps)] C; no lr or step applied',
        reference='same split affine blocks, hypothetical fresh Adam in unwhitened U coordinates, same eps and unit output RMS budget',
        eps=t['optimizer']['eps'],original_lr=t['optimizer']['learning_rate'],betas=t['optimizer']['betas'],
        max_grad_norm=t['optimizer']['max_grad_norm'],clip_implementation_epsilon=1e-6,
        clipping_position='unwhitened baseline U gradients; whitened candidate V gradients, before fresh Adam moments',
        prior_unclipped_design_binding=file_binding(ROOT/'logs/c010_C32_whitened_fresh_Adam_20261025/frozen_plan_v1.json'),
        prior_unclipped_design_not_executed=True,
        independent_zero_moments_per_source=True,not_four_consecutive_Adam_steps=True,
        square_root_choice_fixed_before_results=True,no_factor_basis_or_gain_search=True,
        gate='all4 total derivatives<0, every original term<=0 and<=fresh-unwhitened-Adam unit-budget derivative, AC fraction improves; any violation STOP',
        scientific_tolerance=0,report_null_parameter_motion_without_clipping=True,
        CPU_seconds=90,RSS_bytes=2<<30,output_bytes=16<<20,
        optimizer_instances=0,new_fields=0,new_AD=0,new_updates=0,new_sampling=0,label_payload_reads=0,
        quality_evaluated=False,default_promotion=False,queued_actions=[]))
    print(json.dumps(dict(status='ONE_FRESH_ADAM_INTERPRETATION_FROZEN',sources=4,new_updates=0)))


def analyze():
    start=time.monotonic()
    import numpy as np
    import psutil
    plan=read(OUT/'frozen_plan_v1.json');peak=0
    def check():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['RSS_bytes'] and not (OUT/'STOP').exists(),'Fresh-Adam CPU scope')
    for b in plan['bindings']:check();require(file_binding(b['path'])==b,'Old arrays/sources changed')
    spectrum=read(SPECTRUM/'analysis_result_v1.json');base=read(BASE/'analysis_result_v1.json')
    roots={};nulls={};root_errors={};vectors={};sources=[];regressions=[];ascents=[]
    with np.load(plan['spectrum_arrays']['path'],allow_pickle=False) as sp,np.load(plan['branch_arrays']['path'],allow_pickle=False) as b,np.load(plan['original_gradients']['path'],allow_pickle=False) as g:
        for block in ('DC','AC'):
            p=sp[block+'_P'];vals,vec=np.linalg.eigh(p);require(vals[0]>0,'Full positive spectral block')
            c=(vec*np.sqrt(vals))@vec.T;err=float(np.linalg.norm(c@c-p)/np.linalg.norm(p));root_errors[block]=err
            require(err<math.sqrt(np.finfo(np.float64).eps),'Unique SPD root reconstructs P')
            roots[block]=c;vectors[block+'_root']=c
            _,_,v=np.linalg.svd(sp[block+'_weighted_features'],full_matrices=False);rank=spectrum['geometry'][block]['rank']
            nulls[block]=np.eye(p.shape[0])-v[:rank].T@v[:rank]
        for source in base['sources']:
            check();i=source['source_index'];dc=np.column_stack((b[f'source{i}_direction0'],b[f'source{i}_direction1']));ac=b[f'source{i}_direction2']
            raw=dict(DC=dc,AC=ac);directions={};null_fractions={}
            for scheme in ('fresh_unwhitened','fresh_symmetric_whitened'):
                directions[scheme]={};null_fractions[scheme]={}
                negatives={block:value if scheme=='fresh_unwhitened' else value@roots[block] for block,value in raw.items()}
                norm=math.sqrt(sum(float(np.sum(value*value)) for value in negatives.values()))
                clip=min(1.,plan['max_grad_norm']/(norm+plan['clip_implementation_epsilon']))
                for block,value in raw.items():
                    negative=negatives[block]*clip
                    direction=negative/(np.abs(negative)+plan['eps'])
                    if scheme=='fresh_symmetric_whitened':direction=direction@roots[block]
                    directions[scheme][block]=direction
                    null_fractions[scheme][block]=float(np.sum((direction@nulls[block])**2)/np.sum(direction**2))
                    vectors[f'source{i}_{scheme}_{block}_parameter_direction']=direction
            measures={}
            for scheme in directions:
                values=[];dc_values=[];ac_values=[]
                for case in source['cases']:
                    key=f"r{i}_d{case['draw']}";mask=b[key+'_mask'];fd=sp[key+'_DC_features'];fa=sp[key+'_AC_features']
                    vd=fd@directions[scheme]['DC'].T;va=fa@directions[scheme]['AC'].T
                    values.append((key,mask,vd+va));dc_values.append(vd);ac_values.append(va)
                budget=math.sqrt(sum(float(np.mean(value[mask]**2)) for _,mask,value in values)/8);require(budget>0,'Finite fresh-Adam ray')
                slopes={k:0. for k in TERMS};total=dcenergy=acenergy=0.
                for (key,mask,value),vd,va in zip(values,dc_values,ac_values):
                    v=value/budget;vectors[key+'_'+scheme+'_unit_output']=v
                    total+=float(np.sum(b[key+'_gradient']*v))/8
                    dcenergy+=float(np.mean((vd[mask]/budget)**2))/8;acenergy+=float(np.mean((va[mask]/budget)**2))/8
                    for term in TERMS:slopes[term]+=float(np.sum(g[key+'_term_'+term][0]*v))/8
                require(abs(dcenergy+acenergy-1)<1e-9 and abs(sum(slopes.values())-total)<1e-6+1e-5*abs(total),'Unit budget and nine-term closure')
                gradient_values={block:value if scheme=='fresh_unwhitened' else value@roots[block] for block,value in raw.items()}
                gradient_norm=math.sqrt(sum(float(np.sum(value*value)) for value in gradient_values.values()))
                clip=min(1.,plan['max_grad_norm']/(gradient_norm+plan['clip_implementation_epsilon']))
                measures[scheme]=dict(raw_output_RMS=budget,total_derivative=total,term_derivatives=slopes,
                    preclip_L2=gradient_norm,clip_coefficient=clip,
                    DC_response_energy=dcenergy,AC_response_energy=acenergy,null_parameter_direction_fractions=null_fractions[scheme])
            a=measures['fresh_unwhitened'];c=measures['fresh_symmetric_whitened']
            for term in TERMS:
                delta=c['term_derivatives'][term]-a['term_derivatives'][term]
                if delta>0:regressions.append(dict(source_index=i,term=term,baseline=a['term_derivatives'][term],candidate=c['term_derivatives'][term],delta=delta))
                if c['term_derivatives'][term]>0:ascents.append(dict(source_index=i,term=term,derivative=c['term_derivatives'][term]))
            sources.append(dict(source_index=i,measures=measures,AC_fraction_increased=c['AC_response_energy']>a['AC_response_energy']))
        with (OUT/'analytic_fresh_Adam_directions_v1.npz').open('xb') as f:np.savez_compressed(f,**vectors)
    failed=bool(regressions or ascents or any(not x['AC_fraction_increased'] or x['measures']['fresh_symmetric_whitened']['total_derivative']>=0 for x in sources))
    for b in plan['bindings']:check();require(file_binding(b['path'])==b,'Old failure/inputs/scores preserved')
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No optimizer/model/framework')
    check()
    result=dict(status='COMPLETE_ONE_ANALYTIC_FRESH_ADAM_DIRECTION_COMPARISON',
        decision='FRESH_ADAM_ORIGINAL_TERM_TRADEOFF_STOP' if failed else 'LOCAL_FRESH_ADAM_COMPARISON_PASS_NOT_TRAINING_OR_QUALITY_ADMISSION',
        sources=sources,root_reconstruction_relative_errors=root_errors,comparative_regressions=regressions,outright_term_ascent=ascents,
        actual_Adam_step_executed=False,optimizer_instances=0,old_Adam_moments_restored=False,
        no_multi_step_or_finite_motion_claim=True,new_fields=0,new_AD=0,new_updates=0,new_sampling=0,label_payload_reads=0,
        original_quality_STOP_preserved=True,default_promotion=False,queued_actions=[],
        CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak,
        arrays_binding=file_binding(OUT/'analytic_fresh_Adam_directions_v1.npz'),plan_binding=file_binding(OUT/'frozen_plan_v1.json'))
    size,_=output_sizes(OUT);require(size+len(json.dumps(result).encode('utf8'))+8192<plan['output_bytes'],'Fresh-Adam output reserve')
    bounded_json(OUT/'analysis_result_v1.json',result)
    print(json.dumps({k:result[k] for k in ('decision','comparative_regressions','outright_term_ascent','CPU_seconds')}))
    print(json.dumps([dict(source=x['source_index'],reference_AC=x['measures']['fresh_unwhitened']['AC_response_energy'],whitened_AC=x['measures']['fresh_symmetric_whitened']['AC_response_energy'],
        reference_total=x['measures']['fresh_unwhitened']['total_derivative'],whitened_total=x['measures']['fresh_symmetric_whitened']['total_derivative'],
        null_fractions=x['measures']['fresh_symmetric_whitened']['null_parameter_direction_fractions']) for x in sources]))


def verify():
    start=time.monotonic()
    import numpy as np
    plan=read(OUT/'frozen_plan_v1.json');r=read(OUT/'analysis_result_v1.json')
    require(file_binding(r['arrays_binding']['path'])==r['arrays_binding'],'Bound analytic Adam arrays')
    root_errors={};signs=0;maxerror=0.;slopes=0
    with np.load(plan['spectrum_arrays']['path'],allow_pickle=False) as sp,np.load(plan['branch_arrays']['path'],allow_pickle=False) as b,np.load(r['arrays_binding']['path'],allow_pickle=False) as a,np.load(plan['original_gradients']['path'],allow_pickle=False) as g:
        for block in ('DC','AC'):
            p=sp[block+'_P'];u,s,vt=np.linalg.svd(p);root=(u*np.sqrt(s))@vt
            root_errors[block]=float(np.linalg.norm(root-a[block+'_root'])/np.linalg.norm(root));require(root_errors[block]<1e-9,'Independent SVD positive-root check')
        for source in r['sources']:
            i=source['source_index'];raw=dict(DC=np.column_stack((b[f'source{i}_direction0'],b[f'source{i}_direction1'])),AC=b[f'source{i}_direction2'])
            for scheme in ('fresh_unwhitened','fresh_symmetric_whitened'):
                negatives={block:value if scheme=='fresh_unwhitened' else value@a[block+'_root'] for block,value in raw.items()}
                norm=math.sqrt(sum(float(np.sum(value*value)) for value in negatives.values()))
                clip=min(1.,plan['max_grad_norm']/(norm+plan['clip_implementation_epsilon']))
                for block in ('DC','AC'):
                    x=negatives[block]*clip
                    # Explicit first moments / second moments with bias correction, not the sign simplification.
                    beta1,beta2=plan['betas'];m=(1-beta1)*x;v=(1-beta2)*x*x
                    expected=(m/(1-beta1))/(np.sqrt(v/(1-beta2))+plan['eps'])
                    if scheme=='fresh_symmetric_whitened':expected=expected@a[block+'_root']
                    saved=a[f'source{i}_{scheme}_{block}_parameter_direction'];error=float(np.max(np.abs(expected-saved)));maxerror=max(maxerror,error);signs+=expected.size
                    require(np.allclose(expected,saved,rtol=1e-11,atol=1e-11),'Bias-corrected Adam formula equals saved direction')
                scheme_r=source['measures'][scheme];computed={k:[] for k in TERMS};budgets=[]
                for draw in range(8):
                    key=f'r{i}_d{draw}';direction=a[key+'_'+scheme+'_unit_output'].tolist();mask=b[key+'_mask'].tolist()
                    budgets.append(math.fsum(x*x for t,row in enumerate(direction) if mask[t] for x in row)/(sum(mask)*24))
                    for term in TERMS:
                        gradient=g[key+'_term_'+term][0].tolist();computed[term].append(math.fsum(x*y for row1,row2 in zip(gradient,direction) for x,y in zip(row1,row2)))
                require(abs(math.fsum(budgets)/8-1)<1e-11,'Independent fresh-Adam unit budget')
                for term in TERMS:
                    value=math.fsum(computed[term])/8;accepted=scheme_r['term_derivatives'][term]
                    require(abs(value-accepted)<1e-9+1e-11*abs(accepted),'Independent fresh-Adam term derivative');slopes+=1
    for b in plan['bindings']:require(file_binding(b['path'])==b,'All original files unchanged')
    require(time.monotonic()-start<90 and 'torch' not in sys.modules,'CPU-only Adam readback bound')
    bounded_json(OUT/'independent_readback_v1.json',dict(status='CLOSED_FORM_ADAM_AND_LOSS_DIRECTION_READBACK_PASS',
        symmetric_root_relative_errors=root_errors,parameter_direction_elements=signs,max_parameter_direction_difference=maxerror,
        original_loss_derivatives=slopes,CPU_seconds=time.monotonic()-start,
        actual_Adam_steps=0,new_updates=0,new_fields=0,new_AD=0,analysis_binding=file_binding(OUT/'analysis_result_v1.json')))
    print(json.dumps(dict(status='ADAM_DIRECTION_READBACK_PASS',parameter_elements=signs,term_derivatives=slopes,max_difference=maxerror)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ('freeze','analyze','verify'):g.add_argument('--'+mode,action='store_true')
    a=p.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:verify()
