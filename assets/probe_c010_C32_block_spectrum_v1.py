"""One cached positive block spectrum preconditioner, no model or training.

Resolved feature modes use inverse squared singular values; null modes retain
the prior scalar preconditioner. Full parameter freedom remains. Numerical
stability and original-term comparisons are separate gates; no ridge/search.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import file_binding,bounded_json,require,output_sizes

SCALE=ROOT/'logs/c010_C32_split_geometry_scale_20261025'
BRANCH=ROOT/'logs/c010_C32_split_affine_feasibility_20261025'
OLD=ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z'
OUT=ROOT/'logs/c010_C32_split_block_spectrum_20261025'
TERMS=('loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec',
    'loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec')


def read(p):return json.loads(Path(p).read_text('utf-8'))


def freeze():
    old=read(SCALE/'analysis_result_v1.json');h=read(SCALE/'final_handoff_v1.json')
    require(old['decision']=='LOCAL_SCALE_COMPARISON_PASS_NOT_QUALITY_OR_TRAINING_ADMISSION' and h['old_quality_STOP_preserved'],'Completed single scalar baseline')
    branch=read(BRANCH/'analysis_result_v1.json');worker=read(OLD/'actual_run/worker_result_v1.json')
    bindings=[file_binding(p) for p in (Path(__file__),SCALE/'analysis_result_v1.json',SCALE/'scalar_readback_v1.json',
        SCALE/'final_handoff_v1.json',BRANCH/'analysis_result_v1.json',BRANCH/'final_handoff_v1.json',OLD/'actual_run/worker_result_v1.json')]
    bindings += [branch['arrays_binding'],worker['arrays_binding']]
    for b in bindings:require(file_binding(b['path'])==b,'Frozen spectral input')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_C32_one_block_spectrum_plan_v1',bindings=bindings,
        branch_arrays=branch['arrays_binding'],original_gradients=worker['arrays_binding'],cases=32,sources=4,
        geometry='all32 actual free-frame feature rows /sqrt(n_free); DC bias column included',
        rule='P=Vr diag(1/sr^2) Vr.T + (I-Vr Vr.T)/kappa; kappa=trace/rank from same block',
        rank='eps64*max(shape)*sigma_max; no rank/lambda/ridge/gain selection',
        nullspace_policy='retain inverse-kappa scalar on every unresolved parameter direction; square full-rank P, no removed freedom',
        numerical_gates=dict(positive_definite_all_blocks=True,whitening_relative_residual_max='sqrt(eps64)',
            quantization_rank_gap='2*norm(A_float32-A_float64,2)<minimum_kept_sigma',
            quantized_cached_direction_relative_error_max='sqrt(eps32)',
            quantized_original_term_gate_classifications_unchanged=True),
        precision_proxy_scope='cached feature/P/gradient affine operations quantized to float32; no GPU or end-to-end validation',
        value_gate='all4: AC fraction increases versus previous scalar scheme, total derivative<0, every original term <=0 and <=previous scalar unit-budget derivative; any increase STOP',
        output_budget='per source8 draws, mean free-frame mean24-coordinate tangent square equals1; compare rays, not step magnitudes',
        ordinary_gradient_rule_only=True,Adam_actual_direction_measured=False,finite_quality_measured=False,
        no_model_or_AD_or_updates_or_labels_or_sampling=True,no_automatic_retry_or_alternative_candidate=True,
        CPU_seconds=90,RSS_bytes=2<<30,output_bytes=16<<20,default_promotion=False,queued_actions=[]))
    print(json.dumps(dict(status='ONE_BLOCK_SPECTRUM_RULE_FROZEN',sources=4,cases=32,new_updates=0)))


def spectrum(np,a):
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    tol=np.finfo(np.float64).eps*max(a.shape)*s[0];rank=int(np.sum(s>tol));v=vt[:rank].T
    kappa=float(np.sum(a*a))/rank
    projector=v@v.T
    p=(v/s[:rank]**2)@v.T+(np.eye(a.shape[1])-projector)/kappa
    p=(p+p.T)/2
    return p,dict(rank=rank,kappa=kappa,sigma_max=float(s[0]),minimum_kept_sigma=float(s[rank-1]),
        rank_threshold=float(tol),singular_values=s.tolist()),u[:,:rank],projector


def analyze():
    start=time.monotonic()
    import numpy as np
    import psutil
    plan=read(OUT/'frozen_plan_v1.json');peak=0
    def check():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['RSS_bytes'] and not (OUT/'STOP').exists(),'CPU spectral bounds/STOP')
    for b in plan['bindings']:check();require(file_binding(b['path'])==b,'Spectral input changed')
    previous=read(SCALE/'analysis_result_v1.json');base=read(BRANCH/'analysis_result_v1.json');rows=dict(DC=[],AC=[])
    matrices={};geometry={};precisions={};arrays={};numerical_fail=[];sources=[];regressions=[];ascents=[]
    with np.load(plan['branch_arrays']['path'],allow_pickle=False) as z:
        for source in base['sources']:
            for case in source['cases']:
                key=f"r{source['source_index']}_d{case['draw']}";mask=z[key+'_mask'];n=int(mask.sum())
                rows['DC'].append(np.column_stack((z[key+'_features_DC'][mask],np.ones(n)))/math.sqrt(n))
                rows['AC'].append(z[key+'_features_AC'][mask]/math.sqrt(n))
        for name in ('DC','AC'):
            check();a=np.concatenate(rows[name]);p,meta,u,projector=spectrum(np,a)
            eig=np.linalg.eigvalsh(p);white=a@p@a.T;target=u@u.T
            residual=float(np.linalg.norm(white-target)/np.linalg.norm(target))
            aq=a.astype(np.float32).astype(np.float64);error=float(np.linalg.norm(aq-a,2));pq,mq,_,_=spectrum(np,aq)
            rank_same=mq['rank']==meta['rank'];gap=2*error<meta['minimum_kept_sigma']
            if not (eig[0]>0 and residual<=math.sqrt(np.finfo(np.float64).eps) and rank_same and gap):numerical_fail.append(name+'_matrix_stability')
            matrices[name]=p;precisions[name]=pq
            geometry[name]=dict(**meta,matrix_shape=list(a.shape),parameter_dimension=p.shape[0],positive_definite=bool(eig[0]>0),
                minimum_P_eigenvalue=float(eig[0]),maximum_P_eigenvalue=float(eig[-1]),condition_P=float(eig[-1]/eig[0]),
                whitening_relative_residual=residual,quantized_feature_operator_error=error,
                quantization_rank_unchanged=rank_same,quantization_rank_gap_pass=gap,
                nullspace_scalar=1/meta['kappa'],nullspace_dimension=p.shape[0]-meta['rank'],
                quantized_P_relative_difference=float(np.linalg.norm(pq-p)/np.linalg.norm(p)))
            arrays[name+'_P']=p;arrays[name+'_weighted_features']=a
        # Freeze matrix recipe/results before opening old loss-gradient payloads.
        bounded_json(OUT/'geometry_before_loss_v1.json',dict(status='SPECTRAL_GEOMETRY_FIXED_BEFORE_LOSS_COMPARISON',
            geometry=geometry,numerical_matrix_failures=numerical_fail,rule_unchanged=True))
        if numerical_fail:
            with (OUT/'spectrum_arrays_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays)
            bounded_json(OUT/'analysis_result_v1.json',dict(status='GEOMETRY_STOP_BEFORE_LOSS_PAYLOADS',decision='NUMERICAL_STABILITY_STOP',
                geometry=geometry,sources=[],numerical_failures=numerical_fail,loss_payloads_not_opened=True,
                new_fields=0,new_AD=0,new_updates=0,new_sampling=0,default_promotion=False,queued_actions=[],
                arrays_binding=file_binding(OUT/'spectrum_arrays_v1.npz'),plan_binding=file_binding(OUT/'frozen_plan_v1.json')))
            print(json.dumps(dict(decision='NUMERICAL_STABILITY_STOP',failures=numerical_fail)));return
        with np.load(plan['original_gradients']['path'],allow_pickle=False) as old:
            for source in base['sources']:
                check();i=source['source_index'];rawdc=np.column_stack((z[f'source{i}_direction0'],z[f'source{i}_direction1']))
                rawac=z[f'source{i}_direction2'];dd=rawdc@matrices['DC'];da=rawac@matrices['AC']
                # Rebuild feature matrices after quantization, retain same fixed rule, and use float32 affine arithmetic.
                ddq=rawdc.astype(np.float32)@precisions['DC'].astype(np.float32)
                daq=rawac.astype(np.float32)@precisions['AC'].astype(np.float32)
                arrays[f'source{i}_DC_direction']=dd;arrays[f'source{i}_AC_direction']=da
                cases=[]
                for case in source['cases']:
                    key=f"r{i}_d{case['draw']}";mask=z[key+'_mask'];fd=np.column_stack((z[key+'_features_DC'],mask.astype(np.float64)))
                    fa=z[key+'_features_AC'];dc=fd@dd.T;ac=fa@da.T
                    quantized=(fd.astype(np.float32)@ddq.T+fa.astype(np.float32)@daq.T).astype(np.float64)
                    cases.append(dict(key=key,mask=mask,dc=dc,ac=ac,q=quantized,g=z[key+'_gradient'],
                        terms={k:old[key+'_term_'+k][0].astype(np.float64) for k in TERMS}))
                    arrays[key+'_DC_features']=fd;arrays[key+'_AC_features']=fa
                rms=lambda values:math.sqrt(sum(float(np.mean(v[c['mask']]**2)) for v,c in zip(values,cases))/8)
                raw=[c['dc']+c['ac'] for c in cases];budget=rms(raw);qbudget=rms([c['q'] for c in cases])
                normalized=[v/budget for v in raw];qnormalized=[c['q']/qbudget for c in cases]
                qerror=rms([a-b for a,b in zip(normalized,qnormalized)])
                if qerror>math.sqrt(np.finfo(np.float32).eps):numerical_fail.append(f'source{i}_FP32_direction_error')
                total=0.;dcenergy=acenergy=0.;slopes={k:0. for k in TERMS};absolute={k:0. for k in TERMS}
                qslopes={k:0. for k in TERMS}
                for c,v,vq in zip(cases,normalized,qnormalized):
                    total+=float(np.sum(c['g']*v))/8
                    dcenergy+=float(np.mean((c['dc'][c['mask']]/budget)**2))/8
                    acenergy+=float(np.mean((c['ac'][c['mask']]/budget)**2))/8
                    for k in TERMS:
                        slopes[k]+=float(np.sum(c['terms'][k]*v))/8
                        absolute[k]+=float(np.sum(np.abs(c['terms'][k]*v)))/8
                        qslopes[k]+=float(np.sum(c['terms'][k]*vq))/8
                    arrays[c['key']+'_unit_spectrum_direction']=v
                require(abs(dcenergy+acenergy-1)<1e-9 and abs(sum(slopes.values())-total)<1e-6+1e-5*abs(total),'Unit budget / original loss closure')
                scalar=previous['sources'][i]['measures']['geometry_scaled']
                for k in TERMS:
                    delta=slopes[k]-scalar['term_derivatives'][k]
                    if (delta>0)!=(qslopes[k]>scalar['term_derivatives'][k]) or (slopes[k]>0)!=(qslopes[k]>0):
                        numerical_fail.append(f'source{i}_{k}_FP32_gate_classification')
                    if delta>0:regressions.append(dict(source_index=i,term=k,baseline=scalar['term_derivatives'][k],candidate=slopes[k],
                        delta=delta,rounding_allowance=512*np.finfo(np.float64).eps*(1+absolute[k]+scalar['term_absolute_dot_sums'][k])))
                    if slopes[k]>0:ascents.append(dict(source_index=i,term=k,derivative=slopes[k]))
                sources.append(dict(source_index=i,raw_spectrum_RMS=budget,unit_total_derivative=total,term_derivatives=slopes,
                    FP32_proxy_term_derivatives=qslopes,FP32_proxy_direction_relative_error=qerror,
                    scalar_AC_fraction=scalar['AC_response_energy'],spectrum_AC_fraction=acenergy,
                    DC_response_energy=dcenergy,AC_fraction_increased=acenergy>scalar['AC_response_energy'],
                    mean_response_RMS_fraction_of_scalar=math.sqrt(dcenergy/scalar['DC_response_energy'])))
        with (OUT/'spectrum_arrays_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    decision=('NUMERICAL_STABILITY_STOP' if numerical_fail else 'ORIGINAL_TERM_TRADEOFF_STOP'
        if regressions or ascents or any(not x['AC_fraction_increased'] or x['unit_total_derivative']>=0 for x in sources)
        else 'LOCAL_SPECTRUM_COMPARISON_PASS_NOT_QUALITY_OR_TRAINING_ADMISSION')
    for b in plan['bindings']:check();require(file_binding(b['path'])==b,'Old inputs/scores unchanged')
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU cache only')
    check()
    result=dict(status='COMPLETE_ONE_FIXED_BLOCK_SPECTRUM_PROBE',decision=decision,geometry=geometry,sources=sources,
        numerical_failures=numerical_fail,comparative_regressions=regressions,outright_term_ascent=ascents,
        scientific_comparison_tolerance=0,numerical_only_direction_error_budget=math.sqrt(np.finfo(np.float32).eps),
        original_DC_parameter_freedom_retained=True,square_preconditioners=True,no_rank_truncation_of_parameters=True,
        new_fields=0,new_AD=0,new_updates=0,new_sampling=0,label_payload_reads=0,quality_evaluated=False,
        actual_Adam_update_measured=False,original_quality_STOP_preserved=True,default_promotion=False,queued_actions=[],
        CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak,
        arrays_binding=file_binding(OUT/'spectrum_arrays_v1.npz'),plan_binding=file_binding(OUT/'frozen_plan_v1.json'))
    size,_=output_sizes(OUT);require(size+len(json.dumps(result).encode('utf8'))+8192<plan['output_bytes'],'Spectral output reserve')
    bounded_json(OUT/'analysis_result_v1.json',result)
    print(json.dumps({k:result[k] for k in ('decision','numerical_failures','comparative_regressions','outright_term_ascent','CPU_seconds')}))
    print(json.dumps(sources))


def verify():
    start=time.monotonic()
    import numpy as np
    r=read(OUT/'analysis_result_v1.json');p=read(OUT/'frozen_plan_v1.json')
    require(file_binding(r['arrays_binding']['path'])==r['arrays_binding'],'Bound spectral arrays')
    errors={};dot_checks=0;maxdir=0.
    with np.load(r['arrays_binding']['path'],allow_pickle=False) as z,np.load(p['branch_arrays']['path'],allow_pickle=False) as b,np.load(p['original_gradients']['path'],allow_pickle=False) as g:
        for block in ('DC','AC'):
            a=z[block+'_weighted_features'];gram=a.T@a;values,vectors=np.linalg.eigh(gram);rank=r['geometry'][block]['rank']
            kept=vectors[:,-rank:];ev=values[-rank:];k=r['geometry'][block]['kappa']
            alternative=(kept/ev)@kept.T+(np.eye(gram.shape[0])-kept@kept.T)/k
            error=float(np.linalg.norm(alternative-z[block+'_P'])/np.linalg.norm(z[block+'_P']));errors[block]=error
            require(error<math.sqrt(np.finfo(np.float64).eps),'Independent Gram-eigh versus SVD preconditioner')
        for source in r['sources']:
            i=source['source_index'];dd=z[f'source{i}_DC_direction'].tolist();da=z[f'source{i}_AC_direction'].tolist();slopes={k:[] for k in TERMS};energies=[]
            for draw in range(8):
                key=f'r{i}_d{draw}';fd=z[key+'_DC_features'].tolist();fa=z[key+'_AC_features'].tolist();mask=b[key+'_mask'].tolist()
                expected=[[ (math.fsum(a*v for a,v in zip(fd[t],dd[j]))+math.fsum(a*v for a,v in zip(fa[t],da[j])))/source['raw_spectrum_RMS'] for j in range(24)] for t in range(34)]
                actual=z[key+'_unit_spectrum_direction'];maxdir=max(maxdir,float(np.max(np.abs(actual-np.array(expected)))))
                energies.append(math.fsum(v*v for t,row in enumerate(expected) if mask[t] for v in row)/(sum(mask)*24))
                for term in TERMS:
                    gradient=g[key+'_term_'+term][0].tolist()
                    slopes[term].append(math.fsum(a*v for row1,row2 in zip(gradient,expected) for a,v in zip(row1,row2)))
            require(abs(math.fsum(energies)/8-1)<1e-11,'Scalar spectral unit budget')
            for term in TERMS:
                value=math.fsum(slopes[term])/8;accepted=source['term_derivatives'][term]
                require(abs(value-accepted)<1e-9+1e-11*abs(accepted),'Independent signed original-term derivative');dot_checks+=1
    require(maxdir<1e-11 and time.monotonic()-start<90,'Scalar spectral readback budget')
    for binding in p['bindings']:require(file_binding(binding['path'])==binding,'Old sources/data unchanged')
    bounded_json(OUT/'independent_readback_v1.json',dict(status='SPECTRAL_MATRIX_AND_UNIT_DIRECTION_READBACK_PASS',
        Gram_eigh_relative_errors=errors,unit_direction_max_abs_error=maxdir,original_term_derivatives=dot_checks,
        unit_direction_elements=32*34*24,CPU_seconds=time.monotonic()-start,
        FP32_proxy_not_GPU_validation=True,new_fields=0,new_AD=0,new_updates=0,
        analysis_binding=file_binding(OUT/'analysis_result_v1.json')))
    print(json.dumps(dict(status='INDEPENDENT_READBACK_PASS',Gram_errors=errors,direction_max_error=maxdir,term_derivatives=dot_checks)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ('freeze','analyze','verify'):g.add_argument('--'+mode,action='store_true')
    a=p.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:verify()
