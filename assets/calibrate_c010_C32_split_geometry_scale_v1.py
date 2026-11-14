"""Single fixed Jacobian-geometry block scale from existing C32 cached arrays.

No model/AD/optimizer/parameter assignment/labels or sampling. One shared scale
is fixed before loss comparison; loss directions are compared at unit free-frame
output RMS. All comparative regressions stop this candidate, no scale search.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import file_binding,bounded_json,require,output_sizes

BASE=ROOT/'logs/c010_C32_split_affine_feasibility_20261025'
OLD=ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z'
OUT=ROOT/'logs/c010_C32_split_geometry_scale_20261025'
TERMS=('loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec',
       'loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec')


def read(p):return json.loads(Path(p).read_text('utf-8'))


def freeze():
    h=read(BASE/'final_handoff_v1.json');r=read(BASE/'analysis_result_v1.json');v=read(BASE/'scalar_readback_v1.json')
    require(h['new_updates']==0 and r['decision']=='LOCAL_SPLIT_MAPPING_FEASIBLE_NOT_QUALITY_OR_TRAINING_ADMISSION'
        and v['analysis_binding']==file_binding(BASE/'analysis_result_v1.json'),'Complete fixed split-affine cache')
    w=read(OLD/'actual_run/worker_result_v1.json')
    bindings=[file_binding(p) for p in (Path(__file__),BASE/'final_handoff_v1.json',BASE/'analysis_result_v1.json',
        BASE/'scalar_readback_v1.json',BASE/'frozen_plan_v1.json',OLD/'actual_run/worker_result_v1.json')]
    bindings += [r['arrays_binding'],w['arrays_binding']]
    for b in bindings:require(file_binding(b['path'])==b,'Frozen cached input')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_C32_single_geometry_scale_plan_v1',bindings=bindings,
        cases=32,sources=4,gradient_arrays=w['arrays_binding'],branch_arrays=r['arrays_binding'],
        geometry_rows='per-case free rows divided by sqrt(number_free_frames), all32 cases pooled, DC bias column included',
        geometry_scale='kappa=Frobenius(A)^2/numerical_rank(A); rank threshold eps64*max(shape)*sigma_max',
        parameterization='Udc=Vdc/sqrt(kappaDC), Uac=Vac/sqrt(kappaAC); common overall factor ignored, no parameters changed',
        relative_AC_scale='kappaDC/kappaAC; one pooled scalar, no per-source gain or gradient/label/quality selection',
        budget='each original8-draw source: mean of free-frame mean24-coordinate squared tangent equals1 for baseline and scaled ray',
        comparison_gate='all4 sources AC energy fraction increases, total loss derivative<0, every original term derivative<=0 and <=unscaled unit-budget derivative; any increase STOP',
        numerical_tolerance_is_not_scientific_gate=True,no_gain_clamp_or_ridge_or_epsilon_or_search=True,
        no_auto_repair_or_followup_candidates=True,finite_motion_quality_not_measured=True,
        CPU_seconds=90,RSS_bytes=2<<30,output_bytes=16<<20,
        new_fields=0,new_AD=0,new_updates=0,new_sampling=0,label_payload_reads=0,default_promotion=False,queued_actions=[]))
    print(json.dumps(dict(status='ONE_GEOMETRIC_RULE_FROZEN',cases=32,new_fields=0,new_updates=0)))


def analyze():
    start=time.monotonic()
    import numpy as np
    import psutil
    p=read(OUT/'frozen_plan_v1.json');peak=0
    def check():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        require(time.monotonic()-start<p['CPU_seconds'] and peak<p['RSS_bytes'] and not (OUT/'STOP').exists(),'CPU scale budget/STOP')
    for b in p['bindings']:check();require(file_binding(b['path'])==b,'Frozen scale input changed')
    old=read(BASE/'analysis_result_v1.json');dc_rows=[];ac_rows=[];vectors={}
    with np.load(p['branch_arrays']['path'],allow_pickle=False) as z:
        for source in old['sources']:
            for c in source['cases']:
                prefix=f"r{source['source_index']}_d{c['draw']}";mask=z[prefix+'_mask'];n=int(mask.sum())
                dc_rows.append(np.column_stack((z[prefix+'_features_DC'][mask],np.ones(n)))/math.sqrt(n))
                ac_rows.append(z[prefix+'_features_AC'][mask]/math.sqrt(n))
        geometry={}
        for name,rows in (('DC',dc_rows),('AC',ac_rows)):
            a=np.concatenate(rows);s=np.linalg.svd(a,compute_uv=False)
            threshold=np.finfo(np.float64).eps*max(a.shape)*s[0];rank=int(np.sum(s>threshold))
            require(rank>0 and np.isfinite(s).all(),'Nonzero finite original feature geometry')
            trace=float(np.sum(a*a));geometry[name]=dict(matrix_shape=list(a.shape),rank=rank,
                trace=trace,kappa=trace/rank,sigma_max=float(s[0]),smallest_kept_sigma=float(s[rank-1]),rank_threshold=float(threshold))
        beta=geometry['DC']['kappa']/geometry['AC']['kappa'];require(math.isfinite(beta) and beta>0,'Positive scale without clamp')
        # Publish the one scalar BEFORE reading term-gradient arrays or comparing results.
        bounded_json(OUT/'geometry_scale_v1.json',dict(status='ONE_SCALE_BOUND_BEFORE_LOSS_COMPARISON',geometry=geometry,
            relative_AC_scale=beta,used_loss_or_gradient_for_scale=False,used_quality_scores_for_scale=False,
            scale_not_fitted_or_clamped=True,plan_binding=file_binding(OUT/'frozen_plan_v1.json')))
        sources=[];regressions=[];descent_violations=[];rounding=[]
        with np.load(p['gradient_arrays']['path'],allow_pickle=False) as gfile:
            for source in old['sources']:
                check();si=source['source_index'];cases=[]
                for c in source['cases']:
                    prefix=f"r{si}_d{c['draw']}";mask=z[prefix+'_mask']
                    dc=z[prefix+'_split_DC'];ac=z[prefix+'_split_AC']
                    cases.append(dict(prefix=prefix,mask=mask,dc=dc,ac=ac,
                        terms={name:gfile[prefix+'_term_'+name][0].astype(np.float64) for name in TERMS},
                        total=z[prefix+'_gradient'].astype(np.float64)))
                measures={}
                for name,gain in (('unscaled',1.),('geometry_scaled',beta)):
                    budget=math.sqrt(sum(float(np.mean((c['dc'][c['mask']]+gain*c['ac'][c['mask']])**2)) for c in cases)/8)
                    require(budget>0,'Nonzero common output tangent budget')
                    slopes={k:0. for k in TERMS};total=0.;dc_energy=ac_energy=0.;term_dot_abs={k:0. for k in TERMS}
                    for c in cases:
                        prefix=c['prefix'];value=(c['dc']+gain*c['ac'])/budget
                        vectors[prefix+'_'+name]=value
                        total+=float(np.sum(c['total']*value))/8
                        for k in TERMS:
                            slopes[k]+=float(np.sum(c['terms'][k]*value))/8
                            term_dot_abs[k]+=float(np.sum(np.abs(c['terms'][k]*value)))/8
                        dc_energy+=float(np.mean((c['dc'][c['mask']]/budget)**2))/8
                        ac_energy+=float(np.mean((gain*c['ac'][c['mask']]/budget)**2))/8
                    require(abs(dc_energy+ac_energy-1)<1e-10,'Identical unit total output RMS and orthogonality')
                    require(abs(sum(slopes.values())-total)<1e-6+1e-5*abs(total),'Original nine derivative closure')
                    measures[name]=dict(raw_output_RMS=budget,unit_budget_total_derivative=total,
                        term_derivatives=slopes,term_absolute_dot_sums=term_dot_abs,DC_response_energy=dc_energy,AC_response_energy=ac_energy)
                a,b=measures['unscaled'],measures['geometry_scaled']
                for k in TERMS:
                    delta=b['term_derivatives'][k]-a['term_derivatives'][k]
                    if delta>0:
                        # Strict comparison remains strict; allowance is diagnostic only.
                        allowance=256*np.finfo(np.float64).eps*(1+a['term_absolute_dot_sums'][k]+b['term_absolute_dot_sums'][k])
                        regressions.append(dict(source_index=si,term=k,baseline=a['term_derivatives'][k],candidate=b['term_derivatives'][k],
                            delta=delta,double_rounding_allowance=allowance,above_rounding_allowance=delta>allowance))
                    if b['term_derivatives'][k]>0:descent_violations.append(dict(source_index=si,term=k,derivative=b['term_derivatives'][k]))
                require(b['unit_budget_total_derivative']<0,'Positive preconditioner still gives original total descent')
                sources.append(dict(source_index=si,measures=measures,
                    AC_fraction_increased=b['AC_response_energy']>a['AC_response_energy'],
                    mean_response_RMS_fraction_of_baseline=math.sqrt(b['DC_response_energy']/a['DC_response_energy']),
                    total_derivative_delta=b['unit_budget_total_derivative']-a['unit_budget_total_derivative']))
        with (OUT/'unit_tangent_vectors_v1.npz').open('xb') as f:np.savez_compressed(f,**vectors)
    passed=not regressions and not descent_violations and all(x['AC_fraction_increased'] for x in sources)
    decision='LOCAL_SCALE_COMPARISON_PASS_NOT_QUALITY_OR_TRAINING_ADMISSION' if passed else 'UNIT_BUDGET_ORIGINAL_TERM_TRADEOFF_STOP'
    for b in p['bindings']:check();require(file_binding(b['path'])==b,'Original cache and scores unchanged')
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU closed-form only')
    check()
    r=dict(schema='c010_C32_single_geometry_scale_result_v1',status='COMPLETE_ONE_FIXED_SCALE_COMPARISON',decision=decision,
        geometry=geometry,relative_AC_scale=beta,sources=sources,comparative_regressions=regressions,
        outright_term_ascent=descent_violations,scientific_comparison_tolerance=0,
        CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak,new_fields=0,new_AD=0,new_updates=0,
        new_sampling=0,label_payload_reads=0,quality_evaluated=False,original_quality_STOP_preserved=True,
        prototype_connected_to_runtime=False,default_promotion=False,queued_actions=[],
        unit_tangents_not_parameter_updates_or_motion_candidates=True,
        arrays_binding=file_binding(OUT/'unit_tangent_vectors_v1.npz'),geometry_binding=file_binding(OUT/'geometry_scale_v1.json'),
        plan_binding=file_binding(OUT/'frozen_plan_v1.json'))
    size,_=output_sizes(OUT);require(size+len(json.dumps(r).encode('utf8'))+8192<p['output_bytes'],'Output reserve')
    bounded_json(OUT/'analysis_result_v1.json',r)
    print(json.dumps({k:r[k] for k in ('decision','relative_AC_scale','comparative_regressions','outright_term_ascent','CPU_seconds')}))
    print(json.dumps([dict(source=s['source_index'],old_AC=s['measures']['unscaled']['AC_response_energy'],new_AC=s['measures']['geometry_scaled']['AC_response_energy'],
        old_total_derivative=s['measures']['unscaled']['unit_budget_total_derivative'],new_total_derivative=s['measures']['geometry_scaled']['unit_budget_total_derivative'],
        mean_RMS_retained=s['mean_response_RMS_fraction_of_baseline']) for s in sources]))


def verify():
    start=time.monotonic()
    import numpy as np
    p=read(OUT/'frozen_plan_v1.json');r=read(OUT/'analysis_result_v1.json');require(file_binding(r['arrays_binding']['path'])==r['arrays_binding'],'Bound unit direction arrays')
    maxerr=0.;elements=0;slopes=[]
    with np.load(p['branch_arrays']['path'],allow_pickle=False) as z,np.load(r['arrays_binding']['path'],allow_pickle=False) as v,np.load(p['gradient_arrays']['path'],allow_pickle=False) as g:
        for source in r['sources']:
            si=source['source_index']
            for name,beta in (('unscaled',1.),('geometry_scaled',r['relative_AC_scale'])):
                squares=[];term={k:[] for k in TERMS}
                raw=source['measures'][name]['raw_output_RMS']
                for draw in range(8):
                    key=f'r{si}_d{draw}';a=z[key+'_split_DC'].tolist();b=z[key+'_split_AC'].tolist();mask=z[key+'_mask'].tolist();actual=v[key+'_'+name].tolist()
                    expected=[[(x+beta*y)/raw for x,y in zip(u,w)] for u,w in zip(a,b)]
                    case_square=math.fsum(x*x for i,row in enumerate(expected) if mask[i] for x in row)/(sum(mask)*24);squares.append(case_square)
                    for row1,row2 in zip(expected,actual):
                        for x,y in zip(row1,row2):maxerr=max(maxerr,abs(x-y));elements+=1
                    for k in TERMS:
                        gradient=g[key+'_term_'+k][0].tolist()
                        term[k].append(math.fsum(a*b for row1,row2 in zip(gradient,expected) for a,b in zip(row1,row2)))
                require(abs(math.fsum(squares)/8-1)<1e-12,'Scalar unit budget recomputation')
                for k in TERMS:
                    value=math.fsum(term[k])/8;accepted=source['measures'][name]['term_derivatives'][k]
                    require(abs(value-accepted)<1e-10+1e-12*abs(accepted),'Scalar original loss directional derivative')
                    slopes.append(dict(source_index=si,scheme=name,term=k,derivative=value))
    require(maxerr<1e-12 and time.monotonic()-start<90,'Scalar readback bound')
    for b in p['bindings']:require(file_binding(b['path'])==b,'Old inputs remain unchanged')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='UNIT_DIRECTIONS_AND_ORIGINAL_TERM_SLOPES_READBACK_PASS',
        tangent_elements=elements,loss_slopes=len(slopes),max_abs_array_difference=maxerr,slopes=slopes,
        CPU_seconds=time.monotonic()-start,geometry_SVD_not_independently_recomputed=True,
        new_fields=0,new_AD=0,new_updates=0,analysis_binding=file_binding(OUT/'analysis_result_v1.json')))
    print(json.dumps(dict(status='SCALAR_READBACK_PASS',elements=elements,slopes=len(slopes),max_error=maxerr)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ('freeze','analyze','verify'):g.add_argument('--'+mode,action='store_true')
    a=p.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:verify()
