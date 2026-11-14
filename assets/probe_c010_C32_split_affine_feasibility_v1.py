"""One fixed CPU-only cached split-affine parameter mapping feasibility probe.

No E9/AD/optimizer/labels, no fitted weights or generated motion. The original
full head stays frozen. Raw analytic tangent vectors are not motion candidates.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require,output_sizes
from assets import run_c010_C32_DC_AC_diagnostic_v1 as D

BASE=ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z'
OUT=ROOT/'logs/c010_C32_split_affine_feasibility_20261025'
PROTO=ROOT/'utils/c010_cached_split_affine_v1.py'
TEMPORAL=('loss_vel_rec','loss_acc_rec','loss_jerk_rec','loss_temporal_tail')
read=D.read


def freeze():
    p=D.load(BASE/'enabled_protocol_v1.json');D.sources_check(p)
    h=read(BASE/'final_handoff_v1.json');w=read(BASE/'actual_run/worker_result_v1.json')
    require(h['original_owner_scorer_failure_preserved'] and h['resources_closed'] and w['fields']==32,'Completed saved derivative source, old failure preserved')
    bindings=[file_binding(x) for x in (Path(__file__),PROTO,BASE/'final_handoff_v1.json',BASE/'actual_run/worker_result_v1.json',
        BASE/'independent_CPU_readback_v1/readback_result_v1.json',BASE/'cached_mapping_comparison_v1/mapping_result_v1.json',
        ROOT/'paper-workbench/records/2026-10-14-physical-activity-projection-and-parameter-boundary.md',
        ROOT/'paper-workbench/records/2026-10-14-two-sided-activity-interval-and-paper-update.md')]+[w['arrays_binding']]
    for b in bindings:require(file_binding(b['path'])==b,'Frozen existing input')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_C32_cached_split_affine_plan_v1',bindings=bindings,
        original_fields_read=32,sources=4,cases_per_source=8,free_support='actual known-prefix suffix14 or34 frames, includes original lookahead',
        formula='r_old + M*(mean_free(a) Udc.T + bdc) + M*(a-mean_free(a)) Uac.T; a=SiLU(H W1.T+b1)',
        initialization='all3096 new affine parameters zero; original C32 head and backbone frozen',
        trainable_parameter_counts=dict(old_full_head=34392,tied_last_affine_control=1560,split_affine=3096),
        capacity_matching=False,loss_or_gradient_reweighting=False,parameter_updates=False,
        primary_direction='unscaled negative gradient of original total loss, averaged over original8 draws per source; analytic only',
        gates=dict(initial_function_equal_all32=True,AC_free_mean_and_known_increment_zero=True,
            DC_tangent_free_constant=True,all4_AC_total_loss_derivatives_negative=True,
            all4_all_temporal_term_derivatives_nonpositive=True,all4_all_original_term_derivatives_nonpositive=True),
        allowed_conclusion='local parameter mapping feasibility only, never physical amplitude/pose/jerk improvement or training admission',
        shared_feature_SVD='per-source free centered64-feature stack; rank eps64*max(shape)*sigma_max; no ridge, no threshold search, no parameter solution exported',
        CPU_seconds=90,RSS_bytes=2<<30,output_bytes=32<<20,
        new_E9_fields=0,new_AD=0,new_updates=0,new_sampling=0,label_payload_reads=0,default_promotion=False,queued_actions=[]))
    print(json.dumps(dict(status='FIXED_CACHED_SPLIT_AFFINE_PLAN',sources=4,cases=32,new_fields=0,new_updates=0)))


def analyze():
    start=time.monotonic()
    import numpy as np
    import psutil
    from utils.c010_cached_split_affine_v1 import features,cotangents,tangent
    plan=read(OUT/'frozen_plan_v1.json');peak=0
    def check():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['RSS_bytes'] and not (OUT/'STOP').exists(),'CPU bounds/STOP')
    for b in plan['bindings']:check();require(file_binding(b['path'])==b,'Frozen cached input/source unchanged')
    w=read(BASE/'actual_run/worker_result_v1.json');sources=[];arrays={};base_errors=[];leakages=[];closure=[]
    with np.load(w['arrays_binding']['path'],allow_pickle=False) as z:
        head=[z['head_'+str(k)].astype(np.float64) for k in range(4)]
        for source in w['source_results']:
            check();i=source['source_index'];cases=[];grads=[];tied=[]
            for c in source['cases']:
                prefix=c['prefix'];mask=np.arange(34)>=c['known_prefix_frames']
                a,dc,ac=features(z[prefix+'_hidden'][0],head[0],head[1],mask)
                base=a@head[2].T+head[3];stored=z[prefix+'_residual'][0].astype(np.float64)
                error=float(np.max(np.abs(base-stored)));base_errors.append(error)
                require(np.allclose(base,stored,rtol=1e-6,atol=1e-8),'Same cached C32 base function')
                zero=(np.zeros((24,64)),np.zeros(24),np.zeros((24,64)))
                d0,a0=tangent(dc,ac,mask,zero);require(np.array_equal(base+d0+a0,base),'Zero-init new head preserves base exactly')
                g=z[prefix+'_gout'][0].astype(np.float64);require(not np.any(g[~mask]),'Known-prefix gradient stays zero')
                grads.append(cotangents(g,dc,ac,mask));tied.append((g[mask].T@a[mask],g[mask].sum(axis=0)))
                cases.append(dict(prefix=prefix,mask=mask,a=a,dc=dc,ac=ac,g=g,
                    terms={key:z[prefix+'_term_'+key][0].astype(np.float64) for key in source['cases'][0]['terms']}))
            avg=lambda values:tuple(sum(x[k] for x in values)/8 for k in range(len(values[0])))
            gradient=avg(grads);direction=tuple(-a for a in gradient);tied_gradient=avg(tied)
            for k,value in enumerate(direction):arrays[f'source{i}_direction{k}']=value
            split_norm=math.sqrt(sum(float(np.sum(x*x)) for x in gradient));acnorm=float(np.linalg.norm(gradient[2]))
            require(acnorm>0,'Nonzero temporal branch gradient')
            values=[];ac_feature=[];targets=[];jerk_targets=[]
            for c in cases:
                check();mask=c['mask'];dc,ac=tangent(c['dc'],c['ac'],mask,direction)
                tied_value=np.zeros((34,24));tied_value[mask]=c['a'][mask]@(-tied_gradient[0]).T-tied_gradient[1]
                # The same tied last-affine map, driven only by the DC output gradient.
                gdc=np.zeros_like(c['g']);gdc[mask]=c['g'][mask].mean(axis=0)
                tied_dc_gradient=(gdc[mask].T@c['a'][mask],gdc[mask].sum(axis=0))
                # Store this per-case cotangent; aggregate it below for the source.
                c['tied_dc_gradient']=tied_dc_gradient
                leak=float(np.max(np.abs(ac[mask].mean(axis=0))));leakages.append(leak)
                require(leak<1e-10 and not np.any(dc[~mask]) and not np.any(ac[~mask]),'Parameter AC mean / known preservation')
                require(np.max(np.abs(dc[mask]-dc[mask].mean(axis=0)))<1e-10,'Parameter DC constancy')
                derivatives={key:float(np.sum(g*ac)) for key,g in c['terms'].items()}
                total_derivative=float(np.sum(c['g']*ac));total_full=float(np.sum(c['g']*(dc+ac)))
                row=dict(draw=int(c['prefix'].split('_d')[1]),known_prefix_frames=int((~mask).sum()),
                    AC_total_loss_derivative=total_derivative,split_total_loss_derivative=total_full,
                    AC_term_derivatives=derivatives,AC_free_mean_max_abs=leak,
                    split_AC_energy=float(np.mean(ac[mask]**2)),split_DC_energy=float(np.mean(dc[mask]**2)),
                    split_DC_to_AC_numerical_energy=float(np.mean((dc[mask]-dc[mask].mean(axis=0))**2)),
                    tied_full_AC_loss_derivative=float(np.sum(c['g'][mask]*(tied_value[mask]-tied_value[mask].mean(axis=0)))),
                    tied_full_response_DC_energy=float(np.mean(tied_value[mask].mean(axis=0)**2)),
                    tied_full_response_energy=float(np.mean(tied_value[mask]**2)))
                values.append(row)
                for key,value in (('features_DC',c['dc']),('features_AC',c['ac']),('mask',mask),('gradient',c['g']),('split_DC',dc),('split_AC',ac)):
                    arrays[c['prefix']+'_'+key]=value
                ac_feature.append(c['ac'][mask]);g=c['g'][mask];targets.append(g-g.mean(axis=0))
                g=c['terms']['loss_jerk_rec'][mask];jerk_targets.append(g-g.mean(axis=0))
            tied_dc=avg([c['tied_dc_gradient'] for c in cases]);tied_cross=[]
            for c in cases:
                mask=c['mask'];response=c['a'][mask]@(-tied_dc[0]).T-tied_dc[1]
                tied_cross.append(float(np.mean((response-response.mean(axis=0))**2)))
            der=sum(x['AC_total_loss_derivative'] for x in values)/8
            norm_error=abs(der+acnorm**2);closure.append(norm_error)
            require(norm_error<1e-10+1e-10*acnorm**2,'Actual parameter AC descent identity')
            full_der=sum(x['split_total_loss_derivative'] for x in values)/8
            require(abs(full_der+split_norm**2)<1e-10+1e-10*split_norm**2,'Actual split source total descent identity')
            term_der={key:sum(x['AC_term_derivatives'][key] for x in values)/8 for key in cases[0]['terms']}
            require(abs(sum(term_der.values())-der)<1e-7+1e-5*abs(der),'Original nine contribution closure')
            a=np.concatenate(ac_feature);u,s,v=np.linalg.svd(a,full_matrices=False)
            threshold=np.finfo(np.float64).eps*max(a.shape)*s[0];rank=int(np.sum(s>threshold))
            projected={}
            for name,target in (('total_AC',np.concatenate(targets)),('jerk_term_AC',np.concatenate(jerk_targets))):
                e=float(np.sum(target*target));projection=u[:,:rank].T@target
                projected[name]=None if e==0 else float(np.sum(projection**2))/e
            temporal_fail=[k for k in TEMPORAL if term_der[k]>0];other_fail=[k for k,v in term_der.items() if v>0]
            ed=sum(x['split_DC_energy'] for x in values)/8;ea=sum(x['split_AC_energy'] for x in values)/8
            sources.append(dict(source_index=i,cases=values,AC_gradient_L2=acnorm,split_gradient_L2=split_norm,
                AC_total_loss_derivative=der,AC_term_derivatives=term_der,
                temporal_term_increases=temporal_fail,all_original_term_increases=other_fail,
                unscaled_joint_AC_energy_fraction=ea/(ea+ed),
                tied_DC_gradient_to_AC_response_RMS=math.sqrt(sum(tied_cross)/8),
                split_DC_gradient_to_AC_response_RMS=math.sqrt(sum(x['split_DC_to_AC_numerical_energy'] for x in values)/8),
                tied_joint_AC_loss_derivative=sum(x['tied_full_AC_loss_derivative'] for x in values)/8,
                tied_joint_DC_response_energy_fraction=sum(x['tied_full_response_DC_energy'] for x in values)/sum(x['tied_full_response_energy'] for x in values),
                shared_AC_feature_matrix_shape=list(a.shape),shared_AC_rank=rank,
                AC_feature_sigma_max=float(s[0]),AC_feature_smallest_kept_sigma=float(s[rank-1]),
                AC_gradient_projectable_energy=projected,descent_identity_error=norm_error))
        with (OUT/'analytic_tangent_vectors_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    conflict=any(x['temporal_term_increases'] or x['all_original_term_increases'] for x in sources)
    decision='ORIGINAL_TERM_DIRECTION_CONFLICT_STOP' if conflict else 'LOCAL_SPLIT_MAPPING_FEASIBLE_NOT_QUALITY_OR_TRAINING_ADMISSION'
    for b in plan['bindings']:check();require(file_binding(b['path'])==b,'Old inputs/scores unchanged')
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU cached math only')
    check()
    result=dict(status='COMPLETE_FIXED_CACHED_SPLIT_AFFINE_ANALYSIS',decision=decision,sources=sources,
        base_reconstruction_max_abs_error=max(base_errors),initial_zero_increment_exact=True,
        AC_free_mean_max_abs=max(leakages),AC_descent_identity_max_abs_error=max(closure),
        branch_parameter_blocks_disjoint=True,frozen_feature_required=True,
        parameter_counts=plan['trainable_parameter_counts'],capacity_matching=False,
        CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak,
        new_fields=0,new_AD=0,new_updates=0,new_sampling=0,label_payload_reads=0,
        original_quality_STOP_preserved=True,original_CPU_scorer_failure_preserved=True,
        quality_evaluated=False,default_promotion=False,queued_actions=[],
        tangent_vectors_are_not_motion_candidates=True,
        arrays_binding=file_binding(OUT/'analytic_tangent_vectors_v1.npz'),plan_binding=file_binding(OUT/'frozen_plan_v1.json'))
    total,logs=output_sizes(OUT);require(total+len(json.dumps(result).encode('utf-8'))+8192<plan['output_bytes'],'CPU publication reserve')
    bounded_json(OUT/'analysis_result_v1.json',result)
    print(json.dumps({k:result[k] for k in ('status','decision','base_reconstruction_max_abs_error','AC_free_mean_max_abs','CPU_seconds')}))
    print(json.dumps([{k:x[k] for k in ('source_index','AC_gradient_L2','AC_total_loss_derivative','AC_term_derivatives',
        'temporal_term_increases','unscaled_joint_AC_energy_fraction','shared_AC_rank','AC_gradient_projectable_energy',
        'tied_DC_gradient_to_AC_response_RMS','tied_joint_AC_loss_derivative')} for x in sources]))


def verify():
    start=time.monotonic()
    import numpy as np
    r=read(OUT/'analysis_result_v1.json');p=read(OUT/'frozen_plan_v1.json');require(file_binding(r['arrays_binding']['path'])==r['arrays_binding'],'Bound analytic vectors')
    count=0;worst=0.
    with np.load(r['arrays_binding']['path'],allow_pickle=False) as z:
        for source in r['sources']:
            i=source['source_index'];ud,bd,ua=[z[f'source{i}_direction{k}'].tolist() for k in range(3)]
            for c in source['cases']:
                prefix=f"r{i}_d{c['draw']}";dc=z[prefix+'_features_DC'].tolist();ac=z[prefix+'_features_AC'].tolist();mask=z[prefix+'_mask'].tolist()
                actual_dc=z[prefix+'_split_DC'];actual_ac=z[prefix+'_split_AC'];g=z[prefix+'_gradient'].tolist();der=[]
                for t in range(34):
                    for j in range(24):
                        a=math.fsum(ac[t][k]*ua[j][k] for k in range(64));d=math.fsum(dc[t][k]*ud[j][k] for k in range(64))+(bd[j] if mask[t] else 0.)
                        err=max(abs(a-float(actual_ac[t,j])),abs(d-float(actual_dc[t,j])));worst=max(worst,err);count+=2
                        require(err<1e-10,'Independent scalar branch tangent reconstruction');der.append(g[t][j]*a)
                expected=math.fsum(der);require(abs(expected-c['AC_total_loss_derivative'])<1e-10,'Independent signed loss derivative')
    for b in p['bindings']:require(file_binding(b['path'])==b,'Inputs unchanged after scalar verification')
    require(time.monotonic()-start<90 and 'torch' not in sys.modules,'Scalar readback budget, no AD')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='CACHED_BRANCH_TANGENT_AND_DERIVATIVE_READBACK_PASS',
        elements_checked=count,maximum_absolute_difference=worst,CPU_seconds=time.monotonic()-start,
        physical_quality_evaluated=False,new_fields=0,new_AD=0,new_updates=0,
        analysis_binding=file_binding(OUT/'analysis_result_v1.json')))
    print(json.dumps(dict(status='SCALAR_READBACK_PASS',elements=count,maximum_difference=worst)))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);g=a.add_mutually_exclusive_group(required=True)
    for mode in ('freeze','analyze','verify'):g.add_argument('--'+mode,action='store_true')
    args=a.parse_args()
    if args.freeze:freeze()
    elif args.analyze:analyze()
    else:verify()
