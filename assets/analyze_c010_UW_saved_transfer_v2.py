"""New U/W saved endpoint effects, reusing C32 DC/AC and SO(3) definitions.

No model, GT payload, sampling, AD, training, smoothing or candidate changes.
"""
import argparse
import ast
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_cache_completion_contract_v4 as C
from assets.analyze_c010_C32_residual_transfer_v1 import old_math
from assets.audit_c010_ce2_intervention_strength_v1 import arm_coordinates
from utils.c010_es_owned_process import bounded_json,file_binding,require

ACTUAL=ROOT/'logs/c010_cache_completion_v4_real_20261025T135818Z'
OLD_PLAN=ROOT/'logs/c010_C32_residual_transfer_20261025/frozen_plan_v1.json'
BRIDGE=ROOT/'logs/c010_x2_learning_real_20261025T095851Z/saved_response_summary_v1/response_summary_v1.json'
OUT=ROOT/'logs/c010_UW_saved_transfer_v2_20261025'
PAIRS={'U_minus_E9':('E9','U'),'W_minus_E9':('E9','W'),'U_minus_C32':('C32','U'),'W_minus_C32':('C32','W'),'W_minus_U':('U','W')}


def freeze():
    p=C.load(ACTUAL/'enabled_protocol_v4.json');t=C.read(ACTUAL/'actual_run/owner_token_v1.json');index,_=C.label_barrier(p,t,ACTUAL/'actual_run')
    audit=C.read(ACTUAL/'CPU_result_audit_v5.json');require(audit['quality_metrics_complete'] and audit['every_scalar_exact'] and audit['decision']=='NO_MATCHED_JOINT_SUPPORT_STOP','Exact complete current32 quality evidence')
    for b in audit['bindings']:require(file_binding(b['path'])==b,'Current completed evidence bytes')
    old=C.read(OLD_PLAN);old_index=next(b for b in old['inputs'] if b['path'].endswith('/actual_run/capture_index_v1.json') or b['path'].endswith('\\actual_run\\capture_index_v1.json'))
    require(file_binding(old_index['path'])==old_index,'Original C32 fixed16 raw index');c32=C.read(old_index['path'])['cases']
    require(len(c32)==16 and len(index['cases'])==32,'Whole fixed support, never selected examples')
    cases=[]
    for i,base in enumerate(c32):
        u,w=index['cases'][i],index['cases'][i+16];cm=C.read(base['component_manifest_binding']['path'])
        require(base['identity']==cm['identity']==u['identity']==w['identity'] and base['head_sha256']==u['base_sha256']==w['base_sha256'],'Same case and frozen shared C32 base')
        require(all(cm[k]==u[k]==w[k] for k in ('conditions_sha256','noise_sha256')),'Exact conditioning and paired noise')
        cases.append(dict(identity=u['identity'],C32=base,U=u,W=w))
    inputs=[file_binding(x) for x in (ACTUAL/'enabled_protocol_v4.json',ACTUAL/'CPU_result_audit_v5.json',ACTUAL/'final_handoff_v5.json',ACTUAL/'actual_run/capture_index_v1.json',ACTUAL/'actual_run/paired_metrics_v1.json',ACTUAL/'actual_run/quality_decision_v1.json',OLD_PLAN,BRIDGE,__file__,ROOT/'assets/analyze_c010_C32_residual_transfer_v1.py',ROOT/'assets/analyze_v5_physical_motion_spectrum.py',ROOT/'datasets/beat_bvh_layout.py')]
    inputs += [old_index,p['cached_C32_metrics_binding']]+list(old['stats'].values())
    inputs += [b for row in cases for key in ('C32','U','W') for name,b in row[key].items() if name in ('arrays_binding','manifest_binding','component_manifest_binding')]
    inputs=list({b['path']:b for b in inputs}.values())
    for b in inputs:require(file_binding(b['path'])==b,'Frozen input bytes before reading arrays')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_UW_saved_transfer_plan_v1',cases=cases,inputs=inputs,stats=old['stats'],arm_coordinates=arm_coordinates(),
        capture_shape=[1,60,192],prior_reader_failure_binding=file_binding(ROOT/'logs/c010_UW_saved_transfer_20261025/reader_failure_v1.json'),comparisons=PAIRS,segments=[[0,30],[30,40],[40,50],[50,60]],seams=[30,40,50],fps=15,CPU_seconds=180,RSS_bytes=2<<30,output_bytes=32<<20,
        metrics='Normalized per-coordinate temporal-mean/centered projection and normalized correction size; existing local SO3 jerk vector energy identity',
        no_new_FFT=True,no_label_payload=True,no_bridge_payload=True,bridge_summary_descriptive_only=True,bridge_and_development_not_matched_sources=True,
        parameter_to_ODE_stage_transfer_causally_identified=False,inference_stage_residuals_archived=False,
        new_model_calls=0,new_sampling=0,new_AD=0,new_updates=0,label_payload_reads=0,quality_gate_unchanged=True))
    print(dict(status='FROZEN_NEW_UW_ALL16_AND_SHARED_BASE',comparisons=5,cases=16))


def analyze():
    started=time.monotonic()
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    plan=C.read(OUT/'frozen_plan_v1.json');process=psutil.Process();peak=0
    def check():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);require(time.monotonic()-started<180 and peak<2<<30 and not (OUT/'STOP').exists(),'CPU budget and STOP')
    for b in plan['inputs']:check();require(file_binding(b['path'])==b,'Frozen new analysis input')
    math_old=old_math(np,Rotation);arm=plan['arm_coordinates'];joints=[i//3 for i in arm[::3]]
    names=ast.literal_eval(next(n.value for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8')).body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='CANONICAL_SPINE_NECK_141_JOINTS' for x in n.targets)))
    groups={s:[i for i,j in enumerate(joints) if names[j].startswith(prefix)] for s,prefix in (('left_arm','L'),('right_arm','R'))};groups['arm8']=list(range(8))
    endpoints=np.arange(3,60);seam=np.array([any(t-3<s<=t for s in plan['seams']) for t in endpoints]);masks=dict(full=np.ones(57,dtype=bool),interior=~seam,seam=seam)
    mean=np.load(plan['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64);std=np.maximum(np.load(plan['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    require(mean.shape==std.shape==(141,) and np.isfinite(mean).all() and np.isfinite(std).all(),'Existing train normalization')
    current=C.read(ACTUAL/'actual_run/paired_metrics_v1.json');p=C.read(ACTUAL/'enabled_protocol_v4.json');prior=C.read(p['cached_C32_metrics_binding']['path'])
    scores={(x['scheme'],x['clip'],x['seed']):x for x in current['cases']};old={(x['clip'],x['seed']):x for x in prior['cases']}
    rows=[];vectors={};parity=[];identity_errors=[]
    def projection(delta,base):
        center=delta-delta.mean(axis=0,keepdims=True);total=float(np.mean(delta*delta));dc=float(np.mean(delta.mean(axis=0,keepdims=True)**2));ac=float(np.mean(center*center));den=float(np.mean((base-base.mean(axis=0,keepdims=True))**2))
        require(abs(total-dc-ac)<1e-15+1e-12*total,'Orthogonal temporal projection identity')
        return dict(total_energy=total,constant_energy=dc,variable_energy=ac,constant_fraction=None if total==0 else dc/total,
            baseline_centered_energy=den,total_RMS_percent=None if den==0 else 100*math.sqrt(total/den),variable_RMS_percent=None if den==0 else 100*math.sqrt(ac/den))
    def energy(x):return float(np.mean(np.sum(x*x,axis=-1)))
    def change(a,b):
        d=b-a;ea,eb,ed=energy(a),energy(b),energy(d);cross=2*float(np.mean(np.sum(a*d,axis=-1)));error=abs((eb-ea)-(ed+cross));identity_errors.append(error)
        require(error<1e-9+1e-12*max(ea,eb),'Physical jerk energy identity')
        return dict(baseline_energy=ea,candidate_energy=eb,correction_energy=ed,cross_term=cross,delta_energy=eb-ea,identity_error=error)
    for i,row in enumerate(plan['cases']):
        check();tracks={}
        for name in ('C32','U','W'):
            with np.load(row[name]['arrays_binding']['path'],allow_pickle=False) as z:
                ref=z['reference_committed'][0];cand=z['candidate_committed'][0]
                require(ref.shape==cand.shape==(60,192) and np.isfinite(ref).all() and np.isfinite(cand).all(),'Finite full committed output')
                if 'E9' in tracks:require(np.array_equal(tracks['E9'],ref),'Raw E9 references exactly equal across C32/U/W')
                else:tracks['E9']=ref.copy()
                tracks[name]=cand.copy()
        other=[x for x in range(192) if x not in arm]
        require(all(np.array_equal(tracks['E9'][:,other],tracks[x][:,other]) for x in ('C32','U','W')),'Protected non-arm output remains exact')
        jerks={}
        for name,values in tracks.items():
            rot=math_old['axis_angle_rotations'](values[:,:141].astype(np.float64),mean,std)
            velocity=math_old['velocity'](rot)[:,joints]*math.pi/180*15;jerks[name]=np.diff(velocity,n=2,axis=0)*15**2;vectors[f'case{i}_{name}_jerk']=jerks[name]
            accepted=(old[(row['identity']['clip'],row['identity']['seed'])]['candidate'] if name=='C32' else scores[(row['U' if name=='E9' else name]['scheme'],row['identity']['clip'],row['identity']['seed'])]['baseline' if name=='E9' else 'candidate'])
            for side in ('left_arm','right_arm'):
                for region,mask in masks.items():
                    value=energy(jerks[name][mask][:,groups[side]]);wanted=accepted['self_motion']['gesture_jerk/'+region+'/'+side]['prediction_energy'];error=abs(value-wanted)/max(1.,abs(wanted));parity.append(error)
                    require(abs(value-wanted)<1e-7+1e-9*abs(wanted),'Original accepted quality jerk parity')
        comparisons={}
        for label,(a,b) in PAIRS.items():
            baseline=tracks[a][:,arm].astype(np.float64);delta=tracks[b][:,arm].astype(np.float64)-baseline;vectors[f'case{i}_{label}_delta']=delta;vectors[f'case{i}_{label}_baseline']=baseline
            comparisons[label]=dict(full60=projection(delta,baseline),segments=[dict(frames=[x,y],**projection(delta[x:y],baseline[x:y])) for x,y in plan['segments']],
                jerk={side:{region:change(jerks[a][mask][:,ids],jerks[b][mask][:,ids]) for region,mask in masks.items()} for side,ids in groups.items()})
        rows.append(dict(identity=row['identity'],comparisons=comparisons))
    summaries={}
    def stats(values):
        values=[x for x in values if x is not None];return dict(count=len(values),minimum=min(values),median=float(np.median(values)),maximum=max(values))
    for label in PAIRS:
        selected=[r['comparisons'][label] for r in rows];agg={}
        for side in groups:
            agg[side]={}
            for region in masks:
                rr=[x['jerk'][side][region] for x in selected];v={k:math.fsum(x[k] for x in rr)/16 for k in ('baseline_energy','candidate_energy','correction_energy','cross_term')};ea=v['baseline_energy'];ed=v['correction_energy']
                v.update(RMS_percent_change=100*(math.sqrt(v['candidate_energy']/ea)-1),correction_RMS_percent=100*math.sqrt(ed/ea),cross_percent=100*v['cross_term']/ea,self_percent=100*ed/ea,
                    cosine=None if ea*ed==0 else v['cross_term']/(2*math.sqrt(ea*ed)),cases_increased=sum(x['delta_energy']>0 for x in rr));agg[side][region]=v
        summaries[label]=dict(full60_constant_fraction=stats([x['full60']['constant_fraction'] for x in selected]),segment_constant_fraction=stats([s['constant_fraction'] for x in selected for s in x['segments']]),
            total_RMS_percent=stats([x['full60']['total_RMS_percent'] for x in selected]),variable_RMS_percent=stats([x['full60']['variable_RMS_percent'] for x in selected]),aggregate_jerk=agg)
    ratios=[]
    for row in rows:
        u=row['comparisons']['U_minus_C32']['full60'];w=row['comparisons']['W_minus_C32']['full60'];ratios.append(dict(identity=row['identity'],W_over_U_AC_RMS=math.sqrt(w['variable_energy']/u['variable_energy']),W_over_U_total_RMS=math.sqrt(w['total_energy']/u['total_energy'])))
    with (OUT/'derived_vectors_v1.npz').open('xb') as f:np.savez(f,**vectors)
    for b in plan['inputs']:check();require(file_binding(b['path'])==b,'Read-only input unchanged')
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Array-only analysis')
    result=dict(schema='c010_UW_saved_transfer_v1',status='COMPLETE_NEW_UW_SAVED_EFFECT_DESCRIPTION_NOT_CAUSAL',cases=rows,summaries=summaries,paired_W_over_U_new_effect=ratios,
        paired_AC_RMS_ratio_summary=stats([x['W_over_U_AC_RMS'] for x in ratios]),bridge_summary_binding=file_binding(BRIDGE),
        original_jerk_parity_checks=len(parity),original_jerk_parity_max_error=max(parity),energy_identity_max_error=max(identity_errors),
        derived_binding=file_binding(OUT/'derived_vectors_v1.npz'),plan_binding=file_binding(OUT/'frozen_plan_v1.json'),CPU_seconds=time.monotonic()-started,sampled_peak_RSS_bytes=peak,
        new_model_calls=0,new_sampling=0,new_AD=0,new_updates=0,label_payload_reads=0,inference_stage_residuals_archived=False,independent_confirmation=False,old_quality_STOP_preserved=True)
    require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<32<<20,'Output budget')
    bounded_json(OUT/'analysis_result_v1.json',result)
    print(dict(status=result['status'],parity_checks=len(parity),parity_error=max(parity),paired_AC_RMS_ratio_summary=result['paired_AC_RMS_ratio_summary'],seconds=result['CPU_seconds']))


def readback():
    start=time.monotonic()
    import numpy as np
    p=C.read(OUT/'frozen_plan_v1.json');r=C.read(OUT/'analysis_result_v1.json');require(file_binding(r['derived_binding']['path'])==r['derived_binding'],'Bound new vectors');count=0;largest=0.
    def equal(a,b):
        nonlocal count,largest
        count+=1;largest=max(largest,abs(a-b)/max(1.,abs(b)));require(abs(a-b)<=1e-8+1e-11*abs(b),'Independent scalar fsum readback')
    names=ast.literal_eval(next(n.value for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8')).body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='CANONICAL_SPINE_NECK_141_JOINTS' for x in n.targets)))
    joints=[i//3 for i in p['arm_coordinates'][::3]]
    with np.load(r['derived_binding']['path'],allow_pickle=False) as z:
        for i,row in enumerate(r['cases']):
            for label,(a,b) in PAIRS.items():
                d=z[f'case{i}_{label}_delta'].tolist();base=z[f'case{i}_{label}_baseline'].tolist();v=row['comparisons'][label]
                for x,y,saved in [(0,60,v['full60'])]+[(x,y,s) for (x,y),s in zip(p['segments'],v['segments'])]:
                    dd=d[x:y];bb=base[x:y];n=y-x;mu=[math.fsum(t[k] for t in dd)/n for k in range(24)];mb=[math.fsum(t[k] for t in bb)/n for k in range(24)]
                    equal(math.fsum(t[k]**2 for t in dd for k in range(24))/(n*24),saved['total_energy']);equal(math.fsum(t*t for t in mu)/24,saved['constant_energy'])
                    equal(math.fsum((t[k]-mu[k])**2 for t in dd for k in range(24))/(n*24),saved['variable_energy']);equal(math.fsum((t[k]-mb[k])**2 for t in bb for k in range(24))/(n*24),saved['baseline_centered_energy'])
                aa=z[f'case{i}_{a}_jerk'];bb=z[f'case{i}_{b}_jerk']
                for side,regions in v['jerk'].items():
                    ids=[j for j,k in enumerate(joints) if side=='arm8' or names[k].startswith('L' if side=='left_arm' else 'R')]
                    for region,saved in regions.items():
                        indices=[j for j,t in enumerate(range(3,60)) if region=='full' or any(t-3<s<=t for s in p['seams'])==(region=='seam')];n=len(indices)*len(ids)
                        pairs=[(float(aa[t,j,k]),float(bb[t,j,k])) for t in indices for j in ids for k in range(3)]
                        equal(math.fsum(x*x for x,y in pairs)/n,saved['baseline_energy']);equal(math.fsum(y*y for x,y in pairs)/n,saved['candidate_energy'])
                        equal(math.fsum((y-x)**2 for x,y in pairs)/n,saved['correction_energy']);equal(2*math.fsum(x*(y-x) for x,y in pairs)/n,saved['cross_term'])
    for b in p['inputs']:require(file_binding(b['path'])==b,'Original inputs unchanged after readback')
    require(time.monotonic()-start<90 and 'torch' not in sys.modules,'CPU-only readback budget')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='NEW_UW_SAVED_SCALARS_READBACK_PASS',checked=count,maximum_relative_or_unit_absolute_difference=largest,geometry_independently_recomputed=False,
        analysis_binding=file_binding(OUT/'analysis_result_v1.json'),CPU_seconds=time.monotonic()-start,new_model_calls=0,new_AD=0,new_updates=0,label_payload_reads=0))
    print(dict(status='NEW_UW_SCALAR_READBACK_PASS',checked=count,largest=largest))


if __name__=='__main__':
    q=argparse.ArgumentParser();g=q.add_mutually_exclusive_group(required=True)
    for x in ('freeze','analyze','readback'):g.add_argument('--'+x,action='store_true')
    a=q.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:readback()
