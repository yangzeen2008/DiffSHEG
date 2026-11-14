"""Bounded CPU description of the new C32 saved endpoint and bridge residuals.

No model, Torch, labels, sampler, optimizer or new candidate. Reuses the old
SO(3)/FFT definitions; the jerk vector identity is descriptive, not causal.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_C32_zero_quality_v1 as quality
from assets.audit_c010_ce2_intervention_strength_v1 import arm_coordinates
from utils.c010_es_owned_process import bounded_json,file_binding,require

ATTEMPT=ROOT/'logs/c010_C32_quality_real_20261025T044640Z'
TRAIN=ROOT/'logs/c010_C32_resource_ready_20261025T043205Z'
OUT=ROOT/'logs/c010_C32_residual_transfer_20261025'
OLD_SPECTRUM=ROOT/'assets/analyze_v5_physical_motion_spectrum.py'
read=quality.read


def freeze():
    p=quality.load(ATTEMPT/'enabled_protocol_v1.json');quality.source_checks(p)
    complete=read(ATTEMPT/'actual_run/completion_v1.json');handoff=read(ATTEMPT/'final_handoff_v1.json')
    require(complete['status']=='C32_ZERO_UPDATE_QUALITY_EVALUATION_COMPLETE'
            and handoff['status']=='COMPLETE_C32_QUALITY_AND_CPU_READBACK','Completed saved16 cases')
    index=read(ATTEMPT/'actual_run/capture_index_v1.json')
    quality.index_check(p,index,ATTEMPT/'actual_run',complete['attempt_nonce'])
    worker=read(TRAIN/'actual_run/worker_result_v1.json')
    require(worker['updates']==32 and worker['observation_count']==64,'Complete existing C32 bridge observations')
    # Existing source chain binds the old normalization protocol, not new labels.
    from utils.c010_original_objective_control import source_manifest
    sources=source_manifest();oldpath=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/protocol.json'
    old=read(oldpath);require(hashlib.sha256(oldpath.read_bytes()).hexdigest()==sources[str(oldpath)]['sha256'],'Original bound normalization protocol')
    keys=dict(aa_mean='axis_angle_mean.npy',aa_std='axis_angle_std.npy')
    stats={}
    for name,suffix in keys.items():
        matches=[(k,v) for k,v in old['cache_bindings'].items() if '/train/' in k and k.endswith('/'+suffix)]
        require(len(matches)==1,'One original train normalization file')
        path,sha=matches[0];b=file_binding(ROOT/path);require(b['sha256']==sha,'Original normalization bytes')
        stats[name]=b
    inputs=[file_binding(ATTEMPT/n) for n in ('enabled_protocol_v1.json','final_handoff_v1.json',
        'actual_run/completion_v1.json','actual_run/capture_index_v1.json','actual_run/paired_metrics_v1.json',
        'actual_run/quality_decision_v1.json')]
    inputs += [file_binding(TRAIN/'actual_run/worker_result_v1.json'),worker['observations_binding'],
        file_binding(TRAIN/'actual_run/CPU_artifact_readback_v1.json'),file_binding(oldpath),file_binding(OLD_SPECTRUM),
        file_binding(ROOT/'datasets/beat_bvh_layout.py'),file_binding(__file__)]+list(stats.values())
    inputs += [b for m in index['cases'] for b in (m['arrays_binding'],m['component_manifest_binding'])]
    for b in inputs:require(file_binding(b['path'])==b,'Before-payload input binding')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_C32_saved_residual_transfer_plan_v1',inputs=inputs,
        stats=stats,cases=index['cases'],observations=worker['observations_binding'],reader=file_binding(__file__),
        arm_coordinates=arm_coordinates(),CPU_seconds=180,RSS_bytes=2<<30,output_bytes=32<<20,
        segments=[[0,30],[30,40],[40,50],[50,60]],seams=[30,40,50],fps=15,
        high_band_hz=3,first_velocity_samples=29,later_velocity_samples=9,
        lower_bands_not_reported_for_later_segments=True,
        normalized_offset_definition='per-case/per-segment temporal mean projection energy / total delta energy',
        jerk_definition='principal local relative SO3 log /dt, then two vector differences /dt; no parallel transport',
        jerk_change_identity='E(Jc)-E(Jr) = 2mean(Jr dot deltaJ)+mean(deltaJ dot deltaJ)',
        training_bridge_definition='0/32 fixed eight draws x4 train sources,34-frame instantaneous normalized velocity residual; not deployment stages',
        inference_stage_residuals_archived=False,independent_confirmation=False,quality_gate_unchanged=True,
        new_model_calls=0,new_updates=0,new_AD=0,new_sampling=0,label_payload_reads=0,
        no_frequency_threshold_or_case_selection=True))
    print(json.dumps(dict(status='FROZEN_NEW_C32_SAVED_SUPPORT',cases=16,train_observation_pairs=32)))


def old_math(np,Rotation):
    tree=ast.parse(OLD_SPECTRUM.read_text('utf-8'))
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('axis_angle_rotations','velocity','metrics')]
    require(len(selected)==3,'Exact existing physical/spectrum functions')
    ns=dict(np=np,Rotation=Rotation,math=math)
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[])),str(OLD_SPECTRUM),'exec'),ns)
    return ns


def analyze():
    start=time.monotonic()
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    p=read(OUT/'frozen_plan_v1.json');proc=psutil.Process();peak=0
    def check():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        require(time.monotonic()-start<p['CPU_seconds'] and peak<=p['RSS_bytes'] and not (OUT/'STOP').exists(),'CPU analysis budget/STOP')
    for b in p['inputs']:check();require(file_binding(b['path'])==b,'Frozen analysis input changed')
    ns=old_math(np,Rotation);arm=p['arm_coordinates'];joints=[i//3 for i in arm[::3]]
    names_tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8'))
    names=ast.literal_eval(next(n.value for n in names_tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    groups={side:np.array([i for i,j in enumerate(joints) if names[j].startswith(prefix)])
            for side,prefix in (('left_arm','L'),('right_arm','R'))}
    groups['arm8']=np.arange(8)
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64)
    std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    require(mean.shape==std.shape==(141,) and np.isfinite(mean).all() and np.isfinite(std).all(),'Bound normalization')
    prior=read(ATTEMPT/'actual_run/paired_metrics_v1.json')
    old={(r['clip'],r['seed']):r for r in prior['cases']}
    rows=[];derived={};parity=[];identity_errors=[]
    def projection(delta):
        total=float(np.mean(delta**2));dc=float(np.mean(delta.mean(axis=0,keepdims=True)**2))
        centered=delta-delta.mean(axis=0,keepdims=True)
        require(abs(total-dc-float(np.mean(centered**2)))<1e-15,'Orthogonal offset identity')
        return dict(total_energy=total,constant_energy=dc,variable_energy=total-dc,
                    constant_fraction=None if total==0 else dc/total)
    def energy(x):return float(np.mean(np.sum(x*x,axis=-1)))
    def change(a,b):
        d=b-a;ea=energy(a);eb=energy(b);ed=energy(d);cross=2*float(np.mean(np.sum(a*d,axis=-1)))
        err=abs((eb-ea)-(cross+ed));identity_errors.append(err)
        require(err<=1e-9+1e-12*max(ea,eb),'Jerk vector energy identity')
        return dict(baseline_energy=ea,candidate_energy=eb,delta_energy=eb-ea,
            correction_energy=ed,cross_term=cross,
            correction_RMS_percent=None if ea==0 else 100*math.sqrt(ed/ea),
            cosine=None if ea*ed==0 else cross/(2*math.sqrt(ea*ed)),identity_error=err)
    endpoints=np.arange(3,60);seam=np.array([any(t-3<s<=t for s in p['seams']) for t in endpoints])
    masks=dict(full=np.ones(57,dtype=bool),interior=~seam,seam=seam)
    for i,m in enumerate(p['cases']):
        check()
        with np.load(m['arrays_binding']['path'],allow_pickle=False) as z:
            ref=z['reference_committed'][0].astype(np.float64);cand=z['candidate_committed'][0].astype(np.float64)
        delta=cand[:,arm]-ref[:,arm]
        rot=[ns['axis_angle_rotations'](x[:,:141],mean,std) for x in (ref,cand)]
        velocities=[ns['velocity'](r)[:,joints]*math.pi/180*15 for r in rot]
        jerks=[np.diff(v,n=2,axis=0)*15**2 for v in velocities]
        derived[f'case{i}_delta']=delta;derived[f'case{i}_reference_jerk']=jerks[0];derived[f'case{i}_candidate_jerk']=jerks[1]
        decomposition={}
        accepted=old[m['identity']['clip'],m['identity']['seed']]
        for side,ids in groups.items():
            decomposition[side]={region:change(jerks[0][mask][:,ids],jerks[1][mask][:,ids]) for region,mask in masks.items()}
            if side=='arm8':continue
            for track,key in enumerate(('baseline','candidate')):
                for region in masks:
                    a=decomposition[side][region][('baseline_energy','candidate_energy')[track]]
                    b=accepted[key]['self_motion']['gesture_jerk/'+region+'/'+side]['prediction_energy']
                    error=abs(a-b);parity.append(error/max(1.,abs(b)))
                    require(error<=1e-7+1e-9*abs(b),'Existing accepted physical jerk parity')
        segments=[]
        for si,(a,b) in enumerate(p['segments']):
            # Each commit separately: no seam-crossing velocities in FFT.
            spectra=[ns['metrics'](r[a:b],joints) for r in rot]
            high=[x['velocity_high_band_rms_deg_per_frame'] for x in spectra]
            segments.append(dict(frames=[a,b],velocity_samples=b-a-1,
                normalized_delta=projection(delta[a:b]),baseline_high_RMS=high[0],candidate_high_RMS=high[1],
                high_RMS_percent_change=None if high[0]==0 else 100*(high[1]/high[0]-1)))
        rows.append(dict(identity=m['identity'],full_normalized_delta=projection(delta),segments=segments,jerk=decomposition))
    bridge=[]
    with np.load(p['observations']['path'],allow_pickle=False) as z:
        require(len(z.files)==128,'64 archived hidden/residual observations')
        for source in range(4):
            for draw in range(8):
                check();prefix=f'r{source}_d{draw}'
                a=z['s0_'+prefix+'_residual'];b=z['s32_'+prefix+'_residual']
                require(a.shape==b.shape==(1,34,24) and not np.any(a),'Zero original bridge residual')
                require(np.array_equal(z['s0_'+prefix+'_hidden'],z['s32_'+prefix+'_hidden']),'Fixed bridge hidden input')
                value=b[0].astype(np.float64);derived['bridge_'+prefix]=value
                bridge.append(dict(source_index=source,draw=draw,window_index=draw//2,
                    full34=projection(value),frame20_30=projection(value[20:30]),
                    note='instantaneous training bridge; frame20:30 is literal support, not an archived sampled prefix mask'))
    aggregate={}
    for side in groups:
        aggregate[side]={}
        for region in masks:
            r=[x['jerk'][side][region] for x in rows]
            v={key:float(np.mean([x[key] for x in r])) for key in ('baseline_energy','candidate_energy','correction_energy','cross_term')}
            v.update(RMS_percent_change=100*(math.sqrt(v['candidate_energy']/v['baseline_energy'])-1),
                correction_RMS_percent=100*math.sqrt(v['correction_energy']/v['baseline_energy']),
                cross_percent_of_baseline_energy=100*v['cross_term']/v['baseline_energy'],
                self_percent_of_baseline_energy=100*v['correction_energy']/v['baseline_energy'],
                cases_cross_positive=sum(x['cross_term']>0 for x in r),cases_energy_increased=sum(x['delta_energy']>0 for x in r))
            aggregate[side][region]=v
    def med(values):return float(np.median(values))
    spectral={}
    for label,indices in (('first30',[0]),('later10',[1,2,3])):
        selected=[r['segments'][k] for r in rows for k in indices]
        ea=float(np.mean([x['baseline_high_RMS']**2 for x in selected]));eb=float(np.mean([x['candidate_high_RMS']**2 for x in selected]))
        spectral[label]=dict(count=len(selected),velocity_samples=selected[0]['velocity_samples'],
            baseline_pooled_RMS=math.sqrt(ea),candidate_pooled_RMS=math.sqrt(eb),RMS_percent_change=100*(math.sqrt(eb/ea)-1),
            cases_increased=sum(x['candidate_high_RMS']>x['baseline_high_RMS'] for x in selected))
    with (OUT/'derived_vectors_v1.npz').open('xb') as f:np.savez(f,**derived)
    for b in p['inputs']:check();require(file_binding(b['path'])==b,'Read-only input changed')
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU arrays only')
    result=dict(schema='c010_C32_saved_residual_transfer_v1',status='COMPLETE_SAVED_SUPPORT_DESCRIPTION_NOT_CAUSAL',
        cases=rows,bridge=bridge,aggregate_jerk=aggregate,spectrum=spectral,
        offset_summary=dict(full60_median_fraction=med([r['full_normalized_delta']['constant_fraction'] for r in rows]),
            segment_median_fraction=med([s['normalized_delta']['constant_fraction'] for r in rows for s in r['segments']]),
            bridge34_median_fraction=med([r['full34']['constant_fraction'] for r in bridge]),
            bridge20_30_median_fraction=med([r['frame20_30']['constant_fraction'] for r in bridge])),
        physical_jerk_parity_max_relative_error=max(parity),energy_identity_max_absolute_error=max(identity_errors),
        derived_binding=file_binding(OUT/'derived_vectors_v1.npz'),plan_binding=file_binding(OUT/'frozen_plan_v1.json'),
        CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak,new_model_calls=0,new_updates=0,new_AD=0,
        new_sampling=0,label_payload_reads=0,quality_gate_changed=False,old_quality_STOP_preserved=True,
        inference_stage_residuals_archived=False,independent_confirmation=False)
    bounded_json(OUT/'analysis_result_v1.json',result)
    print(json.dumps({k:result[k] for k in ('status','offset_summary','aggregate_jerk','spectrum','CPU_seconds','physical_jerk_parity_max_relative_error')}))


def readback():
    """Scalar fsum readback of saved vectors, no physical geometry/FFT replay."""
    start=time.monotonic()
    import numpy as np
    p=read(OUT/'frozen_plan_v1.json');r=read(OUT/'analysis_result_v1.json')
    require(file_binding(r['derived_binding']['path'])==r['derived_binding'],'Bound derived vectors')
    count=0;largest=0.
    def equal(a,b):
        nonlocal count,largest
        count+=1;largest=max(largest,abs(a-b)/max(1.,abs(b)))
        require(abs(a-b)<=1e-8+1e-11*abs(b),'Alternative scalar readback')
    endpoints=range(3,60);masks={region:[i for i,t in enumerate(endpoints)
        if region=='full' or any(t-3<s<=t for s in (30,40,50))==(region=='seam')]
        for region in ('full','interior','seam')}
    names=ast.literal_eval(next(n.value for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8')).body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    joints=[i//3 for i in p['arm_coordinates'][::3]]
    with np.load(r['derived_binding']['path'],allow_pickle=False) as z:
        for i,row in enumerate(r['cases']):
            a=z[f'case{i}_reference_jerk'];b=z[f'case{i}_candidate_jerk']
            for side,regions in row['jerk'].items():
                ids=[j for j,k in enumerate(joints) if side=='arm8' or names[k].startswith('L' if side=='left_arm' else 'R')]
                for region,v in regions.items():
                    pairs=[(float(a[t,j,k]),float(b[t,j,k])) for t in masks[region] for j in ids for k in range(3)]
                    n=len(masks[region])*len(ids)
                    equal(math.fsum(x*x for x,y in pairs)/n,v['baseline_energy'])
                    equal(math.fsum(y*y for x,y in pairs)/n,v['candidate_energy'])
                    equal(math.fsum((y-x)**2 for x,y in pairs)/n,v['correction_energy'])
                    equal(2*math.fsum(x*(y-x) for x,y in pairs)/n,v['cross_term'])
            d=z[f'case{i}_delta'].tolist();means=[math.fsum(row[j] for row in d)/60 for j in range(24)]
            equal(math.fsum(v*v for row in d for v in row)/(60*24),row['full_normalized_delta']['total_energy'])
            equal(math.fsum(x*x for x in means)/24,row['full_normalized_delta']['constant_energy'])
        for row in r['bridge']:
            v=z[f"bridge_r{row['source_index']}_d{row['draw']}"].tolist()
            for field,values in (('full34',v),('frame20_30',v[20:30])):
                means=[math.fsum(x[j] for x in values)/len(values) for j in range(24)]
                equal(math.fsum(x*x for values_row in values for x in values_row)/(len(values)*24),row[field]['total_energy'])
                equal(math.fsum(x*x for x in means)/24,row[field]['constant_energy'])
    for b in p['inputs']:require(file_binding(b['path'])==b,'Original inputs unchanged after scalar readback')
    require(time.monotonic()-start<90,'Readback90second bound')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='SAVED_VECTOR_SCALARS_READBACK_PASS',checked=count,
        maximum_relative_or_unit_absolute_difference=largest,geometry_and_FFT_independently_recomputed=False,
        CPU_seconds=time.monotonic()-start,new_model_calls=0,new_updates=0,new_AD=0,label_payload_reads=0,
        analysis_binding=file_binding(OUT/'analysis_result_v1.json')))
    print(json.dumps(dict(status='SCALAR_READBACK_PASS',checked=count,largest=largest)))


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for mode in ('freeze','analyze','readback'):g.add_argument('--'+mode,action='store_true')
    a=q.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:readback()
