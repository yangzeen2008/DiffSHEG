"""Describe new saved W544-vs-W32 amplitude changes; no model, GT or candidates."""
import argparse
import ast
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
NEW=ROOT/'logs/c010_W544_quality_real_20261025T181929Z'
OUT=ROOT/'logs/c010_W544_amplitude_origin_20261026'
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def verify(bindings):
    for b in bindings:require(file_binding(b['path'])==b,'Exact frozen input bytes')
SPANS=[(0,60)]+[(a,a+10) for a in range(0,60,10)]
SEGMENTS=[(0,30),(30,40),(40,50),(50,60)]
TRACKS=('E9','W32','W544')


def freeze():
    h=read(NEW/'final_handoff_v1.json');verify(h['bindings'])
    require(h['status']=='W544_FIXED16_ZERO_UPDATE_QUALITY_COMPLETE' and h['completed_cases']==16 and h['updates']==0
        and h['decision']=='NO_W544_MATCHED_JOINT_SUPPORT_STOP','Complete actual fixed16 quality before diagnostics')
    p=read(NEW/'enabled_protocol_v1.json');idx=read(NEW/'actual_run/capture_index_v1.json')['cases'];old=p['historical_cases']
    metrics=read(NEW/'actual_run/paired_metrics_v1.json')['cases'];cases=[]
    for i,(n,o,m) in enumerate(zip(idx,old,metrics)):
        w=o['W'];require(n['index']==i and n['identity']==w['identity']=={k:m[k] for k in n['identity']} and n['endpoint_absolute_step']==544
            and w['endpoint_update']==32 and all(n[k]==w[k] for k in ('conditions_sha256','noise_sha256','base_sha256')),'Fixed paired new544/old32 identities and context')
        cases.append(dict(identity=n['identity'],new_arrays=n['arrays_binding'],old_arrays=w['arrays_binding'],new_manifest=n['manifest_binding'],old_manifest=w['manifest_binding']))
    require(len(cases)==16,'Whole declared support, no selection')
    paths=[__file__,NEW/'final_handoff_v1.json',NEW/'enabled_protocol_v1.json',NEW/'actual_run/capture_index_v1.json',NEW/'actual_run/paired_metrics_v1.json',
        NEW/'actual_run/quality_decision_v1.json',NEW/'actual_run/strength_v1.json',p['saved_W32_metrics_binding']['path'],
        ROOT/'utils/rollout_objectives.py',ROOT/'datasets/rotation_converter.py',ROOT/'datasets/beat_bvh_layout.py',
        ROOT/'assets/analyze_v5_physical_motion_spectrum.py',ROOT/'paper-workbench/records/2026-10-25-c010-UW-saved-motion-transfer.md']
    bindings=[file_binding(x) for x in paths]+list(p['stats'].values())+[v for c in cases for k,v in c.items() if k!='identity'];verify(bindings)
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_W544_amplitude_origin_plan_v1',inputs=bindings,cases=cases,stats=p['stats'],arm_coordinates=p['historical_arm_coordinates'],
        metrics_binding=file_binding(NEW/'actual_run/paired_metrics_v1.json'),old_metrics_binding=p['saved_W32_metrics_binding'],
        segments=SEGMENTS,spans=SPANS,tracks=TRACKS,fps=15,
        pair_policy='Original ordered frame pairs including self, equal joint weights. Full60 squared amplitude partitioned into 4x4 submission segment pair cells.',
        target_recovery='No label load. Intersect nonnegative A_track +/- archived absolute_error for E9/W32/W544; accept only unique roots matching all3 within 1e-8+1e-9*scale, otherwise signed target unknown.',
        error_partition='For full60, deltaA=deltaM/(A544+A32). Assign within/cross deltaM to delta absolute error with s=delta_error/deltaA. Require |s|<=1 within numerical tolerance; no new candidate motion.',
        target_tolerance_absolute=1e-8,target_tolerance_relative=1e-9,
        new_scope='New full W544-vs-W32 endpoints only; original C32/U/W32 studies reused, not rerun',
        cannot_attribute_to_DC_AC_or_ODE_stage=True,cross_pairs_are_not_seam_stencil_or_algorithm_causality=True,
        CPU_seconds=180,RSS_bytes=2<<30,output_bytes=32<<20,new_model_calls=0,new_sampling=0,new_AD=0,new_updates=0,label_payload_reads=0,quality_STOP_unchanged=True,queued_actions=[]))
    print('FROZEN_NEW_W544_AMPLITUDE_PARTITION_NO_NEW_INFERENCE')


def analyze():
    started=time.monotonic()
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    p=read(OUT/'frozen_plan_v1.json');verify(p['inputs']);peak=0;proc=psutil.Process()
    def check():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);require(time.monotonic()-started<p['CPU_seconds'] and peak<p['RSS_bytes'] and not (OUT/'STOP').exists(),'Bounded CPU diagnostic')
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text(encoding='utf-8'))
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='CANONICAL_SPINE_NECK_141_JOINTS' for x in n.targets)))
    joints=[j//3 for j in p['arm_coordinates'][::3]];groups={s:[k for k,j in enumerate(joints) if names[j].startswith(prefix)] for s,prefix in (('left_arm','L'),('right_arm','R'))}
    require(all(len(x)==4 for x in groups.values()),'Canonical four joints each side')
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64);std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    old_rows={(x['clip'],x['seed']):x for x in read(p['old_metrics_binding']['path'])['cases'] if x['scheme']=='fresh_symmetric_whitened'}
    new_rows=read(p['metrics_binding']['path'])['cases'];strength=read(NEW/'actual_run/strength_v1.json')['cases']
    labels=np.repeat(np.arange(4),[30,10,10,10]);same=labels[:,None]==labels[None,:];require(int(same.sum())==1200,'Exactly one-third ordered pairs within submission segments')
    interior=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    rows=[];saved={};parity=[];jerk_checks=0;recovered=0;ambiguous=0
    def root(amps,errors):
        tol=p['target_tolerance_absolute']+p['target_tolerance_relative']*max(1.,*amps,*errors)
        candidates=[]
        for target in (amps[0]-errors[0],amps[0]+errors[0]):
            if target>=-tol and all(abs(abs(a-max(0.,target))-e)<=tol for a,e in zip(amps,errors)):
                target=max(0.,target)
                if not any(abs(target-x)<=tol for x in candidates):candidates.append(target)
        require(candidates,'Original amplitude error witnesses disagree with saved raw SO3 definition')
        return (candidates[0] if len(candidates)==1 else None),tol
    for i,c in enumerate(p['cases']):
        check()
        with np.load(c['new_arrays']['path'],allow_pickle=False) as z,np.load(c['old_arrays']['path'],allow_pickle=False) as o:
            raw={'E9':z['reference_committed'][0].copy(),'W544':z['candidate_committed'][0].copy(),'W32':o['candidate_committed'][0].copy()}
            require(np.array_equal(raw['E9'],o['reference_committed'][0]),'Exact saved E9 reference')
        other=[j for j in range(192) if j not in p['arm_coordinates']]
        require(all(x.shape==(60,192) and x.dtype==np.float32 and np.isfinite(x).all() and np.array_equal(x[:,other],raw['E9'][:,other]) for x in raw.values()),'Original finite shapes and unchanged protected channels')
        pairs={};jerks={}
        for name,x in raw.items():
            aa=(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)[:,joints]
            R=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,8,3,3)
            rel=np.swapaxes(R[:,None],-1,-2)@R[None,:]
            v=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(60,60,8,3);pairs[name]=np.sum(v*v,axis=-1)
            velocity=Rotation.from_matrix((np.swapaxes(R[:-1],-1,-2)@R[1:]).reshape(-1,3,3)).as_rotvec().reshape(59,8,3)*15
            jerks[name]=np.diff(velocity,n=2,axis=0)*15**2;saved[f'c{i}_{name}_pair2']=pairs[name];saved[f'c{i}_{name}_jerk']=jerks[name]
        nm=new_rows[i];om=old_rows[(c['identity']['clip'],c['identity']['seed'])]
        require(all(nm['candidate'][k]==om['candidate'][k] for k in ('target_sha256','conditions_sha256','noise_sha256')),'Shared original target/conditioning/noise digests')
        case=dict(identity=c['identity'],arms={})
        for side,ids in groups.items():
            full={};spanrows=[]
            for a,b in SPANS:
                amps=[float(np.sqrt(pairs[n][a:b,a:b][:,:,ids].mean())) for n in TRACKS]
                prefix=('full' if (a,b)==(0,60) else 'block')+f'/{a}:{b}/gesture_pairwise_rms_radians/{side}'
                errors=[m['native173']['amplitude_absolute_error/'+prefix] for m in (nm['baseline'],om['candidate'],nm['candidate'])]
                target,tol=root(amps,errors)
                if target is not None:
                    recovered+=1
                    for amp,error in zip(amps,errors):parity.append(abs(abs(amp-target)-error));require(parity[-1]<=tol,'Original absolute amplitude parity')
                else:ambiguous+=1
                deltaA=amps[2]-amps[1];deltaError=errors[2]-errors[1]
                require(abs(deltaError)<=abs(deltaA)+2*tol,'Absolute amplitude error is one-Lipschitz')
                row=dict(span=[a,b],amplitudes=dict(zip(TRACKS,amps)),archived_absolute_errors=dict(zip(TRACKS,errors)),target_amplitude_from_archived_errors=target,
                    target_sign_unknown=target is None,delta_amplitude=deltaA,delta_absolute_error=deltaError,
                    before_signed_error=None if target is None else amps[1]-target,after_signed_error=None if target is None else amps[2]-target)
                spanrows.append(row)
                if (a,b)==(0,60):
                    cells={}
                    for name in TRACKS:
                        arr=pairs[name][:,:,ids];cells[name]=[[float(arr[x:y,u:v].sum()/ (3600*len(ids))) for u,v in SEGMENTS] for x,y in SEGMENTS]
                        require(abs(math.fsum(v for rr in cells[name] for v in rr)-amps[TRACKS.index(name)]**2)<1e-12,'Exact 4x4 pair amplitude energy partition')
                    within=math.fsum(cells['W544'][j][j]-cells['W32'][j][j] for j in range(4))
                    cross=math.fsum(cells['W544'][j][k]-cells['W32'][j][k] for j in range(4) for k in range(4) if j!=k)
                    require(abs((within+cross)-deltaA*(amps[2]+amps[1]))<1e-12,'Exact squared-amplitude change partition')
                    factor=0. if abs(deltaA)<1e-15 and abs(deltaError)<2*tol else deltaError/deltaA
                    contrib=[factor*x/(amps[2]+amps[1]) for x in (within,cross)]
                    require(abs(sum(contrib)-deltaError)<2*tol,'Exact archived amplitude-error change partition')
                    full=dict(**row,weighted_pair_energy_cells=cells,delta_squared_amplitude_within=within,delta_squared_amplitude_cross=cross,
                        within_pair_delta_energy_per_pair=within/(1/3),cross_pair_delta_energy_per_pair=cross/(2/3),
                        error_change_within=contrib[0],error_change_cross=contrib[1],absolute_error_secant_factor=factor)
            je={name:float(np.mean(np.sum(jerks[name][interior][:,ids]**2,axis=-1))) for name in TRACKS}
            for name in TRACKS:
                old=strength[i]['arms'][side][name+'_energy'];require(abs(je[name]-old)<1e-7+1e-9*abs(old),'Original scored physical jerk parity');jerk_checks+=1
            full['jerk_energies']=je;full['jerk_RMS_delta_vs_W32']=math.sqrt(je['W544'])-math.sqrt(je['W32'])
            case['arms'][side]=dict(full=full,blocks=spanrows[1:])
        rows.append(case)
    summaries={}
    decision=read(NEW/'actual_run/quality_decision_v1.json')
    for side in groups:
        full=[r['arms'][side]['full'] for r in rows];blocks=[x for r in rows for x in r['arms'][side]['blocks']]
        avg=lambda key:math.fsum(x[key] for x in full)/16
        s=dict(mean_delta_absolute_error=avg('delta_absolute_error'),mean_delta_amplitude=avg('delta_amplitude'),
            mean_error_change_within=avg('error_change_within'),mean_error_change_cross=avg('error_change_cross'),
            full_error_worse=sum(x['delta_absolute_error']>1e-8 for x in full),full_amplitude_decreases=sum(x['delta_amplitude']<0 for x in full),
            full_old_under_target=sum(x['before_signed_error'] is not None and x['before_signed_error']<0 for x in full),
            full_new_under_target=sum(x['after_signed_error'] is not None and x['after_signed_error']<0 for x in full),
            under_and_shrinks_further=sum(x['before_signed_error'] is not None and x['before_signed_error']<0 and x['delta_amplitude']<0 and x['delta_absolute_error']>1e-8 for x in full),
            over_and_grows_further=sum(x['before_signed_error'] is not None and x['before_signed_error']>0 and x['delta_amplitude']>0 and x['delta_absolute_error']>1e-8 for x in full),
            jerk_down_and_full_error_worse=sum(x['jerk_RMS_delta_vs_W32']<0 and x['delta_absolute_error']>1e-8 for x in full),
            local10_blocks=96,local10_error_worse=sum(x['delta_absolute_error']>1e-8 for x in blocks),local10_amplitude_decreases=sum(x['delta_amplitude']<0 for x in blocks),
            local10_under_and_shrinks_further=sum(x['before_signed_error'] is not None and x['before_signed_error']<0 and x['delta_amplitude']<0 and x['delta_absolute_error']>1e-8 for x in blocks))
        s['signed_cross_share_of_net_error_change']=None if abs(s['mean_delta_absolute_error'])<1e-15 else s['mean_error_change_cross']/s['mean_delta_absolute_error']
        core=next(x for x in decision['versus_W32']['core'] if x['metric']=='amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/'+side)
        require(abs(s['mean_delta_absolute_error']-core['delta'])<1e-12,'Same original aggregate amplitude degradation')
        summaries[side]=s
    # When uniquely recovered, target amplitude is shared across the two seeds.
    for i in range(0,16,2):
        for side in groups:
            for region in ('full','blocks'):
                a=[rows[i]['arms'][side]['full']] if region=='full' else rows[i]['arms'][side]['blocks'];b=[rows[i+1]['arms'][side]['full']] if region=='full' else rows[i+1]['arms'][side]['blocks']
                for x,y in zip(a,b):
                    ta,tb=x['target_amplitude_from_archived_errors'],y['target_amplitude_from_archived_errors']
                    if ta is not None and tb is not None:require(abs(ta-tb)<3e-8,'Same recovered target amplitude across paired seeds')
    check();verify(p['inputs']);require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No Torch/models/training imports')
    path=OUT/'derived_pair_geometry_v1.npz'
    with path.open('xb') as stream:np.savez_compressed(stream,**saved)
    result=dict(schema='c010_W544_amplitude_origin_result_v1',status='NEW_W544_SAVED_AMPLITUDE_PARTITION_COMPLETE_NOT_BRANCH_CAUSALITY',cases=rows,summaries=summaries,
        unique_target_amplitudes_recovered=recovered,ambiguous_target_amplitudes=ambiguous,amplitude_error_parity_checks=len(parity),maximum_amplitude_error_parity=max(parity),original_jerk_parity_checks=jerk_checks,
        plan_binding=file_binding(OUT/'frozen_plan_v1.json'),derived_binding=file_binding(path),CPU_seconds=time.monotonic()-started,peak_RSS_bytes=peak,
        new_model_calls=0,new_sampling=0,new_AD=0,new_updates=0,label_payload_reads=0,no_new_candidate=True,quality_STOP_unchanged=True,branch_or_ODE_stage_causality=False,queued_actions=[])
    bounded_json(OUT/'analysis_result_v1.json',result);require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<p['output_bytes'],'Output bound')
    print(dict(status=result['status'],seconds=result['CPU_seconds'],target_unique=recovered,target_ambiguous=ambiguous,parity_error=max(parity),summaries=summaries))


def readback():
    started=time.monotonic()
    import numpy as np
    p=read(OUT/'frozen_plan_v1.json');r=read(OUT/'analysis_result_v1.json');verify([r['plan_binding'],r['derived_binding']]);count=0;maximum=0.
    def eq(a,b):
        nonlocal count,maximum
        count+=1;maximum=max(maximum,abs(a-b)/max(1.,abs(b)));require(abs(a-b)<1e-9+1e-10*abs(b),'Independent fsum scalar readback')
    # Arm order in the bound canonical list is four left then four right here;
    # derive it again from names instead of relying on that incidental ordering.
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text(encoding='utf-8'));names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='CANONICAL_SPINE_NECK_141_JOINTS' for x in n.targets)))
    joints=[j//3 for j in p['arm_coordinates'][::3]];groups={s:[k for k,j in enumerate(joints) if names[j].startswith(prefix)] for s,prefix in (('left_arm','L'),('right_arm','R'))}
    with np.load(r['derived_binding']['path'],allow_pickle=False) as z:
        for i,row in enumerate(r['cases']):
            for side,ids in groups.items():
                full=row['arms'][side]['full']
                for track in TRACKS:
                    arr=z[f'c{i}_{track}_pair2']
                    for a,b,span in [(0,60,full)]+[(x['span'][0],x['span'][1],x) for x in row['arms'][side]['blocks']]:
                        amp=math.sqrt(math.fsum(float(arr[t,u,j]) for t in range(a,b) for u in range(a,b) for j in ids)/((b-a)**2*len(ids)));eq(amp,span['amplitudes'][track])
                        target=span['target_amplitude_from_archived_errors']
                        if target is not None:eq(abs(amp-target),span['archived_absolute_errors'][track])
                    for a,(x,y) in enumerate(SEGMENTS):
                        for b,(u,v) in enumerate(SEGMENTS):eq(math.fsum(float(arr[t,s,j]) for t in range(x,y) for s in range(u,v) for j in ids)/(3600*len(ids)),full['weighted_pair_energy_cells'][track][a][b])
                eq(full['error_change_within']+full['error_change_cross'],full['delta_absolute_error'])
    verify(p['inputs']);require(time.monotonic()-started<90 and 'torch' not in sys.modules,'Bounded model-free readback')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='NEW_W544_AMPLITUDE_SCALAR_READBACK_PASS',checks=count,maximum_relative_or_unit_absolute_error=maximum,geometry_independently_recomputed=False,
        analysis_binding=file_binding(OUT/'analysis_result_v1.json'),CPU_seconds=time.monotonic()-started,new_model_calls=0,new_AD=0,new_updates=0,label_payload_reads=0))
    print(dict(status='NEW_W544_AMPLITUDE_SCALAR_READBACK_PASS',checks=count,error=maximum))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for key in ('freeze','analyze','readback'):g.add_argument('--'+key,action='store_true')
    a=parser.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:readback()
