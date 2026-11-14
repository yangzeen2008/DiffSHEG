"""Classify the new frozen-field endpoint tradeoffs using old amplitude math.

No model, motion proposal, GT/label payload, optimizer or old experiment run.
World-cost overlaps use saved scores only. Coordinate counts are correlated.
"""
import argparse
import ast
import collections
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
RUN=ROOT/'logs/c010_frozen_field_quality_repair_single_20261026T222047Z'
OUT=ROOT/'logs/c010_frozen_field_failure_origin_CPU_20261027'
OLD_MATH=ROOT/'assets/analyze_c010_W544_amplitude_origin_v1.py'
TRACKS=('reference','native','composite')
COMPARISONS={'native_vs_E9':('reference','native'),'composite_vs_E9':('reference','composite'),
             'composite_vs_native':('native','composite')}
SPANS=[(0,60)]+[(a,a+10) for a in range(0,60,10)]
SEGMENTS=[(0,30),(30,40),(40,50),(50,60)]


def read(p):return json.loads(Path(p).read_text('utf8'))


def freeze():
    require(not OUT.exists(),'Exclusive new endpoint diagnosis')
    handoff=read(RUN/'final_handoff_v1.json')
    require(handoff['actual_fields']==38400 and handoff['actual_updates']==0 and handoff['resources_closed']
            and handoff['composite_gate']=='JOINT_QUALITY_STOP','Completed full quality before diagnosis')
    p=read(RUN/'enabled_protocol_v1.json');w=read(RUN/'actual_run/generation_result_v1.json')
    q=read(RUN/'actual_run/quality_result_v1.json')
    old_plan=read(ROOT/'logs/c010_W544_amplitude_origin_20261026/frozen_plan_v1.json')
    original=ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z/enabled_protocol_v1.json'
    stats=read(original)['stats']
    paths=[Path(__file__),OLD_MATH,ROOT/'logs/c010_W544_amplitude_origin_20261026/frozen_plan_v1.json',
           RUN/'final_handoff_v1.json',RUN/'independent_readback_v1.json',RUN/'enabled_protocol_v1.json',
           RUN/'actual_run/generation_result_v1.json',RUN/'actual_run/quality_result_v1.json',
           ROOT/'datasets/beat_bvh_layout.py',original]
    bindings=[file_binding(x) for x in paths]+list(stats.values())+[m['arrays_binding'] for m in w['cases']]+q['metric_files']
    bindings += [v['complete_detail_binding'] for v in q['comparisons'].values()]
    for b in bindings:require(file_binding(b['path'])==b,'Before-read exact input bindings')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'plan_v1.json',dict(status='NEW_FROZEN_FIELD_ENDPOINT_DIAGNOSIS_OLD_MATH_ONLY',bindings=bindings,
        cases=p['cases'],captures=w['cases'],metrics=q['metric_files'],stats=stats,
        tracks=TRACKS,comparisons=COMPARISONS,spans=SPANS,segments=SEGMENTS,
        target_tolerance_absolute=old_plan['target_tolerance_absolute'],target_tolerance_relative=old_plan['target_tolerance_relative'],
        target_recovery='Reuse exact old root function: nonnegative A_track +/- archived absolute errors, unique intersection only',
        no_GT_or_label_array_read=True,derived_target_scalars_already_depend_on_old_GT_scores=True,
        pair_definition='ordered pairs including self, equal joint weights; within1200/cross2400 of3600',
        worsen_definition='strict archived error delta>0, original gates unchanged; root tolerance only for algebraic recovery',
        world_scope='all original world coordinates; native/composite failure intersections against same E9, no unit mixing',
        CPU_seconds=120,RSS_bytes=512<<20,output_bytes=32<<20,
        new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,
        no_new_motion_or_gain=True,quality_STOP_unchanged=True,queued_actions=[]))


def analyze():
    start=time.monotonic()
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    p=read(OUT/'plan_v1.json')
    def check():require(time.monotonic()-start<120 and psutil.Process().memory_info().rss<512<<20,'CPU120s/512MiB')
    for b in p['bindings']:check();require(file_binding(b['path'])==b,'Frozen new endpoint inputs')
    node=next(n for n in ast.walk(ast.parse(OLD_MATH.read_text('utf8'))) if isinstance(n,ast.FunctionDef) and n.name=='root')
    ns=dict(p=p,require=require)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(OLD_MATH),'exec'),ns)
    recover=ns['root']
    names=ast.literal_eval(next(n.value for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8')).body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    arm_names={'LShoulder','LArm','LArm1','LHand','RShoulder','RArm','RArm1','RHand'}
    joints=[j for j,n in enumerate(names) if n in arm_names]
    groups={s:[k for k,j in enumerate(joints) if names[j].startswith(prefix)]
            for s,prefix in [('left_arm','L'),('right_arm','R')]}
    require(all(len(ids)==4 for ids in groups.values()),'Original complete arm groups')
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64)
    std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    cases=[];derived={};roots=unknown=0;max_parity=max_quaternion=0.
    for i,(declared,capture,mb) in enumerate(zip(p['cases'],p['captures'],p['metrics'])):
        check();m=read(mb['path']);require(m['identity']==capture['identity']==declared['identity'],'All fixed case identities')
        pairs={}
        with np.load(capture['arrays_binding']['path'],allow_pickle=False) as z:
            for t in TRACKS:
                x=z[t+'_committed'][0]
                require(x.shape==(60,192) and x.dtype==np.float32,'Original actual output')
                aa=(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)[:,joints]
                rotation=Rotation.from_rotvec(aa.reshape(-1,3));r=rotation.as_matrix().reshape(60,8,3,3)
                rel=np.swapaxes(r[:,None],-1,-2)@r[None,:]
                v=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(60,60,8,3)
                pair2=np.sum(v*v,axis=-1);pairs[t]=pair2;derived[f'c{i}_{t}_pair2']=pair2
                # Independent principal angle from unit-quaternion dot products.
                # No motion transformation: this is the same saved rotations.
                q=rotation.as_quat().reshape(60,8,4)
                dot=np.abs(np.einsum('tjc,ujc->tuj',q,q));dot=np.clip(dot,0,1)
                angle=2*np.arctan2(np.sqrt(np.maximum(0,1-dot*dot)),dot)
                for j in range(8):np.fill_diagonal(angle[:,:,j],0.)
                err=float(np.max(np.abs(angle*angle-pair2)));max_quaternion=max(max_quaternion,err)
                require(err<1e-10,'Independent quaternion pair-angle geometry')
        row=dict(identity=m['identity'],arms={})
        for side,ids in groups.items():
            spans=[]
            for a,b in SPANS:
                amps=[float(np.sqrt(pairs[t][a:b,a:b][:,:,ids].mean())) for t in TRACKS]
                key=('full' if (a,b)==(0,60) else 'block')+f'/{a}:{b}/gesture_pairwise_rms_radians/{side}'
                errors=[m['tracks'][t]['native173']['amplitude_absolute_error/'+key] for t in TRACKS]
                target,tol=recover(amps,errors)
                if target is None:unknown+=1
                else:
                    roots+=1
                    for amp,error in zip(amps,errors):
                        err=abs(abs(amp-target)-error);max_parity=max(max_parity,err);require(err<=tol,'Original absolute errors recovered')
                cells={}
                if (a,b)==(0,60):
                    for t in TRACKS:
                        cells[t]=[[float(pairs[t][x:y,u:v][:,:,ids].sum()/(3600*len(ids)))
                                   for u,v in SEGMENTS] for x,y in SEGMENTS]
                        require(abs(math.fsum(v for rr in cells[t] for v in rr)-amps[TRACKS.index(t)]**2)<1e-12,'Old pair-energy partition')
                changes={}
                for name,(old,new) in COMPARISONS.items():
                    oi,ni=TRACKS.index(old),TRACKS.index(new);da=amps[ni]-amps[oi];de=errors[ni]-errors[oi]
                    require(abs(de)<=abs(da)+2*tol,'Original error one-Lipschitz bound')
                    before=None if target is None else amps[oi]-target;after=None if target is None else amps[ni]-target
                    category='not_worse'
                    if de>0:
                        if target is None:category='target_unknown'
                        elif before < -tol and da<0:category='under_and_shrinks_further'
                        elif before > tol and da>0:category='over_and_grows_further'
                        elif before < -tol and after > tol:category='crosses_from_under_to_over'
                        elif before > tol and after < -tol:category='crosses_from_over_to_under'
                        else:category='near_target_or_numerical'
                    change=dict(delta_amplitude=da,delta_absolute_error=de,before_signed_error=before,
                                after_signed_error=after,worsening_category=category)
                    if (a,b)==(0,60):
                        dmw=math.fsum(cells[new][j][j]-cells[old][j][j] for j in range(4))
                        dmc=math.fsum(cells[new][j][k]-cells[old][j][k] for j in range(4) for k in range(4) if j!=k)
                        require(abs(dmw+dmc-da*(amps[ni]+amps[oi]))<1e-12,'Squared-amplitude change partition')
                        factor=0. if abs(da)<1e-15 and abs(de)<2*tol else de/da
                        den=amps[ni]+amps[oi]
                        cw,cc=(factor*v/den for v in (dmw,dmc))
                        require(abs(cw+cc-de)<2*tol,'Archived error increment partition')
                        je=[m['tracks'][t]['self_motion']['gesture_jerk/interior/'+side]['prediction_energy'] for t in TRACKS]
                        change.update(error_change_within=cw,error_change_cross=cc,absolute_error_secant=factor,
                            delta_squared_amplitude_within=dmw,delta_squared_amplitude_cross=dmc,
                            within_delta_per_pair=dmw*3,cross_delta_per_pair=dmc*1.5,
                            archived_jerk_RMS_delta=math.sqrt(je[ni])-math.sqrt(je[oi]))
                    changes[name]=change
                spans.append(dict(span=[a,b],amplitudes=dict(zip(TRACKS,amps)),archived_errors=dict(zip(TRACKS,errors)),
                    recovered_target=target,target_unknown=target is None,numerical_tolerance=tol,changes=changes,
                    weighted_pair_cells=cells))
            row['arms'][side]=dict(full=spans[0],blocks=spans[1:])
        cases.append(row)
    summaries={};quality=read(RUN/'actual_run/quality_result_v1.json')
    for name in COMPARISONS:
        summaries[name]={}
        for side in groups:
            full=[r['arms'][side]['full'] for r in cases];changes=[r['changes'][name] for r in full]
            blocks=[b['changes'][name] for r in cases for b in r['arms'][side]['blocks']]
            average=lambda key:math.fsum(c[key] for c in changes)/16
            old,new=COMPARISONS[name]
            summary=dict(mean_amplitudes={t:math.fsum(r['amplitudes'][t] for r in full)/16 for t in TRACKS},
                mean_recovered_target=None if any(r['target_unknown'] for r in full) else math.fsum(r['recovered_target'] for r in full)/16,
                before_under=sum(c['before_signed_error'] is not None and c['before_signed_error'] < -r['numerical_tolerance'] for c,r in zip(changes,full)),
                before_over=sum(c['before_signed_error'] is not None and c['before_signed_error'] > r['numerical_tolerance'] for c,r in zip(changes,full)),
                amplitude_decreases=sum(c['delta_amplitude']<0 for c in changes),full_error_worse=sum(c['delta_absolute_error']>0 for c in changes),
                full_worsening_categories=dict(collections.Counter(c['worsening_category'] for c in changes)),
                jerk_down_and_full_error_worse=sum(c['archived_jerk_RMS_delta']<0 and c['delta_absolute_error']>0 for c in changes),
                mean_delta_amplitude=average('delta_amplitude'),mean_delta_error=average('delta_absolute_error'),
                mean_error_change_within=average('error_change_within'),mean_error_change_cross=average('error_change_cross'),
                mean_within_delta_per_pair=average('within_delta_per_pair'),mean_cross_delta_per_pair=average('cross_delta_per_pair'),
                local10_blocks=96,local10_error_worse=sum(c['delta_absolute_error']>0 for c in blocks),
                local10_worsening_categories=dict(collections.Counter(c['worsening_category'] for c in blocks)))
            den=summary['mean_delta_error'];summary['signed_cross_share_of_net_error_change']=None if abs(den)<1e-15 else summary['mean_error_change_cross']/den
            expected=next(c for c in quality['comparisons'][name]['core'] if c['metric'].endswith('radians/'+side))['delta']
            require(abs(summary['mean_delta_error']-expected)<1e-12,'Unchanged original amplitude aggregate')
            summaries[name][side]=summary
    for i in range(0,16,2):
        require(cases[i]['identity']['clip']==cases[i+1]['identity']['clip'],'Original adjacent paired seeds')
        for side in groups:
            for a,b in zip([cases[i]['arms'][side]['full']]+cases[i]['arms'][side]['blocks'],
                           [cases[i+1]['arms'][side]['full']]+cases[i+1]['arms'][side]['blocks']):
                if a['recovered_target'] is not None and b['recovered_target'] is not None:
                    require(abs(a['recovered_target']-b['recovered_target'])<3e-8,'Paired source target scalar agreement')
    # Existing world coordinates: separate shared and newly observed failures.
    details={n:read(v['complete_detail_binding']['path']) for n,v in quality['comparisons'].items()}
    world={n:{(r['clip'],r['seed'],r['metric']):r for r in details[n]['all_cost_differences'] if r['metric'].startswith('world_hand_errors/')}
           for n in ('native_vs_E9','composite_vs_E9')}
    require(world['native_vs_E9'].keys()==world['composite_vs_E9'].keys(),'All same original world coordinates')
    patterns=collections.Counter();by_source={};world_rows=[]
    for key,n in world['native_vs_E9'].items():
        a=world['composite_vs_E9'][key];pattern=('1' if n['delta']>0 else '0')+('1' if a['delta']>0 else '0')
        patterns[pattern]+=1;by_source.setdefault(key[0],collections.Counter())[pattern]+=1
        world_rows.append(dict(clip=key[0],seed=key[1],metric=key[2],native_delta=n['delta'],composite_delta=a['delta'],pattern=pattern))
    world_summary=dict(pattern_bits='native_worse_than_E9, composite_worse_than_E9; strict original coordinates',
        patterns=dict(patterns),by_source={k:dict(v) for k,v in by_source.items()},rows=world_rows,
        units_never_summed=True,new_composite_failures_not_unique_protection_causality=True)
    path=OUT/'derived_pair_energies_v1.npz'
    with path.open('xb') as f:np.savez_compressed(f,**derived)
    check()
    for b in p['bindings']:require(file_binding(b['path'])==b,'Original source/score bytes preserved')
    require(not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'No Torch, model or training imports')
    result=dict(status='NEW_FROZEN_FIELD_ENDPOINT_FAILURE_DESCRIPTION_COMPLETE_NOT_CAUSAL_REPAIR',cases=cases,summaries=summaries,
        world_failure_overlap=world_summary,unique_targets=roots,ambiguous_targets=unknown,
        maximum_archived_amplitude_error_reconstruction=max_parity,maximum_independent_quaternion_pair_energy_error=max_quaternion,
        derived_binding=file_binding(path),plan_binding=file_binding(OUT/'plan_v1.json'),CPU_seconds=time.monotonic()-start,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset,new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,
        old_math_reused_not_researched_again=True,quality_gates_unchanged=True,no_new_candidate=True,queued_actions=[])
    bounded_json(OUT/'result_v1.json',result)
    require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<32<<20,'Output32MiB')
    print(json.dumps(dict(status=result['status'],unique_targets=roots,unknown=unknown,
        composite=summaries['composite_vs_E9'],world_patterns=dict(patterns),seconds=result['CPU_seconds']),ensure_ascii=False,indent=2))


def readback():
    import numpy as np
    p=read(OUT/'plan_v1.json');r=read(OUT/'result_v1.json');checks=0;maximum=0.
    def same(a,b):
        nonlocal checks,maximum
        err=abs(a-b);maximum=max(maximum,err);checks+=1
        require(err<=1e-10+1e-10*abs(b),'Independent fsum scalar readback')
    names=ast.literal_eval(next(n.value for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8')).body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    joints=[j for j,n in enumerate(names) if n in {'LShoulder','LArm','LArm1','LHand','RShoulder','RArm','RArm1','RHand'}]
    groups={s:[k for k,j in enumerate(joints) if names[j].startswith(prefix)] for s,prefix in [('left_arm','L'),('right_arm','R')]}
    require(file_binding(r['derived_binding']['path'])==r['derived_binding'],'Exact derived pair arrays')
    with np.load(r['derived_binding']['path'],allow_pickle=False) as z:
        for i,case in enumerate(r['cases']):
            for side,ids in groups.items():
                spans=[case['arms'][side]['full']]+case['arms'][side]['blocks']
                for track in TRACKS:
                    pair=z[f'c{i}_{track}_pair2']
                    for span in spans:
                        a,b=span['span'];amp=math.sqrt(math.fsum(float(pair[t,u,j]) for t in range(a,b) for u in range(a,b) for j in ids)/((b-a)**2*len(ids)))
                        same(amp,span['amplitudes'][track])
                        if span['recovered_target'] is not None:same(abs(amp-span['recovered_target']),span['archived_errors'][track])
                    for j,(a,b) in enumerate(SEGMENTS):
                        for k,(c,d) in enumerate(SEGMENTS):
                            same(math.fsum(float(pair[t,u,v]) for t in range(a,b) for u in range(c,d) for v in ids)/(3600*len(ids)),
                                 spans[0]['weighted_pair_cells'][track][j][k])
                for name,change in spans[0]['changes'].items():same(change['error_change_within']+change['error_change_cross'],change['delta_absolute_error'])
    for b in p['bindings']:require(file_binding(b['path'])==b,'Frozen inputs unchanged')
    require('torch' not in sys.modules,'No model runtime')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='FSUM_AMPLITUDE_AND_PARTITION_READBACK_PASS',checks=checks,max_absolute_error=maximum,
        geometry_independently_checked_by_quaternion_in_analysis=True,new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,
        bindings=[file_binding(OUT/'result_v1.json'),r['derived_binding']]))
    print(json.dumps(dict(status='PASS',checks=checks,max_absolute_error=maximum)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for k in ('freeze','analyze','readback'):g.add_argument('--'+k,action='store_true')
    a=parser.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:readback()
