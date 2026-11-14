# -*- coding: utf-8 -*-
"""Descriptive CPU check of all 48 already exposed gesture captures, no models."""
from pathlib import Path
import hashlib
import json
import runpy
import time
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_all_existing_temporal_motion_20261021'; OUT=ROOT/NS
OLD='logs/c010_existing_pairing_readiness_retry1_20261021'
GEO='logs/c010_all_pair_layout_audit_retry1_20261021'
SELF='assets/diagnose_c010_all_existing_motion_v1.py'
START=time.monotonic()


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    path=ROOT/p
    return dict(path=p,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def save(n,obj):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def budget():
    assert time.monotonic()-START<120 and not (OUT/'STOP.json').exists()
    assert psutil.Process().memory_info().rss<512<<20


def main():
    assert not OUT.exists() and psutil.virtual_memory().available>512<<20
    helper=runpy.run_path(str(ROOT/'assets/diagnose_c010_temporal_motion_v1.py'))
    fk=helper['fk'];metric=helper['metric']
    old=read(OLD+'/CPU_plan_v1.json');integration=read(GEO+'/integration_plan_v1.json')
    audio=read('logs/c010_remaining_sources_audio_20261021/all_eight_source_audio_manifest_v1.json')
    prior=read('logs/c010_temporal_motion_attribution_20261021/result_v1.json')
    inputs=[bind(p) for p in (SELF,'assets/diagnose_c010_temporal_motion_v1.py',OLD+'/CPU_plan_v1.json',GEO+'/integration_plan_v1.json',GEO+'/geometry_inputs_v1.npz',
              'logs/c010_remaining_sources_audio_20261021/all_eight_source_audio_manifest_v1.json',
              'logs/c010_temporal_motion_attribution_20261021/result_v1.json')]
    inputs+=[old['stats_binding']]+[r['binding'] for r in old['captures']]
    inputs += [r['alignment_binding'] for r in audio['sources']]
    assert len(audio['sources'])==len(integration['sources'])==8
    for i,(a,s) in enumerate(zip(audio['sources'],integration['sources'])):
        assert a['source_index']==i and a['clip']==s['clip']
    for b in inputs:check(b)
    with np.load(ROOT/old['stats_binding']['path'],allow_pickle=False) as z:
        gt=z['gt_normalized'][:,:60,:141].astype(float);mean=z['aa_mean'].astype(float);std=np.maximum(z['aa_std'].astype(float),.01)
    assert gt.shape==(8,60,141)
    captures={}
    for c in old['captures']:
        with np.load(ROOT/c['binding']['path'],allow_pickle=False) as z:a=z['committed'][:,:,:141].astype(float)
        assert c['step']==240 and a.shape==(8,60,141) and np.isfinite(a).all()
        captures[(c['recipe'],c['seed'])]=a
    assert set(captures)=={(r,s) for r in ('x0','velocity','zero') for s in (144123,244123)}
    with np.load(ROOT/(GEO+'/geometry_inputs_v1.npz'),allow_pickle=False) as z:quats=z['quaternions'].copy()
    assert len(integration['gestures'])==48
    OUT.mkdir()
    save('plan_v1.json',dict(status='CPU_EXISTING_OUTPUT_ONLY',sources=8,speakers=4,generated_trajectories=48,reference_trajectories=8,
        frames=60,fps=15,recipes=['x0','velocity','zero'],generation_seeds=[144123,244123],training_initializations=1,
        source_aggregation='First arithmetic mean across two seeds within a source/recipe, then equal mean across eight sources; not 48 independent sources.',
        metric_scope='Source fixed-root FK; same unmodeled-identity rotations for reference and generated. No new retarget or human quality threshold.',
        CPU_seconds=120,RSS_limit_bytes=512<<20,models=0,updates=0,render_calls=0,holdout_reads=0))
    observed=('Head','LeftHand','RightHand');positions=[];labels=[];metrics=[];angular=[];parity=[]
    sequences=[dict(recipe='GT',seed=None,source_index=s,normalized=gt[s],gesture_index=None) for s in range(8)]
    for gi,g in enumerate(integration['gestures']):
        sequences.append(dict(recipe=g['recipe'],seed=g['seed'],source_index=g['source_index'],normalized=captures[g['recipe'],g['seed']][g['source_index']],gesture_index=gi))
    assert len({(s['recipe'],s['seed'],s['source_index']) for s in sequences})==56
    for seq in sequences:
        budget();s=seq['source_index'];source=integration['sources'][s];indices={n['name']:i for i,n in enumerate(source['nodes'])}
        aa=((seq['normalized']*std)+mean).reshape(60,47,3);local,world,p=fk(aa,source)
        label={k:seq[k] for k in ('recipe','seed','source_index','gesture_index')};label['clip']=source['clip'];labels.append(label)
        positions.append(p[:,[indices[n] for n in observed]])
        if seq['gesture_index'] is not None:
            expected=Rotation.from_quat(np.roll(quats[seq['gesture_index']],-1,axis=-1).reshape(-1,4)).as_matrix().reshape(world.shape)
            error=float(np.max(np.abs(expected-world)));assert error<1e-10
            parity.append(dict(**label,max_rotation_matrix_error=error))
        for n in observed:metrics.append(dict(**label,joint=n,**metric(p[:,indices[n]])))
        for n in ('Spine','Neck','Head','LeftArm','LeftForeArm','LeftHand','RightArm','RightForeArm','RightHand'):
            for space,ms in (('local_rotation',local[:,indices[n]]),('global_rotation',world[:,indices[n]])):
                rot=Rotation.from_matrix(ms);step=np.rad2deg((rot[:-1].inv()*rot[1:]).magnitude());off=~np.isin(np.arange(59),[29,39,49])
                angular.append(dict(**label,joint=n,space=space,median_step_degrees=float(np.median(step)),max_step_degrees=float(step.max()),
                                    off_seam_median_step_degrees=float(np.median(step[off])),steps_over_30deg=int((step>30).sum())))
    # Recompute the previous actual first-trial source diagnostics, without new reference selection.
    first=read('logs/c010_first_manifest_trial_20261021/render_plan_v1.json');replay_errors=[]
    for side in ('left','right'):
        gi=first['alternatives'][side]['gesture_index']
        for joint in observed:
            a=next(x for x in metrics if x['gesture_index']==gi and x['joint']==joint)
            b=next(x for x in prior['position_metrics'] if x['sequence']==side and x['space']=='original_fixed_root_FK' and x['joint']==joint)
            error=max(abs(a[k]-b[k]) for k in ('median_step_m','max_step_m','rms_acceleration_m_s2'))
            assert error<1e-12;replay_errors.append(error)
    per_source=[];summary=[];numeric_fields=('median_step_m','off_seam_median_step_m','max_step_m','reversals_over_90deg_both_steps_over_1cm','rms_acceleration_m_s2')
    for recipe in ('x0','velocity','zero'):
        for joint in observed:
            group=[]
            for s in range(8):
                refs=next(x for x in metrics if x['recipe']=='GT' and x['source_index']==s and x['joint']==joint)
                gen=[x for x in metrics if x['recipe']==recipe and x['source_index']==s and x['joint']==joint];assert len(gen)==2
                entry=dict(recipe=recipe,source_index=s,clip=integration['sources'][s]['clip'],joint=joint,
                    generated_seed_mean={k:float(np.mean([x[k] for x in gen])) for k in numeric_fields},reference={k:refs[k] for k in numeric_fields},
                    median_step_gt_ratio=float(np.mean([x['median_step_m'] for x in gen])/refs['median_step_m']),
                    acceleration_gt_ratio=float(np.mean([x['rms_acceleration_m_s2'] for x in gen])/refs['rms_acceleration_m_s2']))
                group.append(entry);per_source.append(entry)
            summary.append(dict(recipe=recipe,joint=joint,sources=8,generated_trajectories=16,
                generated_source_equal_mean={k:float(np.mean([x['generated_seed_mean'][k] for x in group])) for k in numeric_fields},
                reference_source_equal_mean={k:float(np.mean([x['reference'][k] for x in group])) for k in numeric_fields},
                source_mean_median_step_gt_ratio=float(np.mean([x['median_step_gt_ratio'] for x in group])),
                per_source_median_step_gt_ratio_range=[min(x['median_step_gt_ratio'] for x in group),max(x['median_step_gt_ratio'] for x in group)],
                sources_both_seeds_median_step_above_GT=sum(all(x['median_step_m']>next(y for y in metrics if y['recipe']=='GT' and y['source_index']==s and y['joint']==joint)['median_step_m'] for x in metrics if x['recipe']==recipe and x['source_index']==s and x['joint']==joint) for s in range(8))))
    for b in inputs:check(b)
    with (OUT/'source_trajectories_v1.npz').open('xb') as f:np.savez(f,positions_m=np.asarray(positions),frame_numbers=np.arange(1,61))
    save('result_v1.json',dict(status='COMPLETE_EXISTING48_SOURCE_TEMPORAL_DIAGNOSIS',input_bindings=inputs,trajectory_labels=labels,position_metrics=metrics,
        rotation_metrics=angular,per_source_seed_mean=per_source,source_equal_summary=summary,max_geometry_quaternion_matrix_error=max(x['max_rotation_matrix_error'] for x in parity),
        geometry_quaternion_parity=parity,first_trial_replay_max_error=max(replay_errors),
        elapsed_seconds=time.monotonic()-START,RSS_bytes=psutil.Process().memory_info().rss,inputs_unchanged=True,
        generated_trajectories=48,reference_trajectories=8,source_count=8,speaker_count=4,training_initializations=1,
        no_new_model_calls=True,no_updates=True,no_render=True,no_holdout_reads=True,no_human_ratings=True,
        limitations=['Eight previously exposed sources nested in four speakers, one training initialization; seeds are not independent sources.',
          'Existing step240 captures only; no convergence claim or causal attribution to an objective.',
          'Fixed-root original-skeleton comparison; not full reference root motion or retargeted quality acceptance.',
          'Descriptive measures and 1cm reversal eligibility are not validated human quality thresholds.']))
    print(json.dumps(dict(status='COMPLETE_EXISTING48_SOURCE_TEMPORAL_DIAGNOSIS',summary=summary,elapsed_seconds=time.monotonic()-START)))


if __name__=='__main__':main()
