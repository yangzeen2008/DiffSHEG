"""Necessary amplitude-target eligibility from already opened E095 outputs.

No model, parameter fitting, new generated motion, full profile rescoring or
teacher search. Low-LR E14 is chosen from prior archived evidence before these
new pairwise-amplitude quantities are read. Other historical summaries are
context only. The old strict screen remains stopped regardless of this result.
"""
from pathlib import Path
import ast
import hashlib
import json
import math
import os
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
HAND=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1'
OUT=ROOT/'logs/c010_amplitude_target_source_20261025'
STARTS=(0,1000,2000,3000,4000)


def read(path):
    return json.loads(path.read_text('utf8'))


def binding(path):
    raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def legacy_comparison(summary,model):
    base={r['start']:r['metrics'] for r in summary['models']['e9']['rolling']['chains']}
    rows=[]
    for row in summary['models'][model]['rolling']['chains']:
        start=row['start']; b=base[start]; t=row['metrics']
        if abs(b['gt_arm_excursion_deg']-t['gt_arm_excursion_deg'])>1e-10:
            raise ValueError('Archived paired target mismatch')
        eb=abs(b['arm_excursion_deg']-b['gt_arm_excursion_deg'])
        et=abs(t['arm_excursion_deg']-t['gt_arm_excursion_deg'])
        rows.append(dict(chain_start=start,baseline_error_degrees=eb,teacher_error_degrees=et,
                         error_increased=et>eb))
    return dict(metric='Legacy combined-arm RMS displacement from each window first new frame; not current pairwise amplitude',
                rows=rows,improved_chains=sum(r['teacher_error_degrees']<r['baseline_error_degrees'] for r in rows),
                regressed_chains=sum(r['error_increased'] for r in rows))


def main():
    began=time.monotonic()
    if OUT.exists():
        raise ValueError('Exclusive target-source audit directory required')
    OUT.mkdir()
    report=read(OLD/'report.json')
    legacy=read(OLD/'summary.json')
    source_context=dict(E140=legacy_comparison(read(HAND/'summary.json'),'gesture_only'),
                        E14_original_LR=legacy_comparison(legacy,'control'),
                        E14_low_LR=legacy_comparison(legacy,'low_lr'))
    paths=[Path(__file__),OLD/'report.json',OLD/'protocol.json',OLD/'summary.json',HAND/'summary.json',
           OLD/'e9_rolling.npy',OLD/'low_lr_rolling.npy',OLD/'evaluation_data.npz',
           ROOT/'datasets/beat_bvh_layout.py',ROOT/'assets/run_v5_memorization_benchmark.py',
           ROOT/'assets/run_v5_late_lr_pair.py',
           ROOT/'logs/c010_arm_residual_bounded_screen_20261024/screen_protocol_v1.json']
    bindings=[binding(p) for p in paths]
    expected={OLD/'e9_rolling.npy':report['evaluation']['e9']['outputs']['rolling'],
              OLD/'low_lr_rolling.npy':report['evaluation']['low_lr']['outputs']['rolling'],
              OLD/'evaluation_data.npz':report['evaluation_data_sha256']}
    if not all(binding(p)['sha256']==sha for p,sha in expected.items()):
        raise ValueError('Already opened E095 array binding changed')
    plan=dict(status='FROZEN_ONE_SOURCE_NECESSARY_AMPLITUDE_AUDIT',input_bindings=bindings,
        selected_source='Fixed E095 low-LR E14 rolling outputs only; never GT-forced teacher mode',
        selection_reason='Archived low-LR first-new-frame excursion error improves all5 chains; E140 and original-LR do not. These old results were already exposed.',
        historical_source_context=source_context,
        support=dict(chain_starts=STARTS,seed_schedule='Original batch5 seed1234+window_offset',
            windows='First4 of20 archived windows, fixed before new current-definition metrics',
            committed='Window0[0:30] plus windows1/2/3[20:30], unique60, lookahead excluded',
            arms=['left_arm','right_arm'],native_amplitude_spans='six10-frame blocks plus full60',
            extra_descriptive_spans='prefix30/40/50 only; no new scientific gates'),
        identity='If decoded amplitude equals source target T, its absolute GT amplitude error equals abs(T-G), independently of pose/decoder/training.',
        necessary_development_decision='Any error increase among70 current-definition native amplitude coordinates stops unconditional hard transfer on this opened support; also report existing5percent aggregate full-amplitude benefit by arm.',
        not_current_8_source_screen=True,no_independent_confirmation=True,
        no_GT_in_deployment=True,GT_read_only_for_this_offline_comparison=True,
        no_other_source_switch_or_GT_selection=True,no_blend_or_weight_search=True,
        full_profile_rescoring=False,new_model_calls=0,new_optimizer_updates=0,
        new_generated_model_motions=0,expected_new_amplitude_target_rows=100,budget_seconds=120)
    save('target_source_plan_v1.json',plan)
    import numpy as np
    from scipy.spatial.transform import Rotation
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8'))
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name)
        and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names=ast.literal_eval(node.value)
    groups={side+'_arm':[names.index(prefix+s) for s in ('Shoulder','Arm','Arm1','Hand')]
            for side,prefix in (('left','L'),('right','R'))}
    baseline=np.load(OLD/'e9_rolling.npy',mmap_mode='r',allow_pickle=False)
    teacher=np.load(OLD/'low_lr_rolling.npy',mmap_mode='r',allow_pickle=False)
    with np.load(OLD/'evaluation_data.npz',allow_pickle=False) as bank:
        target=bank['target']
        mean=bank['aa_mean'].astype(np.float64)
        std=np.maximum(bank['aa_std'].astype(np.float64),.01)
    if baseline.shape!=teacher.shape or baseline.shape!=target.shape or baseline.shape!=(5,20,34,192):
        raise ValueError('Exactly the previously opened five archived chains required')
    if mean.shape!=(141,) or std.shape!=(141,):
        raise ValueError('Original axis-angle scales required')
    rows=[]

    def committed(value,index):
        return np.concatenate([value[index,0,:30],*[value[index,i,20:30] for i in (1,2,3)]],axis=0).astype(np.float64)

    def physical(value):
        aa=(value[:,:141]*std+mean).reshape(60,47,3)
        if not np.isfinite(aa).all():
            raise ValueError('Nonfinite archived rotations')
        return Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,47,3,3)

    def amplitude(rotations):
        relative=np.swapaxes(rotations[:,None],-1,-2)@rotations[None,:]
        angle=Rotation.from_matrix(relative.reshape(-1,3,3)).magnitude()
        return float(np.sqrt(np.square(angle).mean()))

    spans=[('native_block',i,i+10) for i in range(0,60,10)]+[('native_full',0,60)]+[
        ('descriptive_prefix',0,stop) for stop in (30,40,50)]
    for index,start in enumerate(STARTS):
        if time.monotonic()-began>120:
            raise TimeoutError('Bounded target-source CPU audit expired')
        tracks=[physical(committed(v,index)) for v in (baseline,teacher,target)]
        for arm,ids in groups.items():
            for scope,a,b in spans:
                x,t,g=[amplitude(r[a:b,ids]) for r in tracks]
                eb,et=abs(x-g),abs(t-g)
                rows.append(dict(chain_start=start,arm=arm,scope=scope,start=a,stop=b,
                    baseline_amplitude_radians=x,source_amplitude_radians=t,target_amplitude_radians=g,
                    baseline_absolute_error=eb,source_absolute_error=et,error_increased=et>eb))
    if len(rows)!=100:
        raise ValueError('Complete fixed source comparisons required')
    native=[r for r in rows if r['scope'].startswith('native')]
    regressions=[r for r in native if r['error_increased']]
    summaries={}
    for arm in groups:
        whole=[r for r in rows if r['arm']==arm and r['scope']=='native_full']
        eb=math.fsum(r['baseline_absolute_error'] for r in whole)/5
        et=math.fsum(r['source_absolute_error'] for r in whole)/5
        summaries[arm]=dict(full_mean_baseline_absolute_error=eb,full_mean_source_absolute_error=et,
            change_percent=100*(et/eb-1) if eb else None,
            full_error5percent_benefit=et<=.95*eb,
            native_regressions=sum(r['arm']==arm for r in regressions),
            full_regressions=sum(r['error_increased'] for r in whole))
    status=('UNCONDITIONAL_HARD_TARGET_TRANSFER_UNSUPPORTED_ON_OPENED_SUPPORT' if regressions
        else 'NECESSARY_SOURCE_TEST_ONLY_NOT_QUALITY_PASS')
    if not regressions and not all(v['full_error5percent_benefit'] for v in summaries.values()):
        status='SOURCE_FULL_AMPLITUDE_JOINT_GAIN_INSUFFICIENT'
    for p,b in zip(paths,bindings):
        if binding(p)!=b:
            raise ValueError('Analysis input changed during read')
    if 'torch' in sys.modules or any(n.split('.')[0] in ('models','trainers') for n in sys.modules):
        raise ValueError('NumPy/SciPy-only target analysis boundary violated')
    result=dict(status=status,selected_source='E095 low-LR E14 rolling',summaries=summaries,
        new_amplitude_target_rows=100,native_amplitude_coordinates=70,
        native_regression_count=len(regressions),regressed_chains=sorted({r['chain_start'] for r in regressions}),
        rows=rows,regressions=regressions,historical_source_context=source_context,
        original_eight_update_gate='REGRESSION_STOP',current8_source_result_not_evaluated=True,
        model_calls=0,optimizer_updates=0,new_generated_model_motions=0,
        real_capture_files_read=2,label_package_read=1,full_quality_profiles_rescored=0,
        no_pose_or_jerk_gain_inferred=True,independent_confirmation=False,
        alternative_sources_or_GT_conditioned_switches_not_tested=True,
        new_training_recipe_selected=False,queued_actions=[],wall_seconds=time.monotonic()-began)
    save('target_source_result_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','regressions','historical_source_context')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
