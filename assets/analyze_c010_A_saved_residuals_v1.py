"""Read existing A/E9 JSON costs and energies; no model or measurement rerun.

The atlas is descriptive and post hoc. It changes no score, gate or recipe.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2'
OUT=ROOT/'logs/c010_A_residual_atlas_CPU_20261107_v1'


def read(path):return json.loads(Path(path).read_text('utf-8'))
def bind(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def checked(row):
    assert bind(row['path'])==row
    return read(row['path'])
def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def category(row):
    m=row['metric']
    if m.startswith('native173/amplitude_absolute_error'):return 'local_amplitude'
    if m.startswith('native173/component_mse/gesture_pose'):return 'local_pose'
    if m.startswith('world_hand_errors/position_RMS_error_cm'):return 'world_position'
    if m.startswith(('world_hand_errors/pairwise_RMS','world_hand_errors/max_pairwise')):return 'world_amplitude'
    if m.startswith('world_hand_errors/jerk_RMS'):return 'world_jerk_GT_error'
    return 'other_retained_costs'


def counts(rows):
    return dict(total=len(rows),regressions=sum(x['delta']>0 for x in rows),
                improvements=sum(x['delta']<0 for x in rows),equal=sum(x['delta']==0 for x in rows))


def main():
    assert not OUT.exists(),'Preserve original analysis output'
    completion=read(ROOT/'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2/activation_consumption_v1.json')
    assert completion['status']=='SINGLE_ZERO_UPDATE_EVALUATION_COMPLETE_ATTEMPT_CONSUMED'
    index=read(RUN/'quality_decision/index.json');result=read(RUN/'metrics_result.json')
    comparison=index['comparisons']['A_vs_E9']
    rows=[]
    for part in comparison['all_cost_differences']['parts']:rows.extend(checked(part))
    assert len(rows)==2890 and sum(x['delta']>0 for x in rows)==1047
    registry_path=ROOT/'logs/c010_val_fk_source_metadata_CPU_20261102/source_registry_v1.json'
    sources=read(registry_path)['sources'];risk=read(RUN/'fixed_risk/summary.json')
    packets={}
    metric_bindings=[]
    for entry in result['metric_result']['cases']:
        if entry['track'] not in ('E9','A_nine'):continue
        path=Path(entry['path']);binding=bind(path);assert binding['sha256']==entry['sha256']
        metric_bindings.append(binding);packets[entry['case_id'],entry['track']]=read(path)['metrics']
    atlas=[];paired_rows=[];per_case=[]
    for axis,source in enumerate(sources):
        clip=source['source_key'];subset=[x for x in rows if x['clip']==clip]
        assert len(subset)==578
        grouped=defaultdict(list)
        for row in subset:grouped[row['metric']].append(row)
        assert len(grouped)==289 and all({r['seed'] for r in v}=={1234,4321} for v in grouped.values())
        pair_counts=defaultdict(Counter)
        for metric,values in grouped.items():
            flags=[x['delta']>0 for x in values];benefit=[x['delta']<0 for x in values]
            direction='both_regress' if all(flags) else 'both_improve' if all(benefit) else 'mixed'
            pair_counts[category(values[0])][direction]+=1
            paired_rows.append(dict(source_key=clip,recording_clip=source['clip'],metric=metric,
                category=category(values[0]),paired_direction=direction,values=values))
        families={key:counts([x for x in subset if category(x)==key]) for key in sorted({category(x) for x in subset})}
        blocks={span:counts([x for x in subset if category(x)=='local_amplitude' and '/'+span+'/' in x['metric']])
                for span in ('0:10','10:20','20:30','30:40','40:50','50:60','0:60')}
        sides={side:counts([x for x in subset if category(x)=='local_amplitude' and x['metric'].endswith('/'+side)])
               for side in ('all','left_arm','right_arm','left_fingers','right_fingers','face','mouth_jaw','other_face')}
        a,b=[risk['risk'][track]['development']['sources'][axis]['weighted_risk'] for track in ('E9','A_nine')]
        risk_changes={key:dict(baseline=a[key],candidate=b[key],change_percent=100*(b[key]/a[key]-1))
                      for key in ('loss_model_pred','original_nine_total')}
        cases=[]
        for seed in (1234,4321):
            case=f'{clip}_seed_{seed}';p={t:packets[case,t] for t in ('E9','A_nine')}
            energies={}
            for part in ('left_arm','right_arm','left_fingers','right_fingers'):
                for field in ('gesture_velocity','gesture_jerk'):
                    key=f'{field}/interior/{part}'
                    e9,aa=[math.sqrt(p[t]['self_motion'][key]['prediction_energy']) for t in ('E9','A_nine')]
                    gt=math.sqrt(p['A_nine']['self_motion'][key]['target_energy'])
                    energies[key]=dict(E9_RMS=e9,A_RMS=aa,GT_RMS=gt,
                        change_percent=100*(aa/e9-1) if e9 else None,
                        operation='sqrt of saved energy for display; no trajectory measurement')
            item=dict(source_key=clip,recording_clip=source['clip'],seed=seed,
                stored_motion_RMS=energies,cost_counts=counts([x for x in subset if x['seed']==seed]))
            per_case.append(item);cases.append(item)
        atlas.append(dict(source_key=clip,recording_clip=source['clip'],window_indices=source['window_indices'],
            all_costs=counts(subset),by_family=families,paired_seed_directions=dict(pair_counts),
            amplitude_by_block=blocks,amplitude_by_region=sides,
            development_fixed_risk_changes=risk_changes,cases=cases))
    assert len(paired_rows)==1445
    # These are observed counterexamples, not new quality gates or teachers.
    def select(clip,metric):return next(x for x in paired_rows if x['source_key']==clip and x['metric']==metric)
    examples=[]
    for clip,metric in (
        ('val_chain_04000','native173/amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/left_fingers'),
        ('val_chain_04000','native173/amplitude_absolute_error/block/20:30/gesture_pairwise_rms_radians/left_arm'),
        ('val_chain_04000','native173/amplitude_absolute_error/block/50:60/gesture_pairwise_rms_radians/left_arm'),
        ('val_chain_04000','world_hand_errors/pairwise_RMS_absolute_GT_error_cm/50:60/LeftHand'),
        ('val_chain_04000','world_hand_errors/position_RMS_error_cm/full/LeftHand'),
        ('val_chain_00000','world_hand_errors/position_RMS_error_cm/full/RightHand')):
        examples.append(select(clip,metric))
    history_paths=[ROOT/'paper-workbench/records'/name for name in (
        '2026-09-26-v5-hand-field-regression.md','2026-09-26-v5-known5-source-provenance.md',
        '2026-11-02-c010-feedback-correction-evidence-review.md','2026-11-02-c010-e095-taskspace-distance-screen.md',
        '2026-11-02-c010-e095-local-regression-geometry.md','2026-09-25-v5-memorization-continuation.md',
        '2026-10-26-c010-same-family-causal-evidence-reconciliation.md')]
    original_bindings=[bind(RUN/'quality_decision/index.json'),bind(RUN/'fixed_risk/summary.json'),bind(RUN/'metrics_result.json'),
        bind(registry_path),bind(ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py')]+metric_bindings
    original_bindings+=comparison['all_cost_differences']['parts']
    OUT.mkdir()
    save('all_sources_atlas_v1.json',dict(status='POSTHOC_EXISTING_SCORE_ATLAS_NOT_NEW_EVALUATION',sources=atlas,
        speaker_identities=4,statistical_independence_certified=False,source_recordings=5,seeds_per_recording=2,
        weighting_unchanged='Original five-source weights; Wayne has two sources; no reweighting or new gate'))
    save('all_paired_metric_directions_v1.json',dict(rows=paired_rows,row_count=1445,
        source_seed_metric_cost_rows=2890,no_rows_dropped=True,independent_sample_count_claimed=False))
    save('fixed_counterexamples_v1.json',dict(examples=examples,selection='post hoc descriptive; not blind validation',
        committed_timeline=dict(first_0_30='Cold window0, no prior generated history',
            block_20_30='Within initial cold window, before first handoff',later_30_60='Three self-history submissions of10frames'),
        amplitude_sign='Absolute GT errors do not identify over-amplitude versus under-amplitude; do not infer a global gain direction',
        world_units='Inherited diagnostic FK, fixed zero root/unmodeled identity; not actual global translation certification'))
    save('history_and_next_decision_v1.json',dict(status='RESIDUAL_LOCALIZATION_COMPLETE_NO_REPAIR_ADMITTED',
        history_bindings=[bind(p) for p in history_paths],
        same_lawrence_recording_already_studied=True,
        prior_E141='Same recording,20-window earlier model, late right-middle-finger pose/history failure; not identical to present4-window left-finger amplitude and arm jerk behavior',
        known5='Same five recordings and four speakers already documented; source-conditioned benefits/failures are not a new mechanism',
        new_evidence='Current755-update A endpoint and two seeds show Lawrence risk下降 while both-arm interior jerk worsens; cold20:30 and late50:60 amplitude costs recur',
        no_causal_attribution_to_history_loss_or_specific_joint=True,
        no_current_candidate_has_new_inference_available_correction_signal=True,
        closed_routes_not_reopened=['Uniform smoothing or amplification','E9/reference trajectory protection',
            'History substitution/feedback removal','Adding spatial MSE as a presumed amplitude guarantee',
            'Deleting the five gesture auxiliary losses','Treating another endpoint curve as convergence proof'],
        next_scope='Use this frozen necessary-counterexample set to screen a specifically proposed new inference-available correction signal; keep full five-source panel for any future validation. No more slicing alone as causal progress.',
        new_training_sampling_scoring_or_candidate_queue=[]))
    assert not any(name.split('.')[0] in ('torch','numpy','models','trainers','datasets') for name in sys.modules)
    for row in original_bindings:assert bind(row['path'])==row
    save('completion_v1.json',dict(status='COMPLETE_EXISTING_JSON_RESIDUAL_ANALYSIS',
        recorded_local_time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        existing_cost_rows_consumed=2890,paired_metric_rows_retained=1445,existing_metric_packets_read=20,
        input_bindings=original_bindings,history_bindings=[bind(p) for p in history_paths],source_binding=bind(Path(__file__)),
        source_outputs_unchanged=True,model_calls=0,optimizer_updates=0,backward_or_VJP=0,
        new_generation_calls=0,new_motion_measurements=0,metric_producer_calls=0,new_quality_scores=0,
        capture_weight_or_label_array_loads=0,execution_enabled=False,queue=[],default_promotion=False,
        old_scores_gates_or_inference_changed=False,
        artifact_bindings=[bind(OUT/name) for name in ('all_sources_atlas_v1.json','all_paired_metric_directions_v1.json',
            'fixed_counterexamples_v1.json','history_and_next_decision_v1.json')]))
    print(json.dumps(dict(status='COMPLETE_EXISTING_JSON_RESIDUAL_ANALYSIS',
        sources=[dict(source=x['source_key'],costs=x['all_costs'],families=x['by_family'],
            local_amplitude_both_seed_regressions=x['paired_seed_directions']['local_amplitude'].get('both_regress',0)) for x in atlas],
        model_calls=0,new_scores=0),indent=2))


if __name__=='__main__':main()
