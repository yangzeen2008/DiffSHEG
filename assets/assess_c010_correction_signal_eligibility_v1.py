"""Existing-log evidence plus one official-source role review; no inference.

This closes information/representation checks, not a new model quality test.
"""
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2'
OUT=ROOT/'logs/c010_correction_signal_eligibility_CPU_20261107_v1'


def read(path):return json.loads(Path(path).read_text('utf-8'))
def bind(path):
    path=Path(path).resolve();h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(1<<20),b''):h.update(part)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())
def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    assert not OUT.exists(),'One source-role assessment; preserve existing outputs'
    logs=ROOT/'logs/c010_auxiliary_pair_real_20261106_single_v4/events.jsonl'
    metadata=ROOT/'assets/c010_motionreward_role_review_20261107_v1.json'
    inputs=[logs,RUN/'generation_complete.json',RUN/'metrics_result.json',metadata]
    completion=ROOT/'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2/activation_consumption_v1.json'
    assert read(completion)['status']=='SINGLE_ZERO_UPDATE_EVALUATION_COMPLETE_ATTEMPT_CONSUMED'
    counts=Counter();keys=set();losskeys=set()
    with logs.open('r',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['event']!='microbatch_complete':continue
            counts[row['arm']]+=1;keys.update(row);losskeys.update(row['losses'])
    assert counts==dict(A_nine=1505,B_four=1505)
    assert keys=={'event','phase','elapsed_seconds','model_calls','training_model_calls','generation_model_calls',
        'update_attempts','completed_updates','arm','epoch','microbatch','losses','RNG_state_sha256'}
    receipts=read(RUN/'generation_complete.json')['receipts']
    packet_bindings={(row['case_id'],row['track']):row for row in read(RUN/'metrics_result.json')['metric_result']['cases']}
    cases=[];condition_hashes=set();target_hashes=set();desired=[]
    for seed in (1234,4321):
        case=f'val_chain_02000_seed_{seed}';tracks={}
        for track in ('E9','A_nine'):
            receipt=next(row for row in receipts if row['case_id']==case and row['track']==track)
            path=Path(packet_bindings[case,track]['path']);assert bind(path)['sha256']==packet_bindings[case,track]['sha256']
            inputs.append(path);metric=read(path)['metrics']
            condition_hashes.add(receipt['conditions_sha256']);target_hashes.add(metric['target_sha256'])
            tracks[track]=dict(receipt=receipt,metric=metric)
        changes={}
        for arm in ('left_arm','right_arm'):
            key='gesture_jerk/interior/'+arm
            baseline=math.sqrt(tracks['E9']['metric']['self_motion'][key]['prediction_energy'])
            candidate=math.sqrt(tracks['A_nine']['metric']['self_motion'][key]['prediction_energy'])
            changes[arm]=dict(E9_RMS=baseline,A_RMS=candidate,change_percent=100*(candidate/baseline-1))
        label='both_arms_decrease' if all(x['change_percent']<0 for x in changes.values()) else 'both_arms_increase'
        assert (seed==1234 and label=='both_arms_decrease') or (seed==4321 and label=='both_arms_increase')
        assert all((x['change_percent']>0)==(seed==4321) for x in changes.values())
        desired.append(label)
        cases.append(dict(case_id=case,seed=seed,arm_jerk=changes,descriptive_jerk_direction=label,
            receipt_fields={track:{key:tracks[track]['receipt'][key] for key in
                ('conditions_sha256','noise_sha256','committed_sha256')} for track in ('E9','A_nine')},
            target_sha256=tracks['A_nine']['metric']['target_sha256']))
    assert len(condition_hashes)==len(target_hashes)==1 and len(set(desired))==2
    official=read(metadata)
    assert official['commit']=='84543efec6bf8c0d819bfa75665f5c820c35daae'
    assert len(official['files'])==5 and all(x['tree_blob_matches'] for x in official['files'])
    histories=[ROOT/'paper-workbench/records'/name for name in (
        '2026-11-02-c010-condition-signal-followup.md','2026-11-02-c010-independent-quality-signal-screen.md',
        '2026-11-02-c010-original-target-identification-feasibility.md',
        '2026-11-07-c010-A-source-local-residual-atlas.md')]
    inputs+=histories+[completion]
    bindings=[bind(p) for p in inputs]
    OUT.mkdir()
    save('training_log_information_v1.json',dict(status='EXISTING_LOG_SCHEMA_OBSERVATION',
        training_records=dict(counts),recorded_keys=sorted(keys),loss_keys=sorted(losskeys),
        contains_per_example_loss_or_condition_response=False,
        can_reconstruct_source_specific_correction_from_batch_mean_without_new_assumptions=False,
        no_claim_the_original_training_data_lacks_condition_features=True,
        conclusion='The persisted batch means/RNG digests are not a new inference-available sample quality or correction label.'))
    save('same_external_condition_counterexample_v1.json',dict(status='EXISTING_PAIRED_RESULTS_ONLY',cases=cases,
        external_conditions_sha256=next(iter(condition_hashes)),target_sha256=next(iter(target_hashes)),
        external_condition_scope='Speech audio/HuBERT/speaker features in the original conditions digest; not the full model input including noise, current state or own history',
        conclusion='A deterministic speech/speaker-only binary gate cannot reproduce both observed arm-jerk direction labels for this pair. It can abstain on the whole source; this is not an impossibility theorem for conditional expected quality.',
        not_a_full_quality_pass_label=True,posthoc_exposed_development_pair=True,
        no_statistical_independence_or_generalization_claim=True))
    save('official_motionreward_source_review_v1.json',official)
    save('eligibility_decision_v1.json',dict(status='NECESSARY_ROLE_SCREEN_COMPLETE_NO_FULL_CORRECTION_SIGNAL_ADMITTED',
        bounded_search_scope='One newly selected official candidate; earlier SGP/SemGes/CSMP/semantic retrieval, MotionCritic and JEGAL paths not rerun',
        speech_speaker_only_gate='Cannot individually distinguish the fixed Scott pair; may abstain, cannot claim full quality',
        motionreward_full_role='NO_GO_FOR_ADVERTISED_BODY_REPRESENTATIONS_AS_A_FINGER_FACE_CORRECTION_ORACLE',
        motionreward_body_auxiliary='NOT_EVALUATED; different role, no download/install/test queued',
        representation_argument='With the standard22-body projection P, a finger-only change d leaves P(m+d)=P(m); a fixed-RNG scorer using P cannot identify that change. No actual trajectory perturbation or score was run.',
        no_unsupported_201_branch_upgrade=True,
        next_candidate_required_inputs=['Available external condition','Actual candidate trajectory with individual fingers preserved','Fixed temporal scale and declared representation'],
        next_candidate_required_evidence=['Dependence on the actual trajectory, not just condition labels',
            'Necessary controls for local amplitude/timing/pose changes, retaining gains and regressions',
            'No GT/E9-derived deployment switch; no claim the Scott directions are full quality labels'],
        current_repair_ready=False,quality_gates_changed=False,execution_enabled=False,queue=[]))
    assert not any(name.split('.')[0] in ('torch','numpy','models','trainers','datasets') for name in sys.modules)
    for row in bindings:assert bind(row['path'])==row
    save('completion_v1.json',dict(status='COMPLETE_READ_ONLY_SIGNAL_ELIGIBILITY_ASSESSMENT',
        recorded_local_time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        training_log_rows_read=3010,existing_motion_metric_packets_read=4,new_candidate_official_source_files_read=5,
        input_bindings=bindings,source_binding=bind(Path(__file__)),
        model_calls=0,optimizer_updates=0,new_generation_calls=0,new_motion_measurements=0,new_quality_scores=0,
        checkpoint_or_array_loads=0,external_weights_downloaded=False,external_model_installed=False,
        old_sources_scores_and_gates_unchanged=True,execution_enabled=False,queue=[],
        artifact_bindings=[bind(OUT/name) for name in ('training_log_information_v1.json',
            'same_external_condition_counterexample_v1.json','official_motionreward_source_review_v1.json','eligibility_decision_v1.json')]))
    print(json.dumps(dict(status='COMPLETE_READ_ONLY_SIGNAL_ELIGIBILITY_ASSESSMENT',
        shared_external_condition_hash=next(iter(condition_hashes)),Scott_cases=cases,
        new_candidate_role='Body-only auxiliary not evaluated; full finger/face correction role not eligible',
        model_calls=0,optimizer_updates=0,new_scores=0),indent=2))


if __name__=='__main__':main()
