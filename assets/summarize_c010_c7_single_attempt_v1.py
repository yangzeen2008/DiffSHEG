"""Post-exit JSON summary of this one C7 run; no model, scoring or retries."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
ACT=ROOT/'logs/c010_C7_one_shot_activation_20261107_single_v1'
RUN=ROOT/'logs/c010_C7_real_20261107_single_v1'
OUT=ROOT/'logs/c010_C7_single_attempt_summary_CPU_20261107_v1'


def binding(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    assert path.stat().st_size<=1 << 20,'Bounded terminal metadata'
    return json.loads(path.read_text(encoding='utf-8'))


def last_event():
    path=RUN/'events.jsonl'
    if not path.exists():return None
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-131072));lines=stream.read(131072).splitlines()
    for line in reversed(lines):
        try:return json.loads(line)
        except (ValueError,UnicodeError):pass
    return None


def detail_count(value):
    if isinstance(value,list):return len(value)
    assert value['storage']=='bounded_lossless_JSON_shards_v1'
    return value['length']


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def main():
    supervisor_path=ACT/'supervisor_result_v1.json'
    assert supervisor_path.is_file(),'Wait for the same supervisor terminal receipt, never launch anything'
    supervisor=read(supervisor_path)
    assert supervisor['owned_exit_observation']['all_recorded_owned_identities_exited'],'Exit not confirmed'
    owner_path=RUN/'owner_result_v1.json'
    owner=read(owner_path) if owner_path.exists() else None
    event=last_event()
    result=dict(schema='c010_C7_single_attempt_post_exit_summary_v1',
        supervisor_status=supervisor['status'],supervisor_error=supervisor['error'],
        owner_status=None if owner is None else owner['status'],
        owner_error=None if owner is None else owner['error'],
        elapsed_seconds=supervisor['elapsed_seconds'],
        all_outer_recorded_identities_exited=True,
        all_owner_recorded_identities_exited=None if owner is None else owner['owned_exit_observation']['all_recorded_owned_identities_exited'],
        final_counters=None if event is None else {key:event.get(key) for key in
            ('model_calls','training_model_calls','generation_model_calls','update_attempts','completed_updates')},
        last_event=None if event is None else event.get('event'),
        worker_STOP_error=None if event is None else event.get('error'),
        numerical_quality_complete=False,comparisons={},
        new_model_calls_by_this_summary=0,new_VJPs=0,new_optimizer_updates=0,
        new_motion_measurements=0,new_quality_evaluations=0,automatic_retry=False,automatic_resume=False,
        default_promotion=False,independent_confirmation=False,naturalness='NOT_MEASURED',
        training_sufficiency_proven=False,objective_bias_proven=False,FM_inherent_jitter_proven=False,queue=[])
    paths=[supervisor_path]
    if owner is not None:
        paths.append(owner_path)
        result['worker_observed_resources']=owner['worker_observed_resources']
    consumer_path=RUN/'quality_decision/consumer_status.json'
    index_path=RUN/'quality_decision/index.json'
    if consumer_path.exists():
        consumer=read(consumer_path);paths.append(consumer_path)
        result['consumer_status']=consumer['status'];result['consumer_error']=consumer['error']
        if consumer['status']=='JSON_DECISION_CONSUMER_COMPLETED' and index_path.exists():
            index=read(index_path);paths.append(index_path)
            assert index['schema']=='c010_C7_full_quality_decision_v1'
            assert set(index['comparisons'])=={'C7_vs_E9','C7_vs_A','C7_vs_B'}
            for name,comparison in index['comparisons'].items():
                benefits=comparison['benefit_checks'];assert len(benefits)==5
                costs=detail_count(comparison['all_cost_differences']);assert costs==2890
                result['comparisons'][name]=dict(numerical_gate=comparison['numerical_gate'],
                    baseline_track=comparison['baseline_track'],candidate_track=comparison['candidate_track'],
                    benefit_checks=[dict(row,reduction_percent=None if row['reduction'] is None
                                         else 100*row['reduction']) for row in benefits],
                    regressions=detail_count(comparison['regressions']),all_cost_coordinates=costs,
                    full_cost_details=comparison['all_cost_differences'],full_regression_details=comparison['regressions'])
            result.update(numerical_quality_complete=True,numerical_decision=index['decision'],
                C7_qualified_this_panel_only=index['C7_qualified_this_panel_only'],
                C7_incremental_support_over_A_this_panel_only=index['C7_incremental_support_over_A_this_panel_only'],
                source_count=index['source_count'],seed_cases=index['seed_cases'],
                reused_reference_records=index['reused_reference_records'],new_C7_records=index['new_C7_records'])
    for name in ('endpoints.json','generation_complete.json','metrics_result.json','metric_only_result.json',
                 'quality_consumer_manifest.json','fixed_risk/completion.json','fixed_risk/summary.json'):
        path=RUN/name
        if path.exists():paths.append(path)
    success=supervisor['status']=='C7_SINGLE_ATTEMPT_COMPLETE_NOT_QUALITY_ADMISSION'
    numerical_complete=result['numerical_quality_complete']
    corrected_index=None
    if numerical_complete:
        assert result['final_counters']==dict(model_calls=9761,training_model_calls=1505,
            generation_model_calls=8000,update_attempts=755,completed_updates=755)
        endpoints=read(RUN/'endpoints.json');assert set(endpoints)=={'C7_group'}
        assert endpoints['C7_group']['epoch']==14 and endpoints['C7_group']['additional_updates']==755
        generation=read(RUN/'generation_complete.json');assert len(generation['receipts'])==10
        assert all(row['track']=='C7_group' and row['frames']==60 for row in generation['receipts'])
        risk=read(RUN/'fixed_risk/completion.json')
        assert risk['risk_root_calls']==256 and risk['whole_root_calls']==9761 and risk['rows']==3712
        assert risk['optimizer_updates']==0 and risk['phase_RNG_restored']
        assert len(list((RUN/'metrics').glob('*.json')))==10
        result.update(fixed_risk_model_calls=256,fixed_risk_rows=3712,new_generation_captures=10,
                      trained_C7_endpoint=endpoints['C7_group'])
        if not success:
            assert event['error']=="KeyError: 'evidence_origin'",'Only the observed final metadata STOP is completed here'
            assert not owner['cleanup_errors'] and not supervisor['cleanup_errors']
            assert 'evidence_origin' not in index
            manifest_path=RUN/'quality_consumer_manifest.json'
            expected=next(row for row in consumer['input_bindings'] if Path(row['path']).resolve()==manifest_path.resolve())
            assert binding(manifest_path)==expected,'Use the exact manifest checked by the completed consumer'
            from utils.c010_c7_quality_origin_v1 import attach_evidence_origin
            corrected_index=attach_evidence_origin(index,read(manifest_path))
            unchanged=dict(corrected_index);unchanged.pop('evidence_origin')
            assert unchanged==index,'No numerical or provenance-confidence field changes'
            result.update(reporting_STOP_cause="Missing evidence_origin envelope field after completed JSON decision",
                raw_STOP_preserved=True,metadata_completed_without_retraining_or_reevaluation=True,
                metadata_correction_source=binding(ROOT/'utils/c010_c7_quality_origin_v1.py'))
    if success:
        assert owner is not None and owner['status']=='OWNED_ATTEMPT_CLOSED_NOT_SCIENTIFIC_ADMISSION'
        assert not owner['cleanup_errors'] and not supervisor['cleanup_errors']
        assert numerical_complete
    result['execution_completed']=success
    result['numerical_work_complete']=numerical_complete
    result['status']=('C7_EXECUTION_COMPLETE_QUALITY_REPORTED_NO_DEFAULT_PROMOTION' if success else
        'C7_NUMERICAL_EVALUATION_COMPLETE_METADATA_FINALIZATION_STOP' if numerical_complete else
        'C7_ATTEMPT_STOP_PARTIAL_EVIDENCE_NO_RETRY')
    inputs=[binding(path) for path in paths]
    OUT.mkdir(exist_ok=False)
    if corrected_index is not None:
        save('quality_index_with_origin_v1.json',corrected_index)
        result['derived_index_binding']=binding(OUT/'quality_index_with_origin_v1.json')
    result['input_bindings']=inputs
    save('summary_v1.json',result)
    assert all(binding(Path(row['path']))==row for row in inputs)
    save('completion_v1.json',dict(status=result['status'],summary_binding=binding(OUT/'summary_v1.json'),
        summarizer_source=binding(Path(__file__)),inputs_unchanged=True,
        new_model_calls=0,new_VJPs=0,updates=0,new_quality_scores=0,default_promotion=False,queue=[]))
    print(json.dumps({key:value for key,value in result.items() if key in
        ('status','final_counters','numerical_decision','C7_qualified_this_panel_only','C7_incremental_support_over_A_this_panel_only')}))
    for name,comparison in result['comparisons'].items():
        print(json.dumps(dict(comparison=name,gate=comparison['numerical_gate'],
            regression_rows=comparison['regressions'],core_reduction_percent=[row['reduction_percent'] for row in comparison['benefit_checks']])))


if __name__=='__main__':main()
