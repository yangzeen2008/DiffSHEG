"""Publish C7-specific metadata without changing the reviewed source artifacts.

The first blueprint retains historical A/B descriptive fields. This exclusive
final copy removes those stale descriptors; no source/control/math is rerun.
"""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_C7_source_chain_CPU_20261107_v1'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    receipt_path=OUT/'completion_v1.json'
    receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
    for b in receipt['input_bindings']+receipt['output_bindings']+receipt['runtime_source_bindings']+[receipt['preparation_script']]:
        assert bind(Path(b['path']))==b,b['path']
    old_path=OUT/'source_chain_blueprint_v1.json'
    inputs=[bind(old_path),bind(receipt_path)]
    plan=copy.deepcopy(json.loads(old_path.read_text(encoding='utf-8')))
    spec=plan['backend_spec'];io=plan['io_manifest_template']
    spec['legacy_training_IO_source']=spec.pop('training_IO_source')
    spec['legacy_training_IO_manifest']=spec.pop('training_IO_manifest')
    spec['training_IO_source']=bind(ROOT/'assets/c010_c7_runtime_v1.py')
    spec['training_IO_manifest']=None
    spec['training_IO_manifest_location']='Owner-bound plan.io_manifest_template, not the old A/B manifest'
    spec['fixed_risk_adapter']=bind(ROOT/'assets/c010_c7_execution_adapters_v1.py')
    spec['quality_connector']=bind(ROOT/'assets/c010_c7_execution_backend_v1.py')
    contract=spec['quality_contract']
    contract.update(status='C7_SOURCE_ONLY_NOT_RUNTIME_OR_QUALITY_VALIDATED',
        decisions=['C7_vs_E9','C7_vs_A','C7_vs_B'],scoring_records=40,
        reference_records_reused=30,new_C7_records_required=10)
    contract.pop('B_incremental',None)
    contract['C7_incremental']='C7 qualifies vs E9, no C7/A cost regression, all five no worse and at least one original5-percent gain'
    io.pop('all30_bound_generated_files_before_dev_GTs_and_risk_score_outputs',None)
    io['all_new10_plus_reference30_declarations_before_development_labels']=True
    io['new_capture_file_hash_barrier_count']=10
    io['reference_packet_payloads_rehashed_in_preparation']=False
    plan['remaining']=[
        'No named activation, permit, live launcher, or run root has been created.',
        'C7-specific owner/IO/child transport and actual model/Adam/RNG/loss graph remain runtime-unverified.',
        'Actual new C7 outputs, fixed risks, metric packets and full numerical decision do not yet exist.']
    plan['status']='C7_SOURCE_CHAIN_FINAL_METADATA_DISABLED_NOT_RUNTIME_ADMITTED'
    plan['first_blueprint_binding']=bind(old_path)
    for obj in (plan,spec,io):
        assert all(obj[k] is False for k in ('execution_enabled','training_authorized','execution_ready'))
    assert plan['evaluation_authorized'] is False
    assert plan['permit'] is plan['output_root'] is plan['activation_id'] is plan['activation_identity'] is None
    assert plan['queue']==[] and spec['queue']==[]
    assert spec['fixed_scope']['arms']==['C7_group']
    assert contract['physical_coordinates_per_case']==289 and contract['all_cost_rows_three_comparisons']==8670
    assert plan['proposed_expected_new_counts']['model_calls']==9761
    assert all(bind(Path(b['path']))==b for b in inputs)
    save('source_chain_blueprint_final_v1.json',plan)
    save('final_publication_receipt_v1.json',dict(status='COMPLETE_DISABLED_SOURCE_BLUEPRINT_FINALIZATION',
        input_bindings=inputs,inputs_unchanged=True,final_blueprint_binding=bind(OUT/'source_chain_blueprint_final_v1.json'),
        finalizer_source=bind(Path(__file__)),source_review_not_repeated=True,
        old_AB_metadata_descriptors_retained_in_first_blueprint=True,
        source_files_modified=False,owner_or_child_invocations=0,model_calls=0,updates=0,
        new_generation=0,new_motion_measurements=0,new_quality_scores=0,queue=[]))
    print(json.dumps(dict(status='COMPLETE_DISABLED_SOURCE_BLUEPRINT_FINALIZATION',
        comparisons=contract['decisions'],new_records=10,reused_records=30,
        model_calls=0,updates=0,execution_ready=False)))


if __name__=='__main__':
    main()
