"""JSON-only acceptance of the completed C7 v3 zero-update diagnostic.

No models, arrays, checkpoints, rerun, activation or training permissions.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_C7_real_graph_acceptance_CPU_20261107_v3'
RUN=ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v3'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def main():
    OUT.mkdir(exist_ok=False)
    inputs=[RUN/name for name in ('scope_v1.json','worker_result_v1.json','completion_v1.json','diagnostic_exit_v1.json')]
    previous=ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v2/worker_result_v1.json'
    preparation=ROOT/'logs/c010_C7_readonly_probe_preparation_CPU_20261107_v3/completion_v1.json'
    old_blueprint=ROOT/'logs/c010_C7_namespace_revision_CPU_20261107_v2/disabled_blueprint_v2.json'
    bindings=[bind(path) for path in inputs+[previous,preparation,old_blueprint]]
    scope,w,complete,exits=[read(path) for path in inputs]
    prepared=read(preparation);before=read(previous);blueprint=read(old_blueprint)
    for name in ('new_probe_source','buffer_guard','CPU_guard_result'):
        row=prepared[name];assert bind(Path(row['path']))==row
    assert complete['result_binding']==bind(inputs[1])
    assert w['status']==complete['status']=='C7_REAL_RESTORE_AND_ONE_BATCH_GRAPH_PASS_ZERO_UPDATE_NOT_QUALITY'
    assert w['failure'] is None and exits['all_recorded_processes_exited'] and not exits['remaining']
    assert w['model_calls']==w['VJPs']==1 and w['updates']==0 and w['batch']==16
    assert w['optimizer_step_attempts']==w['trainer_update_attempts']==0 and not w['forbidden_attempts']
    assert all(w[k] is True for k in ('model_unchanged','optimizer_unchanged','RNG_restored','gradients_unwritten'))
    assert w['model_state_before_buffer_restore_unchanged'] is False
    b=w['buffer_transaction']
    expected={prefix+'.'+field for prefix in ('encoder_exp.hubert_encoder.1','encoder_ges.hubert_encoder.1')
              for field in ('running_mean','running_var','num_batches_tracked')}
    assert b['parameter_values_unchanged'] and not b['changed_parameters'] and not b['errors']
    assert set(b['changed_buffers_before_restore'])==set(b['allowed_batch_norm_buffers'])==expected
    assert b['batch_norm_calls']==b['batch_norm_counter_deltas']=={
        'encoder_exp.hubert_encoder.1':1,'encoder_ges.hubert_encoder.1':1}
    assert b['full_model_state_restored'] and b['original_train_mode_preserved'] and b['temporary_hooks_removed']
    assert all(w['term_adjoints'][key]==1 for key in w['selected_terms'])
    assert all(w['term_adjoints'][key] is None for key in w['excluded_terms'])
    assert math.isfinite(w['parameter_gradient_L2']) and w['parameter_gradient_L2']>0
    same=('restoration','training_indices','loss_logs','term_adjoints','parameter_gradient_L2','selected_terms','excluded_terms')
    assert all(w[key]==before[key] for key in same)
    assert not list(RUN.rglob('*.tar')) and not list(RUN.rglob('*.rng'))
    for section in (blueprint,blueprint['backend_spec'],blueprint['io_manifest_template']):
        assert all(section[k] is False for k in ('execution_enabled','training_authorized','execution_ready'))
    assert blueprint['evaluation_authorized'] is False and not blueprint['queue']
    assert all(blueprint[k] is None for k in ('permit','activation_id','output_root'))
    result=dict(status='C7_SINGLE_BATCH_ZERO_UPDATE_DIAGNOSTIC_ACCEPTED_NOT_TRAINING_OR_QUALITY_ADMISSION',
        scope='Exposed train indices664-679, one FP32 original train-mode forward and one joint VJP',
        actual_model_calls=1,actual_VJPs=1,optimizer_updates=0,new_generation=0,new_quality_scores=0,
        original_four_restore_anchors_match=True,original_nine_terms_computed=True,
        selected_seven_graph_verified=True,excluded_two_not_in_selected_scalar=True,
        finite_nonzero_actual_parameter_gradient=True,parameter_values_unchanged=True,
        changed_buffers_exactly=sorted(expected),counter_deltas=b['batch_norm_counter_deltas'],
        full_model_state_restored=True,Adam_unchanged=True,RNG_restored=True,parameter_grad_buffers_unwritten=True,
        temporary_hooks_removed=True,recorded_process_identities_exited=True,
        same_case_v2_values_unchanged=list(same),old_v2_STOP_preserved=True,
        proof_scope='Worker checks with bound code and JSON readback, not an independent tensor-payload recomputation',
        actual_C7_restore_and_single_batch_graph_verified=True,
        full128_microbatch_accumulation_training_loop_verified=False,
        complete_production_owned_chain_verified=False,
        full_research_owner_handshake_watchdog_STOP_cleanup_verified=False,
        trajectory_or_quality_benefit='NOT_EVALUATED',training_sufficiency='NOT_ESTABLISHED',
        objective_bias='NOT_ESTABLISHED',FM_inherent_jitter='NOT_ESTABLISHED',
        diagnostic_closed_do_not_repeat=True,
        next_bounded_scope='C7-specific independent owner/transport/deadline/STOP/cleanup validation without models or updates',
        training_authorized=False,evaluation_authorized=False,execution_ready=False,
        activation_identity=None,permit=None,queue=[],automatic_training_or_retry=False,
        source_bindings=[scope['probe'],scope['namespace_adapter'],scope['buffer_state_guard_source']],
        input_bindings=bindings)
    save('acceptance_v1.json',result)
    assert all(bind(Path(row['path']))==row for row in bindings)
    save('completion_v1.json',dict(status=result['status'],inputs_unchanged=True,
        acceptance_binding=bind(OUT/'acceptance_v1.json'),finalizer_source=bind(Path(__file__)),
        new_model_calls=0,new_VJPs=0,updates=0,new_quality_scores=0,execution_ready=False,queue=[]))
    print(json.dumps(dict(status=result['status'],actual_model_calls=1,actual_VJPs=1,updates=0,
        changed_BatchNorm_buffers=6,full_model_state_restored=True,execution_ready=False)))


if __name__=='__main__':main()
