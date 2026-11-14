"""Read existing C7 v2 evidence, prepare buffer-preserving v3; no real retry."""
import ast
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_C7_readonly_probe_preparation_CPU_20261107_v3'
PREVIOUS=ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v2'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def main():
    OUT.mkdir(exist_ok=False)
    w=json.loads((PREVIOUS/'worker_result_v1.json').read_text(encoding='utf-8'))
    exits=json.loads((PREVIOUS/'diagnostic_exit_v1.json').read_text(encoding='utf-8'))
    cpu_path=ROOT/'logs/c010_C7_readonly_state_CPU_20261107_v1/result_v1.json'
    cpu=json.loads(cpu_path.read_text(encoding='utf-8'))
    assert w['model_calls']==w['VJPs']==1 and w['updates']==0
    assert not w['forbidden_attempts'] and w['optimizer_step_attempts']==w['trainer_update_attempts']==0
    assert w['model_unchanged'] is False and all(w[k] is True for k in
        ('optimizer_unchanged','RNG_restored','gradients_unwritten'))
    assert exits['all_recorded_processes_exited']
    assert set(w['selected_terms'])|set(w['excluded_terms'])==set(w['term_adjoints'])
    assert all(w['term_adjoints'][name]==1 for name in w['selected_terms'])
    assert all(w['term_adjoints'][name] is None for name in w['excluded_terms'])
    assert math.isfinite(w['parameter_gradient_L2']) and w['parameter_gradient_L2']>0
    anchors=[]
    for arm in ('A_nine','B_four'):
        path=ROOT/'logs/c010_auxiliary_pair_real_20261106_single_v4'/arm/'parent_restoration.json'
        row=json.loads(path.read_text(encoding='utf-8'))
        assert all(w['restoration'][k]==row[k] for k in
                   ('model','parent_adam','trainable_layout','rng_after_restore'))
        anchors.append(bind(path))
    assert cpu['status']=='C7_READONLY_TRAINING_STATE_SYNTHETIC_CPU_PASS_NOT_REAL_GRAPH'
    assert cpu['actual_C7_model_calls']==cpu['VJPs']==cpu['optimizer_updates']==0
    for binding in cpu['source_bindings']:
        assert bind(Path(binding['path']))==binding
    old_source=ROOT/'assets/verify_c010_c7_real_graph_v2.py'
    scope=json.loads((PREVIOUS/'scope_v1.json').read_text(encoding='utf-8'))
    assert bind(old_source)==scope['probe']
    text=old_source.read_text(encoding='utf-8')
    changes={
        "OUT = ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v2'":
        "OUT = ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v3'",
        'started=time.monotonic(); backend=None; saved_rng=None; torch=None':
        'started=time.monotonic(); backend=None; saved_rng=None; torch=None; state_guard=None',
        '            saved_rng=backend._rng()':
        "            saved_rng=backend._rng()\n"
        "            from assets.c010_c7_readonly_training_state_v1 import ReadonlyTrainingState\n"
        "            state_guard=ReadonlyTrainingState(trainer.encoder,torch,backend.nested_hash,\n"
        "                expected_batch_norm_names=('encoder_exp.hubert_encoder.1','encoder_ges.hubert_encoder.1'))",
        '            torch.cuda.synchronize(); backend._check()':
        "            torch.cuda.synchronize(); backend._check()\n"
        "            state['model_state_before_buffer_restore_unchanged']=backend.nested_hash(trainer.encoder.state_dict())==before['model']\n"
        "            state['buffer_transaction']=state_guard.finish()",
        '        if backend is not None:\n            state[\'model_calls\']=backend.model_calls':
        "        if backend is not None:\n"
        "            if state_guard is not None and not state_guard.closed:\n"
        "                try: state['buffer_transaction_on_exit']=state_guard.finish()\n"
        "                except BaseException as exc:\n"
        "                    state['buffer_cleanup_error']=dict(type=type(exc).__name__,message=str(exc),receipt=state_guard.receipt)\n"
        "            state['model_calls']=backend.model_calls",
        "namespace_adapter=bind(ROOT/'assets/c010_c7_archive_namespace_v1.py'),":
        "namespace_adapter=bind(ROOT/'assets/c010_c7_archive_namespace_v1.py'),\n"
        "        buffer_state_guard_source=bind(ROOT/'assets/c010_c7_readonly_training_state_v1.py'),",
    }
    for before,after in changes.items():
        assert text.count(before)==1,before
        text=text.replace(before,after)
    ast.parse(text)
    destination=ROOT/'assets/verify_c010_c7_real_graph_v3.py'
    with destination.open('x',encoding='utf-8',newline='\n') as stream:stream.write(text)
    source=PREVIOUS/'bound_sources/models/transformer.py'
    config=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/config.json'
    cfg=json.loads(config.read_text(encoding='utf-8'))
    assert cfg['encode_hubert'] is True and cfg['addHubert'] is True and not cfg['expAddHubert']
    save('v2_evidence_readback_v1.json',dict(
        status='C7_RESTORATION_AND_SELECTED_GRAPH_OBSERVED_FULL_STATE_GUARD_STOP',
        source_result=bind(PREVIOUS/'worker_result_v1.json'),exits=bind(PREVIOUS/'diagnostic_exit_v1.json'),
        restoration_matches_original_AB=True,reference_restore_bindings=anchors,
        actual_model_calls=1,actual_VJPs=1,optimizer_updates=0,
        original_nine_terms_constructed=True,selected_seven_adjoints_all_one=True,excluded_two_adjoints_none=True,
        parameter_gradient_L2=w['parameter_gradient_L2'],optimizer_unchanged=True,RNG_restored=True,
        parameter_grad_buffers_unwritten=True,full_model_state_unchanged=False,
        separate_parameter_values_unchanged=None,exact_changed_state_keys=None,
        state_change_candidate='Train-mode HuBERT BatchNorm running statistics and counters',
        candidate_status='SOURCE_SUPPORTED_NOT_TENSOR_DIFF_AUTHENTICATED',
        source_bindings=[bind(source),bind(config)],
        training_or_quality_conclusion=False,execution_ready=False))
    save('completion_v1.json',dict(status='C7_BUFFER_PRESERVING_V3_PREPARED_NOT_EXECUTED',
        previous_probe_source=bind(old_source),new_probe_source=bind(destination),
        buffer_guard=bind(ROOT/'assets/c010_c7_readonly_training_state_v1.py'),CPU_guard_result=bind(cpu_path),
        preparation_script=bind(Path(__file__)),v2_result=bind(PREVIOUS/'worker_result_v1.json'),
        changes=list(changes.keys()),original_training_mode_and_loss_math_preserved=True,
        diagnostic_buffer_restore_only_after_graph=True,production_training_unmodified=True,
        new_real_model_calls=0,new_VJPs=0,updates=0,new_quality_scores=0,
        v3_executed=False,automatic_retry=False,execution_ready=False,queue=[]))
    print(json.dumps(dict(status='C7_V3_BUFFER_GUARD_PREPARED_NOT_EXECUTED',
                         previous_model_calls=1,previous_VJPs=1,new_model_calls=0,updates=0)))


if __name__=='__main__':main()
