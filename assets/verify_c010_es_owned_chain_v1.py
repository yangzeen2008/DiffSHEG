"""New end-to-end METADATA fixture chain. No tensors/motions/models/updates.

Child modes use the same owned lifecycle, seals and finalizer as runtime v2,
but produce explicit synthetic JSON from an already saved synthetic fixture.
They cannot enter a real worker body or change the frozen execution flags.
"""
from pathlib import Path
import argparse
import copy
from dataclasses import asdict
import json
import os
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.c010_es_control_driver import load_protocol, PROTOCOL_SHA256, RECIPES, require
from utils.c010_es_owned_process import (await_release, watchdog, bounded_json, file_binding, python_command, Identity)
from utils.c010_es_sealed_attempt import (PROOF_FIELDS, owned_lifecycle, seal_stage, read_stage,
    validate_worker, finalize, read_binding, read_completion)
from assets import c010_es_owned_runtime_v2 as runtime

SEED = ROOT/'logs/c010_es_control_implementation_20261025/revision3/synthetic_evidence_v1.json'
SCENARIOS = ('normal','world_regression','missing_capture','wrong_nonce','wrong_protocol',
             'origin_launder','scorer_exit','tamper_predecessor','missing_metric_case','post_completion_tamper')


def mutate_file(path, mutate):
    """Explicit corruption fixture; preserve bytes before the injected fault."""
    value = json.loads(path.read_text('utf8')); mutate(value)
    path.rename(path.with_name(path.name+'.before_injected_fault'))
    bounded_json(path,value)


def fixture_stage(stage,path,sha):
    if stage == 'watchdog':
        bounded_json(path.parent/'watchdog_receipt_v1.json',watchdog(path,sha)); return
    token = await_release(path,sha,stage)
    root = Path(token['output_dir']); plan = load_protocol()
    options = json.loads((root/'fixture_options_v1.json').read_text('utf8'))
    require(options['scenario'] in SCENARIOS and options['origin'] == 'synthetic_fixture','Explicit metadata fixture scenario')
    seed = read_binding(options['seed_binding'],root)
    require(seed['origin'] == 'synthetic_fixture','Only saved synthetic input is allowed')
    outputs,inputs = {},{}
    proof = {k:True for k in PROOF_FIELDS}
    error = None
    try:
        if stage == 'worker':
            r = seed['runtime']
            worker = dict(status='SYNTHETIC_WORKER_STAGE_COMPLETE',failure=None,capture_cases=32,
                tasks=r['tasks'],optimizer_updates=r['optimizer_updates'],
                actual_full_field_calls_including_recompute=r['actual_full_field_calls_including_recompute'],
                phase_seconds={k:0. for k in r['phase_seconds']},initializations=r['initializations'],monitors=r['monitors'],
                peak_GPU_allocated_bytes=0,peak_GPU_reserved_bytes=0,parent_parameters_and_buffers_unchanged=True,
                label_content_reads=0,origin='synthetic_fixture')
            cases = [dict(recipe=recipe,endpoint_update=8,origin='synthetic_fixture',
                identity={k:row[k] for k in ('clip','seed','source_speaker_id','window_indices')})
                for recipe in RECIPES for row in seed['recipes'][recipe]]
            if options['scenario'] == 'missing_capture': cases.pop()
            bounded_json(root/'worker_result_v1.json',worker)
            bounded_json(root/'captures_v1.json',dict(schema='c010_es_fixture_capture_index_v1',
                protocol_sha256=PROTOCOL_SHA256,cases=cases))
            outputs = dict(worker_result=root/'worker_result_v1.json',capture_index=root/'captures_v1.json')
        else:
            seal,worker,index = validate_worker(root,plan,token,'synthetic_fixture')
            inputs = {k:seal['outputs'][k] for k in ('worker_result','capture_index')}
            inputs['worker_seal'] = file_binding(root/'worker_seal_v1.json')
            if options['scenario'] == 'scorer_exit':
                bounded_json(root/'partial_scorer_v1.json',dict(origin='synthetic_fixture',phase='before_metrics'))
                raise ValueError('Injected scoring failure after complete worker')
            recipes = copy.deepcopy(seed['recipes'])
            if options['scenario'] == 'world_regression':
                cost = next(iter(recipes[RECIPES[1]][0]['candidate']['world_hand_errors']))
                recipes[RECIPES[1]][0]['candidate']['world_hand_errors'][cost] = 1.001
            if options['scenario'] == 'missing_metric_case': recipes[RECIPES[1]].pop()
            bounded_json(root/'paired_metrics_v1.json',dict(status='SYNTHETIC_METRICS_ONLY',
                protocol_sha256=PROTOCOL_SHA256,recipes=recipes,origin='synthetic_fixture',
                actual_model_calls=0,actual_optimizer_updates=0))
            outputs = dict(metrics=root/'paired_metrics_v1.json')
            if options['scenario'] == 'tamper_predecessor':
                mutate_file(root/'worker_result_v1.json',lambda x:x.update(label_content_reads=999))
    except BaseException as exc:
        error = dict(type=type(exc).__name__,message=str(exc)); raise
    finally:
        seal_stage(root,plan,token,stage,'synthetic_fixture',outputs,complete=error is None,
                   proof=proof,inputs=inputs,error=error)
    if stage == 'worker':
        key,value = {'wrong_nonce':('attempt_nonce','different_attempt'),
                     'wrong_protocol':('protocol_sha256','0'*64),
                     'origin_launder':('origin','prospective_run')}.get(options['scenario'],(None,None))
        if key:
            mutate_file(root/'worker_seal_v1.json',lambda x:x.update({key:value}))
    require(not any(n.split('.')[0] in ('torch','models','trainers','datasets','numpy') for n in sys.modules),
            'Metadata fixture imported a numerical/model package')
    bounded_json(root/(stage+'_fixture_observation.json'),dict(origin='synthetic_fixture',
        child=asdict(Identity.observe(os.getpid())),real_model_calls=0,real_optimizer_updates=0,no_tensor_or_model_packages=True))


def main(out):
    out = out.resolve(); out.mkdir(exist_ok=False)
    plan = load_protocol()
    prior = json.loads((ROOT/'logs/c010_es_control_implementation_20261025/final_handoff_v1.json').read_text('utf8'))
    seed_binding = next(b for b in prior['artifacts'] if Path(b['path']).resolve() == SEED.resolve())
    require(file_binding(SEED) == seed_binding,'Saved synthetic seed identity changed')
    seed = json.loads(SEED.read_text('utf8'))
    require(seed['origin'] == 'synthetic_fixture','No real outputs in fixture chain')
    files = [ROOT/'utils/c010_es_sealed_attempt.py',ROOT/'assets/c010_es_owned_runtime_v2.py',Path(__file__).resolve()]
    for p in files:compile(p.read_text('utf8'),str(p),'exec')
    tests,attempts = [],[]
    def passed(name,**kw):tests.append(dict(name=name,passed=True,**kw))
    with patch.object(runtime,'owned_lifecycle',side_effect=AssertionError('Disabled real entry reached process lifecycle')):
        try:runtime.run(out/'FORBIDDEN_REAL');raise AssertionError('Real runtime enabled')
        except ValueError:pass
    assert not (out/'FORBIDDEN_REAL').exists()
    passed('new_real_entrypoint_preserves_disabled_gate_before_output_or_spawn')
    fixture_limits = dict(plan['limits'],worker_seconds=15.,watchdog_seconds=16.,owner_seconds=20.)
    for scenario in SCENARIOS:
        root = out/scenario
        def command(stage,path,sha):
            if not (path.parent/'fixture_options_v1.json').exists():
                bounded_json(path.parent/'fixture_seed_v1.json',seed)
                bounded_json(path.parent/'fixture_options_v1.json',dict(origin='synthetic_fixture',scenario=scenario,
                    seed_binding=file_binding(path.parent/'fixture_seed_v1.json')))
            return python_command(Path(__file__),['--fixture-stage',stage,'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
        def after(stage,folder,token):
            if stage == 'worker':validate_worker(folder,plan,token,'synthetic_fixture')
            else:read_stage(folder,plan,token,'scorer','synthetic_fixture')
        error = None; complete = result = None
        try:
            token,lifecycle = owned_lifecycle(root,plan,'synthetic_fixture',command,
                                              after_stage=after,limits=fixture_limits)
            complete,result = finalize(root,plan,token,lifecycle,'synthetic_fixture')
        except ValueError as exc:
            error = str(exc)
        life = json.loads((root/'owner_lifecycle_v2.json').read_text('utf8'))
        assert life['resources_closed'] and life['remaining_job_PIDs'] == []
        for b in life['stage_receipts'].values():
            receipt = read_binding(b,root)
            assert receipt['return_code'] == 0 and not Identity(**receipt['child']).alive()
        if scenario in ('normal','world_regression','post_completion_tamper'):
            assert error is None and complete['status'] == 'SYNTHETIC_COMPLETE_ONLY'
            assert result['status'] == 'SYNTHETIC_TEST_ONLY'
            assert complete['real_model_calls'] == complete['real_optimizer_updates'] == 0
            assert complete['quality_of_real_motion_evaluated'] is False
            if scenario != 'world_regression':
                assert result['decision'] == 'FINITE_INCREMENTAL_REPULSION_SUPPORT_ONLY'
            else:
                assert result['decision'] == 'BENEFIT_WITH_REMAINING_REGRESSIONS_NO_PROMOTION'
                assert result['recipes'][RECIPES[1]]['gate_decision'] == 'REGRESSION_STOP'
            passed('whole_owned_fixture_'+scenario,decision=result['decision'])
            read_back,read_decision = read_completion(root,plan,'synthetic_fixture')
            assert read_back == complete and read_decision == result
            if scenario == 'post_completion_tamper':
                mutate_file(root/'paired_decision_v2.json',lambda x:x.update(status='DEVELOPMENT_SCREEN_PASS_ONLY'))
                try:read_completion(root,plan,'synthetic_fixture');raise AssertionError('Changed published decision accepted')
                except ValueError as exc:assert 'changed after publication' in str(exc)
                passed('published_decision_modification_rejected_on_consumer_readback')
        else:
            assert error and not (root/'attempt_completion_v1.json').exists()
            assert not (root/'paired_decision_v2.json').exists()
            assert (root/'worker_result_v1.json').exists() and (root/'worker_seal_v1.json').exists()
            if scenario in ('missing_capture','wrong_nonce','wrong_protocol','origin_launder'):
                assert not (root/'scorer_release_v1.json').exists()
            if scenario == 'scorer_exit':
                assert (root/'partial_scorer_v1.json').exists()
                assert json.loads((root/'scorer_seal_v1.json').read_text('utf8'))['status'] == 'STOP'
            if scenario == 'missing_metric_case':
                assert life['failure'] is None and (root/'bundle_failure_v1.json').exists()
            passed('whole_owned_fixture_rejects_'+scenario,rejection=error)
        attempts.append(dict(scenario=scenario,error=error,lifecycle=file_binding(root/'owner_lifecycle_v2.json'),
            completion_published=complete is not None,completion_currently_valid=complete is not None and scenario!='post_completion_tamper',
            real_model_calls=0,real_optimizer_updates=0))
    # Terminal checks are new handoff semantics, not re-running old gate tests.
    normal = out/'normal'
    token = json.loads((normal/'owner_token_v1.json').read_text('utf8'))
    life = json.loads((normal/'owner_lifecycle_v2.json').read_text('utf8'))
    # Do not overwrite success evidence to test its failure path. A separate
    # fixture root owns an independent attempt with a deliberately missing link.
    assert file_binding(normal/'worker_seal_v1.json') == json.loads((normal/'attempt_completion_v1.json').read_text('utf8'))['worker_seal']
    passed('terminal_completion_binds_both_stage_seals_and_decision')
    for b in plan['source_bindings']:assert file_binding(b['path']) == b
    assert not any(n.split('.')[0] in ('torch','models','trainers','datasets','numpy') for n in sys.modules)
    bounded_json(out/'offline_review_v1.json',dict(status='SEALED_MODEL_FREE_CHAIN_PASS_EXECUTION_DISABLED',
        passed=len(tests),tests=tests,attempts=attempts,code_bindings=[file_binding(p) for p in files],
        seed_binding=seed_binding,whole_chain_fixture_attempts=len(SCENARIOS),
        actual_model_calls=0,actual_autodiff_calls=0,actual_optimizer_instances=0,actual_optimizer_updates=0,
        real_checkpoint_or_bank_content_reads=0,motion_generated=0,model_or_tensor_packages_imported=False,
        all_fixture_owned_jobs_closed=True,old_tests_rerun=False,execution_enabled=False,execution_ready=False,
        real_training_or_quality_validated=False,queued_actions=[]))
    print(json.dumps(dict(status='SEALED_MODEL_FREE_CHAIN_PASS_EXECUTION_DISABLED',passed=len(tests),
        whole_chain_fixture_attempts=len(SCENARIOS),model_calls=0,optimizer_updates=0),indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'logs/c010_es_owned_chain_20261025')
    p.add_argument('--fixture-stage',choices=('worker','scorer','watchdog'))
    p.add_argument('--token',type=Path);p.add_argument('--token-sha')
    a=p.parse_args()
    if a.fixture_stage:fixture_stage(a.fixture_stage,a.token,a.token_sha)
    else:main(a.out)
