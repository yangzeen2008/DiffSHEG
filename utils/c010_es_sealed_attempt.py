"""Owned two-stage lifecycle and bound, origin-preserving evidence handoff.

Standard library plus existing JSON evaluator only. No model, tensor, input bank
or optimizer imports. Metadata fixtures are never observed runtime evidence.
"""
import copy
import json
from pathlib import Path
import subprocess
import time
import traceback

from utils.c010_es_control_driver import PROTOCOL_SHA256, RECIPES, require
from utils.c010_es_owned_process import (WindowsJob, ResourceGuard, bounded_json, file_binding,
    make_token, supervise_stage, output_sizes)
from utils.c010_es_bound_inputs import checked_bytes
from utils.c010_arm_screen_gate import _parse_json

ORIGINS = ('synthetic_fixture', 'prospective_run')
PROOF_FIELDS = ('candidate_full_history_gradient', 'reference_independent',
    'parent_parameters_and_buffers_unchanged', 'input_payload_bindings_verified',
    'shared_zero_bank_identity_verified')


def _origin(plan, origin):
    require(origin in ORIGINS, 'Explicit sealed evidence origin')
    if origin == 'prospective_run':
        require(plan['execution_enabled'] is True and plan['execution_ready'] is True
                and plan['training_authorized_by_this_spec'] is True,
                'Disabled protocol cannot produce observed attempt evidence')


def read_binding(binding, root):
    return _parse_json(checked_bytes(binding, root=root, cap=8 << 20))


def seal_stage(root, plan, token, stage, origin, outputs, *, complete, proof=None, inputs=None, error=None):
    _origin(plan, origin)
    root = Path(root).resolve(strict=True)
    require(stage in ('worker', 'scorer') and type(complete) is bool, 'Exact stage completion')
    bindings = {}
    for name, path in outputs.items():
        p = Path(path).resolve(strict=True)
        require(p.is_relative_to(root), 'Stage output outside owned attempt')
        bindings[name] = file_binding(p)
    packet = dict(schema='c010_es_stage_seal_v1', origin=origin, protocol_sha256=PROTOCOL_SHA256,
        attempt_nonce=token['nonce'], stage=stage, status='COMPLETE' if complete else 'STOP',
        outputs=bindings, inputs=inputs or {}, proof=proof or {}, error=error,
        counters_kind='simulated' if origin == 'synthetic_fixture' else 'observed',
        real_model_calls=0 if origin == 'synthetic_fixture' or stage == 'scorer' else (proof or {}).get('observed_field_calls',0),
        real_optimizer_updates=0 if origin == 'synthetic_fixture' or stage == 'scorer' else (proof or {}).get('observed_optimizer_updates',0))
    path = root/(stage+'_seal_v1.json')
    bounded_json(path, packet)
    return packet


def read_stage(root, plan, token, stage, origin):
    _origin(plan, origin)
    root = Path(root).resolve(strict=True)
    packet = read_binding(file_binding(root/(stage+'_seal_v1.json')), root)
    require(packet['schema'] == 'c010_es_stage_seal_v1' and packet['stage'] == stage
            and packet['origin'] == origin and packet['protocol_sha256'] == PROTOCOL_SHA256
            and packet['attempt_nonce'] == token['nonce'], 'Stage origin/protocol/attempt identity mismatch')
    require(packet['status'] == 'COMPLETE' and packet['error'] is None, 'Incomplete stage cannot be scored')
    require(packet['counters_kind'] == ('simulated' if origin == 'synthetic_fixture' else 'observed'),
            'Simulated versus observed counter identity mismatch')
    if origin == 'synthetic_fixture':
        require(packet['real_model_calls'] == packet['real_optimizer_updates'] == 0, 'Fixture real counters must stay zero')
    elif stage == 'worker':
        require(packet['real_model_calls'] == 192000 and packet['real_optimizer_updates'] == 16,
                'Complete observed model/update counters required')
    else:
        require(packet['real_model_calls'] == packet['real_optimizer_updates'] == 0, 'CPU scorer cannot train/sample')
    require(set(packet['outputs']) >= ({'worker_result','capture_index'} if stage == 'worker' else {'metrics'}),
            'Required stage outputs missing')
    for b in packet['outputs'].values():
        require(Path(b['path']).resolve(strict=True).is_relative_to(root), 'Output binding escaped attempt')
        require(file_binding(b['path']) == b, 'Sealed output changed after stage completion')
    for b in packet['inputs'].values():
        require(Path(b['path']).resolve(strict=True).is_relative_to(root), 'Input binding escaped attempt')
        require(file_binding(b['path']) == b, 'Sealed predecessor changed after consumption')
    return packet


def validate_worker(root, plan, token, origin):
    packet = read_stage(root, plan, token, 'worker', origin)
    worker = read_binding(packet['outputs']['worker_result'], root)
    expected = 'SYNTHETIC_WORKER_STAGE_COMPLETE' if origin == 'synthetic_fixture' else 'GPU_STAGE_COMPLETE'
    require(worker['status'] == expected and worker['failure'] is None and worker['capture_cases'] == 32,
            'Complete own worker result required')
    require(all(packet['proof'].get(k) is True for k in PROOF_FIELDS), 'Explicit worker invariant receipts required')
    index = read_binding(packet['outputs']['capture_index'], root)
    require(index['schema'] == ('c010_es_fixture_capture_index_v1' if origin == 'synthetic_fixture'
                               else 'c010_es_owned_capture_index_v1')
            and index['protocol_sha256'] == PROTOCOL_SHA256 and len(index['cases']) == 32,
            'Complete origin-specific capture index required')
    expected_keys = {(recipe, row['clip'], seed) for recipe in RECIPES
                     for row in plan['data']['development'] for seed in row['noise_seeds']}
    seen = set()
    for case in index['cases']:
        identity = case['identity']; key = case['recipe'], identity['clip'], identity['seed']
        require(key in expected_keys and key not in seen and type(identity['seed']) is int
                and case['endpoint_update'] == 8 and type(case['endpoint_update']) is int,
                'Unexpected/duplicate/non-endpoint capture')
        seen.add(key)
        source = next(s for s in plan['data']['development'] if s['clip'] == identity['clip'])
        require(identity['source_speaker_id'] == source['source_speaker_id']
                and identity['window_indices'] == source['window_indices'], 'Capture source mismatch')
        if origin == 'synthetic_fixture':
            require(case.get('arrays_binding') is None and case['origin'] == 'synthetic_fixture',
                    'Metadata fixture cannot impersonate a raw motion capture')
        else:
            b = case['arrays_binding']
            require(case['schema'] == 'c010_es_control_endpoint_capture_v1'
                    and case['protocol_sha256'] == PROTOCOL_SHA256 and case['origin'] == 'prospective_capture',
                    'Original new endpoint capture identity')
            require(Path(b['path']).resolve(strict=True).is_relative_to(Path(root).resolve(strict=True))
                    and file_binding(b['path']) == b, 'Own capture array binding mismatch')
    return packet, worker, index


def finalize(root, plan, token, lifecycle, origin, *, clock=time.monotonic):
    """Final success requires a terminal completion receipt, never a loose score file."""
    root = Path(root).resolve(strict=True)
    try:
        _origin(plan, origin)
        require(lifecycle['origin'] == origin and lifecycle['attempt_nonce'] == token['nonce']
                and lifecycle['protocol_sha256'] == PROTOCOL_SHA256 and lifecycle['resources_closed'] is True
                and lifecycle['failure'] is None, 'Complete own lifecycle before evidence finalization')
        require(set(lifecycle['stage_receipts']) == {'worker','scorer'}, 'Both owned stage receipts required')
        for stage,b in lifecycle['stage_receipts'].items():
            receipt = read_binding(b,root)
            release = read_binding(file_binding(root/(stage+'_release_v1.json')),root)
            require(receipt['stage'] == stage and receipt['failure'] is None and receipt['return_code'] == 0
                    and receipt['kernel_job_remaining'] == [] and receipt['child'] == release['child']
                    and release['stage'] == stage and release['nonce'] == token['nonce'] and release['owner'] == token['owner'],
                    'Stage process/cleanup identity mismatch')
        require(clock() < token['worker_deadline'], 'Original worker deadline includes scoring/handoff')
        worker_seal, worker, index = validate_worker(root, plan, token, origin)
        scorer = read_stage(root, plan, token, 'scorer', origin)
        require(scorer['inputs'].get('worker_seal') == file_binding(root/'worker_seal_v1.json'),
                'Scorer consumed a different worker seal')
        for name in ('worker_result','capture_index'):
            require(scorer['inputs'].get(name) == worker_seal['outputs'][name], 'Scorer predecessor binding mismatch')
        metrics = read_binding(scorer['outputs']['metrics'], root)
        require(metrics['protocol_sha256'] == PROTOCOL_SHA256 and metrics['status'] == (
            'SYNTHETIC_METRICS_ONLY' if origin == 'synthetic_fixture' else 'METRICS_ONLY_NOT_RUNTIME_OR_QUALITY_ADMISSION'),
            'Origin-specific metric status required')
        from utils.c010_es_control_evaluation import evaluate, SCHEMA, DEFINITION
        total, logs = output_sizes(root)
        elapsed = clock()-token['start']
        runtime = dict(evidence_kind='synthetic_fixture' if origin == 'synthetic_fixture' else 'observed',
            errors=[], resources_closed=True, discarded_smoke_updates=0,
            **{k:worker_seal['proof'][k] for k in PROOF_FIELDS}, owner_tree_identity_verified=True,
            owner_seconds=elapsed, worker_seconds=lifecycle['completed_elapsed'],
            peak_GPU_allocated_bytes=worker['peak_GPU_allocated_bytes'],
            peak_GPU_reserved_bytes=worker['peak_GPU_reserved_bytes'],
            peak_tree_RSS_bytes=lifecycle['peak_tree_RSS_bytes'], output_bytes=total, log_bytes=logs,
            phase_seconds=worker['phase_seconds'], tasks=worker['tasks'], optimizer_updates=worker['optimizer_updates'],
            initializations=worker['initializations'], monitors=worker['monitors'],
            actual_full_field_calls_including_recompute=worker['actual_full_field_calls_including_recompute'])
        payload = dict(schema=SCHEMA, protocol_sha256=PROTOCOL_SHA256, origin=origin, precision='float32',
            definition=copy.deepcopy(DEFINITION), parent_checkpoint_sha256=plan['common']['parent']['expected_checkpoint_sha256_from_archive'],
            motion_cache_id=plan['data']['motion_cache_id'], runtime=runtime, recipes=metrics['recipes'])
        result = evaluate(payload, plan)
        require(result['decision'] != 'INCOMPLETE_OR_RUNTIME_STOP', 'Final evaluator rejected complete-stage evidence: '+str(result.get('errors')))
        require(origin != 'synthetic_fixture' or result['status'] == 'SYNTHETIC_TEST_ONLY', 'Fixture promotion is forbidden')
        bounded_json(root/'paired_evidence_v2.json', payload)
        bounded_json(root/'paired_decision_v2.json', result)
        require(clock() < token['owner_deadline'], 'Owner deadline includes final report publication')
        total, logs = output_sizes(root)
        require(total <= token['limits']['output_bytes'] and logs <= token['limits']['log_bytes'], 'Final output cap')
        complete = dict(schema='c010_es_attempt_completion_v1', origin=origin, protocol_sha256=PROTOCOL_SHA256,
            attempt_nonce=token['nonce'], status='SYNTHETIC_COMPLETE_ONLY' if origin == 'synthetic_fixture' else 'OWNED_ATTEMPT_COMPLETE',
            worker_seal=file_binding(root/'worker_seal_v1.json'), scorer_seal=file_binding(root/'scorer_seal_v1.json'),
            decision=file_binding(root/'paired_decision_v2.json'), evidence=file_binding(root/'paired_evidence_v2.json'),
            resources_closed=True, real_model_calls=0 if origin == 'synthetic_fixture' else 192000,
            real_optimizer_updates=0 if origin == 'synthetic_fixture' else 16,
            quality_of_real_motion_evaluated=origin == 'prospective_run', queued_actions=[])
        require(total+len(json.dumps(complete,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8'))
                <= token['limits']['output_bytes'], 'No output headroom for terminal receipt')
        bounded_json(root/'attempt_completion_v1.json', complete)
        return complete, result
    except BaseException as exc:
        bounded_json(root/'bundle_failure_v1.json', dict(status='INCOMPLETE_NOT_ELIGIBLE', origin=origin,
            attempt_nonce=token['nonce'], type=type(exc).__name__, message=str(exc),
            partial_decision_is_not_a_completion_receipt=True, queued_actions=[]))
        raise


def read_completion(root,plan,origin):
    """Consumer readback: completion plus unchanged bound outputs, not file presence."""
    _origin(plan,origin)
    root = Path(root).resolve(strict=True)
    require(not (root/'bundle_failure_v1.json').exists(), 'Attempt has a finalization failure marker')
    complete = read_binding(file_binding(root/'attempt_completion_v1.json'),root)
    token = read_binding(file_binding(root/'owner_token_v1.json'),root)
    require(complete['schema'] == 'c010_es_attempt_completion_v1' and complete['origin'] == origin
            and complete['protocol_sha256'] == PROTOCOL_SHA256 and complete['attempt_nonce'] == token['nonce']
            and complete['status'] == ('SYNTHETIC_COMPLETE_ONLY' if origin == 'synthetic_fixture' else 'OWNED_ATTEMPT_COMPLETE')
            and complete['resources_closed'] is True, 'Complete own origin-specific receipt required')
    for name in ('worker_seal','scorer_seal','decision','evidence'):
        b = complete[name]
        require(Path(b['path']).resolve(strict=True).is_relative_to(root) and file_binding(b['path']) == b,
                'Completed artifact changed after publication: '+name)
    validate_worker(root,plan,token,origin)
    read_stage(root,plan,token,'scorer',origin)
    result = read_binding(complete['decision'],root)
    payload = read_binding(complete['evidence'],root)
    require(payload['origin'] == origin and result['evidence_origin'] == origin,
            'Completed decision/evidence origin mismatch')
    if origin == 'synthetic_fixture':
        require(result['status'] == 'SYNTHETIC_TEST_ONLY' and complete['real_model_calls']
                == complete['real_optimizer_updates'] == 0 and complete['quality_of_real_motion_evaluated'] is False,
                'Synthetic completion cannot claim real quality')
    return complete,result


def owned_lifecycle(root, plan, origin, command, *, after_stage, limits=None):
    """Shared owner path for real wiring and explicitly separate fixture commands.

    A real origin is gated before mkdir/spawn. Fixtures use metadata-only
    commands from their dedicated verifier, never the training worker body.
    """
    _origin(plan, origin)
    root = Path(root).resolve(); root.mkdir(exist_ok=False)
    chosen = plan['limits'] if limits is None else limits
    require(origin == 'synthetic_fixture' or chosen == plan['limits'], 'No real budget override')
    token = make_token(root, dict(protocol_sha256=PROTOCOL_SHA256, limits=chosen))
    token_path = root/'owner_token_v1.json'; bounded_json(token_path, token)
    token_sha = file_binding(token_path)['sha256']
    job = WindowsJob(token['job_name']); guard = ResourceGuard(token, job)
    watcher = None; failure = None
    stage_bindings = {}
    try:
        with (root/'watchdog_stdout.txt').open('x') as out, (root/'watchdog_stderr.txt').open('x') as err:
            watcher = subprocess.Popen(command('watchdog',token_path,token_sha), cwd=Path(__file__).resolve().parents[1],
                stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            original_sample = guard.sample
            def sample(kind='watchdog_deadline'):
                require(watcher.poll() is None, 'Watchdog exited before stages completed')
                return original_sample(kind)
            guard.sample = sample
            for stage in ('worker','scorer'):
                supervise_stage(command(stage,token_path,token_sha),stage,token,token_path,job,
                                cwd=Path(__file__).resolve().parents[1],guard=guard)
                receipt_path = root/(stage+'_owner_receipt_v1.json')
                stage_bindings[stage] = file_binding(receipt_path)
                after_stage(stage,root,token)
    except BaseException as exc:
        failure = dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        if job.members(): job.terminate()
        deadline = time.monotonic()+10
        while job.members() and time.monotonic()<deadline: time.sleep(.05)
        remaining = sorted(job.members())
        (root/'OWNER_FINISHED').touch(exist_ok=False)
        if watcher is not None:
            try: watcher.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watcher.kill(); watcher.wait(timeout=5)
                failure = failure or dict(type='WatchdogCleanup',message='Forced watchdog cleanup')
        job.close()
        lifecycle = dict(schema='c010_es_owned_lifecycle_v2', origin=origin, protocol_sha256=PROTOCOL_SHA256,
            attempt_nonce=token['nonce'], failure=failure, remaining_job_PIDs=remaining,
            resources_closed=not remaining and (watcher is None or watcher.poll()==0),
            peak_tree_RSS_bytes=guard.peak_RSS, completed_elapsed=time.monotonic()-token['start'],
            stage_receipts=stage_bindings, queued_actions=[])
        bounded_json(root/'owner_lifecycle_v2.json',lifecycle)
    require(failure is None and lifecycle['resources_closed'], 'Owned lifecycle incomplete')
    return token,lifecycle
