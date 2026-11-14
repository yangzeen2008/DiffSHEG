"""Future owned ES runtime wiring. The frozen protocol disables all real modes.

--describe reads metadata only. --run/--worker/--scorer fail before data, model
loading or spawning under the current protocol. Generic lifecycle fixtures live
in a separate verifier and do not exercise this training body.
"""
from pathlib import Path
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_control_driver import load_protocol, PROTOCOL, PROTOCOL_SHA256, RECIPES, require
from utils.c010_es_owned_process import (WindowsJob, Identity, ResourceGuard, bounded_json, file_binding,
    make_token, await_release, supervise_stage, watchdog, output_sizes, python_command)
PYTHON = ROOT/'.venv/Scripts/python.exe'


def enabled_plan():
    plan = load_protocol()
    require(plan['execution_ready'] is True and plan['execution_enabled'] is True
            and plan['training_authorized_by_this_spec'] is True,
            'Current no-training protocol is disabled; no worker, input payload or checkpoint access')
    return plan


def source_checks(plan, check):
    from utils.c010_es_bound_inputs import stream_verify
    for b in plan['source_bindings']:
        stream_verify(b, check_budget=check)


def child_guard(token, *, gpu=False):
    job = WindowsJob(token['job_name'], open_existing=True)
    guard = ResourceGuard(token, job)
    last_sample = [float('-inf')]
    def check():
        now = time.monotonic()
        require(now < token['worker_deadline'] and not (Path(token['output_dir'])/'STOP').exists(),
                'Absolute worker deadline or cancellation')
        if now-last_sample[0] >= .25:
            guard.sample('worker_deadline'); last_sample[0] = now
        if gpu:
            import torch
            if torch.cuda.is_initialized():
                require(torch.cuda.max_memory_allocated() <= token['limits']['GPU_allocated_bytes']
                        and torch.cuda.max_memory_reserved() <= token['limits']['GPU_reserved_bytes'], 'GPU allocator cap')
    return job, guard, check


def worker_body(plan, token):
    # Unreachable under the current disabled protocol. Actual future integration
    # must retain the worker handshake before invoking this body.
    import psutil
    from utils.c010_es_bound_inputs import BoundInputs, load_original_parents
    from utils.c010_es_control_driver import Ledger, SuppliedExecutorBackend, _drive
    from utils.c010_es_control_capture import capture_endpoint
    root = Path(token['output_dir'])
    job, guard, check = child_guard(token, gpu=True)
    executor = backend = None
    failure = None
    monitors, initializations, captures, labels = [], {}, [], []
    ledger = None
    peak_alloc = peak_reserved = 0
    parents_ok = False
    events = (root/'actual_fields_v1.jsonl').open('x', encoding='utf8', buffering=1)
    label_events = (root/'label_reads_v1.jsonl').open('x', encoding='utf8', buffering=1)
    def event(row):
        events.write(json.dumps(row, allow_nan=False)+'\n')
    def label_event(row):
        label_events.write(json.dumps(row, allow_nan=False)+'\n'); labels.append(row)
    try:
        check(); source_checks(plan, check)
        require(psutil.virtual_memory().available >= plan['limits']['minimum_available_host_bytes'], 'Startup host available RAM')
        require(psutil.disk_usage(root).free >= plan['limits']['minimum_free_output_disk_bytes'], 'Startup output disk free')
        import torch
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= plan['limits']['minimum_free_GPU_bytes'],
                'Startup original GPU free budget')
        executor = load_original_parents(plan, check_budget=check)
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        from utils.c010_arm_zero_update_pipeline import _tree_hash
        inputs = BoundInputs(plan, check_budget=check, read_receipt=label_event)
        ledger = Ledger(plan, start=token['start'], resource_check=check,
                        cancelled=lambda: (root/'STOP').exists(), write_event=event)
        def snapshot(recipe, step, state, purpose):
            check()
            path = root/(recipe+'_head_'+str(step)+'.pt')
            with path.open('xb') as f: torch.save(state, f)
            if step == 0:
                require(not backend.optimizer.state, 'Initial Adam has no restored moments')
                initializations[recipe] = dict(head_sha256=_tree_hash(dict(state)),
                    parent_model_sha256=model_hash(executor.reference), adam_state_empty=True,
                    zero_last_affine=True, trainable_parameters=sum(p.numel() for p in executor.residual.parameters()),
                    optimizer_instance=token['nonce']+':'+str(id(backend.optimizer)))
            bounded_json(root/(recipe+'_head_'+str(step)+'_receipt.json'), dict(
                recipe=recipe, step=step, purpose=purpose, binding=file_binding(path)))
            check()
        def capture(ex, task, live):
            row = plan['data']['development'][task.source_index]
            # Feature lookup uses exact dev seed; both exported seeds share
            # condition bytes, but identity records retain the actual draw seed.
            selected = dict(row, noise_seed=task.seed)
            features, identity = inputs.conditions(selected, device=ex.device)
            captures.append(capture_endpoint(ex, task, live, features, identity,
                output_dir=root/'captures'/task.recipe/(row['clip']+'_'+str(task.seed)),
                deadline=token['worker_deadline'], cancelled=lambda: (root/'STOP').exists()))
        def monitor(task, values, receipt):
            check()
            if task.kind == 'monitor':
                require(receipt['labels_read_after_both_returns'] is True, 'Observed monitor label ordering')
                monitors.append(dict(recipe=task.recipe, step=task.step, source_index=task.source_index,
                    pair_seed=task.seed, labels_read_after_both_returns=True, **values))
            bounded_json(root/('task_'+str(task.index)+'_readout.json'), dict(
                recipe=task.recipe, kind=task.kind, step=task.step, values=values, receipt=receipt))
        backend = SuppliedExecutorBackend(plan, executor,
            conditions=lambda row: inputs.conditions(row, device=executor.device),
            labels=lambda row: inputs.training_labels(row, ledger=ledger), snapshot=snapshot,
            capture=capture, monitor_record=monitor, deadline=token['worker_deadline'],
            cancelled=lambda: (root/'STOP').exists(), close_owned=lambda failure: None)
        _drive(plan, backend, ledger)
        expected_state = plan['common']['parent']['expected_model_state_sha256_from_archive']
        parents_ok = model_hash(executor.reference) == model_hash(executor.candidate) == expected_state
        require(parents_ok, 'Final E9 parent parameters/buffers changed')
        require(initializations[RECIPES[0]]['head_sha256'] == initializations[RECIPES[1]]['head_sha256'],
                'Shared initial bank head identity mismatch')
        require(len(captures) == 32 and len(monitors) == 20, 'Complete paired captures and monitors')
        bounded_json(root/'captures_v1.json', dict(schema='c010_es_owned_capture_index_v1',
            protocol_sha256=PROTOCOL_SHA256, cases=captures))
    except BaseException as exc:
        failure = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        events.close(); label_events.close()
        if 'torch' in sys.modules:
            torch = sys.modules['torch']
            if torch.cuda.is_initialized():
                peak_alloc, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        # _drive owns backend cleanup once entered; initialization failures need
        # the same cleanup before this process exits and the owner reaps it.
        if backend is not None and backend.field_hooks:
            backend.close(failure)
        if backend is not None: backend.executor = None
        executor = backend = None
        gc.collect()
        phase_seconds = {}
        if ledger is not None:
            for phase, started in ledger.phase_started.items():
                completed = [r['completed_elapsed'] for r in ledger.completed if r['phase'] == phase]
                phase_seconds[phase] = max(0., max(completed, default=started-token['start'])-(started-token['start']))
        bounded_json(root/'worker_result_v1.json', dict(status='GPU_STAGE_COMPLETE' if failure is None else 'GPU_STAGE_STOP',
            failure=failure, tasks=[] if ledger is None else ledger.completed,
            optimizer_updates={} if ledger is None else ledger.update_counts,
            actual_full_field_calls_including_recompute=0 if ledger is None else ledger.total,
            phase_seconds=phase_seconds, initializations=initializations, monitors=monitors,
            peak_GPU_allocated_bytes=peak_alloc, peak_GPU_reserved_bytes=peak_reserved,
            parent_parameters_and_buffers_unchanged=parents_ok, capture_cases=len(captures),
            label_content_reads=len(labels), elapsed_from_original_owner=time.monotonic()-token['start']))
        job.close()


def scorer_body(plan, token):
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_es_control_capture import score_captures
    root = Path(token['output_dir'])
    job, guard, check = child_guard(token)
    try:
        check(); source_checks(plan, check)
        worker = json.loads((root/'worker_result_v1.json').read_text('utf8'))
        require(worker['status'] == 'GPU_STAGE_COMPLETE' and worker['failure'] is None
                and worker['capture_cases'] == 32, 'Only complete GPU stage may enter CPU scoring')
        index = json.loads((root/'captures_v1.json').read_text('utf8'))
        require(index['protocol_sha256'] == PROTOCOL_SHA256 and len(index['cases']) == 32, 'Complete own capture index')
        def read_receipt(row):
            with (root/'CPU_label_reads_v1.jsonl').open('a', encoding='utf8') as f:
                f.write(json.dumps(row)+'\n')
        inputs = BoundInputs(plan, check_budget=check, read_receipt=read_receipt)
        metrics = score_captures(index['cases'], load_labels=inputs.development_label, check_budget=check)
        check()
        bounded_json(root/'paired_metrics_v1.json', dict(protocol_sha256=PROTOCOL_SHA256, recipes=metrics,
            status='METRICS_ONLY_NOT_RUNTIME_OR_QUALITY_ADMISSION', CPU_label_reads=inputs.payload_reads))
    finally:
        job.close()


def run(output):
    plan = enabled_plan()  # BEFORE any output, resources, process, data/model access
    root = Path(output).resolve(); root.mkdir(exist_ok=False)
    # A new enabled protocol is not supplied in this change. The code below is
    # future integration wiring, not an implicit extension of an old permit.
    from utils.c010_es_control_evaluation import evaluate, SCHEMA, DEFINITION
    token_plan = dict(protocol_sha256=PROTOCOL_SHA256, limits=plan['limits'])
    token = make_token(root, token_plan)
    token_path = root/'owner_token_v1.json'; bounded_json(token_path, token)
    token_sha = file_binding(token_path)['sha256']
    job = WindowsJob(token['job_name'])
    watcher = None; failure = None; guard = ResourceGuard(token, job)
    def cmd(stage):
        return python_command(Path(__file__), ['--'+stage, '--token', str(token_path), '--token-sha', token_sha],
                              venv_root=ROOT/'.venv')
    try:
        with (root/'watchdog_stdout.txt').open('x') as out, (root/'watchdog_stderr.txt').open('x') as err:
            watcher = subprocess.Popen(cmd('watchdog'), cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=out, stderr=err, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            def sample(kind='watchdog_deadline'):
                require(watcher.poll() is None, 'Independent watchdog exited before owned stages finished')
                return ResourceGuard.sample(guard, kind)
            guard.sample = sample
            for stage in ('worker', 'scorer'):
                supervise_stage(cmd(stage), stage, token, token_path, job, cwd=ROOT, guard=guard)
            require(not job.members(), 'Owned stages not empty after scoring')
    except BaseException as exc:
        failure = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        if job.members(): job.terminate()
        end = time.monotonic()+10
        while job.members() and time.monotonic() < end: time.sleep(.05)
        remaining = sorted(job.members())
        (root/'OWNER_FINISHED').touch(exist_ok=False)
        if watcher is not None:
            try: watcher.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watcher.kill(); watcher.wait(timeout=5)
                failure = failure or dict(type='WatchdogCleanup', message='Watchdog required forced cleanup')
        job.close()
        bounded_json(root/'owner_cleanup_v1.json', dict(failure=failure, remaining_job_PIDs=remaining,
            resources_closed=not remaining and (watcher is None or watcher.poll() == 0),
            peak_tree_RSS_bytes=guard.peak_RSS, elapsed_from_original_owner=time.monotonic()-token['start']))
    require(failure is None and not remaining and watcher.returncode == 0, 'Owned task/cleanup incomplete')
    require(time.monotonic() < token['worker_deadline'], 'Original worker deadline includes CPU scoring')
    worker = json.loads((root/'worker_result_v1.json').read_text('utf8'))
    metrics = json.loads((root/'paired_metrics_v1.json').read_text('utf8'))
    total, logs = output_sizes(root)
    runtime = dict(evidence_kind='observed', errors=[], resources_closed=True, discarded_smoke_updates=0,
        candidate_full_history_gradient=True, reference_independent=True,
        parent_parameters_and_buffers_unchanged=worker['parent_parameters_and_buffers_unchanged'],
        input_payload_bindings_verified=True, shared_zero_bank_identity_verified=True, owner_tree_identity_verified=True,
        owner_seconds=time.monotonic()-token['start'], worker_seconds=time.monotonic()-token['start'],
        peak_GPU_allocated_bytes=worker['peak_GPU_allocated_bytes'], peak_GPU_reserved_bytes=worker['peak_GPU_reserved_bytes'],
        peak_tree_RSS_bytes=guard.peak_RSS, output_bytes=total, log_bytes=logs,
        phase_seconds=worker['phase_seconds'], tasks=worker['tasks'],
        optimizer_updates=worker['optimizer_updates'], initializations=worker['initializations'], monitors=worker['monitors'],
        actual_full_field_calls_including_recompute=worker['actual_full_field_calls_including_recompute'])
    # Capture once so owner >= worker despite the two values being nearly equal.
    runtime['owner_seconds'] = runtime['worker_seconds'] = time.monotonic()-token['start']
    payload = dict(schema=SCHEMA, protocol_sha256=PROTOCOL_SHA256, origin='prospective_run', precision='float32',
        definition=DEFINITION, parent_checkpoint_sha256=plan['common']['parent']['expected_checkpoint_sha256_from_archive'],
        motion_cache_id=plan['data']['motion_cache_id'], runtime=runtime, recipes=metrics['recipes'])
    result = evaluate(payload, plan)
    require(time.monotonic() < token['owner_deadline'], 'Whole owner deadline including final decision')
    bounded_json(root/'paired_evidence_v1.json', payload)
    bounded_json(root/'paired_decision_v1.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    for name in ('describe', 'run', 'worker', 'scorer', 'watchdog'): g.add_argument('--'+name, action='store_true')
    p.add_argument('--out', type=Path); p.add_argument('--token', type=Path); p.add_argument('--token-sha')
    a = p.parse_args()
    if a.describe:
        plan = load_protocol()
        print(json.dumps(dict(status='OWNED_ADAPTER_IMPLEMENTED_EXECUTION_DISABLED', protocol_sha256=PROTOCOL_SHA256,
            execution_enabled=plan['execution_enabled'], model_calls=0, optimizer_updates=0)))
        return
    plan = enabled_plan()  # also blocks child modes before any payload loading
    if a.run:
        require(a.out is not None, 'Exclusive attempt output required'); run(a.out)
    elif a.watchdog:
        bounded_json(a.token.parent/'watchdog_receipt_v1.json', watchdog(a.token, a.token_sha))
    else:
        require(a.token is not None and a.token_sha is not None, 'Explicit original owner token')
        stage = 'worker' if a.worker else 'scorer'
        token = await_release(a.token, a.token_sha, stage)
        require(token['protocol_sha256'] == PROTOCOL_SHA256, 'Owned token protocol identity')
        (worker_body if a.worker else scorer_body)(plan, token)


if __name__ == '__main__': main()
