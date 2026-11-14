"""New adapter tests: tiny fake inputs and harmless owned Windows processes.

No real weights/banks, generated motions, autograd, optimizer or GPU work.
Fixture child modes only wait, write readiness and optionally spawn a sleeper.
"""
from pathlib import Path
import argparse
import copy
from dataclasses import asdict
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import (WindowsJob, Identity, ResourceGuard, bounded_json, file_binding,
    make_token, await_release, supervise_stage, watchdog, output_sizes, python_command)
from utils.c010_es_bound_inputs import checked_bytes, stream_verify, BoundInputs
from utils.c010_es_control_driver import load_protocol, PROTOCOL_SHA256
from assets import c010_es_owned_runtime_v1 as runtime


def fixture_child(a):
    token = await_release(a.token, a.token_sha, 'worker')
    root = Path(token['output_dir'])
    bounded_json(root/'fixture_ready.json', dict(pid=os.getpid(), imports_models=False, model_calls=0))
    if a.fixture_child == 'orphan':
        subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--fixture-sleeper'],
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif a.fixture_child == 'wait':
        time.sleep(30)


def main(a):
    out = a.out.resolve(); out.mkdir(exist_ok=False)
    plan = load_protocol()
    tests = []
    def passed(name, **evidence):
        tests.append(dict(name=name, passed=True, **evidence))
    def rejects(name, fn):
        try:
            fn()
        except (ValueError, OSError) as exc:
            passed(name, rejected=str(exc)); return
        raise AssertionError('Missing rejection: '+name)
    files = [ROOT/'utils/c010_es_owned_process.py', ROOT/'utils/c010_es_bound_inputs.py',
             ROOT/'assets/c010_es_owned_runtime_v1.py', Path(__file__).resolve()]
    for f in files: compile(f.read_text('utf8'), str(f), 'exec')
    for b in plan['source_bindings']: assert file_binding(b['path']) == b
    # Current public entry points must stop before resource probes, directories,
    # process creation, opening any real bank, or constructing an optimizer.
    with (patch.object(runtime, 'WindowsJob', side_effect=AssertionError('Unexpected job')),
          patch.object(subprocess, 'Popen', side_effect=AssertionError('Unexpected process'))):
        rejects('disabled_run_before_outputs_and_processes', lambda: runtime.run(out/'FORBIDDEN_RUN'))
    assert not (out/'FORBIDDEN_RUN').exists()
    passed('disabled_attempt_created_no_directory')
    inp = out/'input_fixture'; (inp/'generation').mkdir(parents=True); (inp/'scoring').mkdir()
    raw = b'{"tiny":"fixture"}'
    p = inp/'generation/tiny.json'; p.write_bytes(raw); b = file_binding(p)
    assert checked_bytes(b, root=inp/'generation', cap=64) == raw
    passed('input_parses_exact_bound_bytes')
    atomic = out/'atomic.json'; bounded_json(atomic, dict(x=1))
    rejects('atomic_JSON_never_overwrites_existing_evidence', lambda: bounded_json(atomic, dict(x=2)))
    assert json.loads(atomic.read_text('utf8')) == {'x':1} and not list(out.glob('*.partial_*'))
    passed('atomic_publication_keeps_complete_content_and_no_partial')
    rejects('role_path_escape_before_read', lambda: checked_bytes(b, root=inp/'scoring', cap=64))
    rejects('input_role_size_cap_before_read', lambda: checked_bytes(b, root=inp/'generation', cap=2))
    p.write_bytes(raw+b' ')
    rejects('appended_content_rejected', lambda: checked_bytes(b, root=inp/'generation', cap=64))
    p.write_bytes(raw[:-1])
    rejects('truncated_content_rejected', lambda: stream_verify(b, check_budget=lambda: None))
    p.write_bytes(raw)
    rejects('bad_digest_rejected', lambda: checked_bytes(dict(b, sha256='0'*64), root=inp/'generation', cap=64))
    rejects('cancel_during_hash_rejected', lambda: stream_verify(b, check_budget=lambda: (_ for _ in ()).throw(ValueError('cancel'))))
    identity = dict(clip='fixture_source', source_speaker_id=1, window_indices=[0,1,2,3], seed=111)
    label = dict(schema='c010_arm_zero_update_labels_v1', origin='prospective_capture', identity=identity,
                 target='not a real motion; label-routing fixture only')
    label_path = inp/'scoring/label.json'; bounded_json(label_path, label)
    row = dict(clip='fixture_source', source_speaker_id=1, speaker_bank_value=0,
        window_indices=[0,1,2,3], noise_seed=111,
        label_bindings_copied_from_manifest=[dict(file_binding(label_path), identity=identity)])
    fixture_plan = dict(data=dict(train=[row], development=[]))
    records = []
    inputs = BoundInputs(fixture_plan, data_root=inp, check_budget=lambda: None, read_receipt=records.append)
    task = SimpleNamespace(kind='update', source_index=0, index=0, recipe='A_attraction', seed=999)
    ledger = SimpleNamespace(active=task, active_calls=3199)
    lazy = inputs.training_labels(row, ledger=ledger)
    rejects('early_training_label_not_read', lazy)
    assert inputs.payload_reads == 0 and not records
    ledger.active_calls = 3200
    assert lazy() == label and inputs.payload_reads == 1
    assert records[0]['pair_seed'] == 999 and records[0]['feature_label_lookup_seed'] == 111
    passed('label_lookup_seed_distinct_from_actual_pair_seed')
    rejects('same_label_callback_no_second_read', lazy)
    lazy = inputs.training_labels(row, ledger=ledger)
    ledger.active = copy.copy(task)
    rejects('label_read_after_active_task_changed_rejected', lazy)
    rejects('unselected_development_label_rejected', lambda: inputs.development_label(identity))
    assert inputs.payload_reads == 1
    # Test only the new verified-bytes condition adapter, not old interfaces.
    import numpy as np
    from utils.c010_arm_opened_bank_adapter import FEATURE_SHAPES
    arrays = {k:np.zeros(shape, dtype=np.int64 if k in ('indices','length') else np.float32)
              for k,shape in FEATURE_SHAPES.items()}
    arrays['indices'][:] = range(4); arrays['length'][:] = 34; arrays['person_id'][...,0] = 1
    feature_path = inp/'generation/feature.npz'
    with feature_path.open('xb') as f: np.savez(f, **arrays)
    row['generation_binding_copied_from_manifest'] = file_binding(feature_path)
    windows, actual = inputs.conditions(row, device='cpu')
    assert len(windows) == 4 and actual == identity
    assert set(windows[0]) == {'audio_emb','person_id','length','add_cond','pe_type'}
    assert inputs.payload_reads == 1  # features do not open another label
    passed('new_condition_adapter_reads_verified_fixture_bytes_without_GT')
    extra = dict(arrays, target=np.zeros(1, dtype=np.float32))
    extra_path = inp/'generation/extra.npz'
    with extra_path.open('xb') as f: np.savez(f, **extra)
    bad_row = dict(row, generation_binding_copied_from_manifest=file_binding(extra_path))
    rejects('GT_member_in_generation_archive_rejected', lambda: inputs.conditions(bad_row, device='cpu'))
    # PID reuse check without touching or killing an unrelated real process.
    class Reused:
        def create_time(self): return 22.
        def is_running(self): return True
    import psutil
    with (patch.object(psutil, 'Process', return_value=Reused()),
          patch.object(Identity, 'observe', return_value=Identity(12345,22))):
        assert Identity(12345,11.).alive() is False
    passed('same_PID_different_creation_time_not_original_process')
    outputs = out/'output_fixture'; outputs.mkdir(); (outputs/'one.txt').write_bytes(b'abc')
    assert output_sizes(outputs) == (3,3)
    passed('owned_output_and_log_size_accounting')
    # Real kernel ownership tests below use ONLY this verifier's wait/write
    # modes. No stage from the disabled training module is launched.
    require_windows = os.name == 'nt'
    assert require_windows, 'This bounded suite requires the actual Windows host'
    process_records = []
    limits = dict(plan['limits'], worker_seconds=5., watchdog_seconds=6., owner_seconds=10.)
    def attempt(name, **overrides):
        root = out/name; root.mkdir()
        token = make_token(root, dict(protocol_sha256='SYNTHETIC_PROCESS_FIXTURE', limits=dict(limits, **overrides)))
        path = root/'owner_token_v1.json'; bounded_json(path, token)
        return root, token, path, file_binding(path)['sha256']
    def command(mode, token_path, token_sha):
        return python_command(Path(__file__), ['--fixture-child',mode,'--token',str(token_path),
                                               '--token-sha',token_sha], venv_root=ROOT/'.venv')
    root,t,path,h = attempt('normal_exit')
    job = WindowsJob(t['job_name']); guard = ResourceGuard(t,job)
    try:
        supervise_stage(command('normal',path,h),'worker',t,path,job,cwd=ROOT,guard=guard)
        assert not job.members()
        receipt = json.loads((root/'worker_owner_receipt_v1.json').read_text('utf8'))
        assert receipt['failure'] is None and receipt['return_code'] == 0
        ready = json.loads((root/'fixture_ready.json').read_text('utf8'))
        assert receipt['child']['pid'] == ready['pid'] and type(receipt['child']['created']) is int
        process_records.append(receipt)
        passed('real_hidden_fixture_bootstrap_job_membership_and_normal_reap')
    finally:
        if job.members(): job.terminate()
        job.close()
    root,t,path,h = attempt('kill_on_close')
    job = WindowsJob(t['job_name']); child = None
    try:
        child = subprocess.Popen(python_command(Path(__file__), ['--fixture-sleeper'],venv_root=ROOT/'.venv'),
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        identity = Identity.observe(child.pid); job.attach(child)
        began = time.monotonic(); job.close(); child.wait(timeout=5)
        elapsed = time.monotonic()-began
        # Windows kill-on-close may report exit0; identity disappearance and
        # immediate termination of a30s sleeper are the lifecycle evidence.
        assert not identity.alive() and elapsed < 5
        passed('real_last_job_handle_close_kills_owned_sleeper', return_code=child.returncode,
               close_to_reap_seconds=elapsed)
    finally:
        if job.handle:
            if job.members(): job.terminate()
            job.close()
        if child is not None and child.poll() is None:
            child.kill(); child.wait(timeout=5)
    class EmptyJob:
        def members(self): return set()
    root,t,path,h = attempt('output_budget',output_bytes=1)
    rejects('output_cap_rejects_before_worker_spawn', lambda: ResourceGuard(t,EmptyJob()).sample())
    root,t,path,h = attempt('deadline_stop',worker_seconds=2.,watchdog_seconds=2.5)
    job = WindowsJob(t['job_name']); guard = ResourceGuard(t,job)
    try:
        rejects('real_owned_fixture_deadline_stops_and_reaps', lambda:
            supervise_stage(command('wait',path,h),'worker',t,path,job,cwd=ROOT,guard=guard))
        assert not job.members()
        process_records.append(json.loads((root/'worker_owner_receipt_v1.json').read_text('utf8')))
    finally:
        if job.members(): job.terminate()
        job.close()
    root,t,path,h = attempt('orphan_stop')
    job = WindowsJob(t['job_name']); guard = ResourceGuard(t,job)
    try:
        rejects('real_orphan_descendant_detected_and_killed_in_same_job', lambda:
            supervise_stage(command('orphan',path,h),'worker',t,path,job,cwd=ROOT,guard=guard))
        end = time.monotonic()+3
        while job.members() and time.monotonic()<end: time.sleep(.05)
        assert not job.members()
        process_records.append(json.loads((root/'worker_owner_receipt_v1.json').read_text('utf8')))
    finally:
        if job.members(): job.terminate()
        job.close()
    # Prove independent watchdog expiry while the owner deliberately does not
    # enforce the worker deadline. Sleeper belongs only to this new test job.
    root,t,path,h = attempt('independent_watchdog',worker_seconds=.5,watchdog_seconds=1.)
    job = WindowsJob(t['job_name']); child = watcher = None
    try:
        child = subprocess.Popen(python_command(Path(__file__), ['--fixture-sleeper'],venv_root=ROOT/'.venv'),
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        owned = Identity.observe(child.pid); job.attach(child)
        watcher = subprocess.Popen(python_command(Path(__file__), ['--fixture-watchdog',
            '--token',str(path),'--token-sha',h],venv_root=ROOT/'.venv'),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        watcher.wait(timeout=8); child.wait(timeout=5)
        result = json.loads((root/'fixture_watchdog_receipt.json').read_text('utf8'))
        assert watcher.returncode == 0 and child.returncode != 0 and not owned.alive() and not job.members()
        assert result['reason'] == 'ABSOLUTE_WATCHDOG_DEADLINE'
        passed('real_independent_watchdog_kills_only_owned_sleeper', reason=result['reason'])
    finally:
        if job.members(): job.terminate()
        for child_process in (child,watcher):
            if child_process is not None and child_process.poll() is None:
                child_process.kill(); child_process.wait(timeout=5)
        job.close()
    # Every child PID observed above must be gone by PID+creation time. Output
    # receipts retain actual attempts including expected interrupted fixtures.
    for receipt in process_records:
        assert not Identity(**receipt['child']).alive()
    passed('all_fixture_children_gone_by_creation_identity')
    import torch
    assert not torch.cuda.is_initialized()
    assert not any(n.split('.')[0] in ('models','trainers','datasets') for n in sys.modules)
    for b in plan['source_bindings']: assert file_binding(b['path']) == b
    bounded_json(out/'offline_review_v1.json', dict(status='OWNED_AND_INPUT_ADAPTER_CHECKS_PASS_EXECUTION_DISABLED',
        passed=len(tests), tests=tests, code_bindings=[file_binding(f) for f in files],
        real_harmless_process_lifecycle_tests=5, real_training_workers=0,
        real_checkpoint_or_bank_content_reads=0, model_calls=0, generated_motion=0,
        autodiff_calls=0, optimizer_instances=0, optimizer_updates=0, CUDA_initialized=False,
        all_fixture_children_closed=True, execution_enabled=False, execution_ready=False,
        actual_training_pipeline_or_quality_evaluated=False, old_tests_rerun=False, queued_actions=[]))
    print(json.dumps(dict(status='OWNED_AND_INPUT_ADAPTER_CHECKS_PASS_EXECUTION_DISABLED',passed=len(tests),
        model_calls=0,optimizer_updates=0,harmless_process_tests=5),indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'logs/c010_es_owned_adapter_20261025')
    p.add_argument('--fixture-child',choices=('normal','wait','orphan'))
    p.add_argument('--fixture-sleeper',action='store_true'); p.add_argument('--fixture-watchdog',action='store_true')
    p.add_argument('--token',type=Path); p.add_argument('--token-sha')
    args = p.parse_args()
    if args.fixture_sleeper: time.sleep(30)
    elif args.fixture_child: fixture_child(args)
    elif args.fixture_watchdog:
        bounded_json(args.token.parent/'fixture_watchdog_receipt.json',watchdog(args.token,args.token_sha))
    else: main(args)
