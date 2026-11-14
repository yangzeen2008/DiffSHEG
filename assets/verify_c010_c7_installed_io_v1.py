"""C7-only installed Python IO integration; synthetic bytes, no model/owner run.

Three disposable-process policies exercise the new private C7 namespace.
Fixture roots and all rejected/unfinished files remain on disk. This is not
training admission, watchdog certification, array authentication or scoring.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PLAN = ROOT/'logs/c010_C7_source_chain_CPU_20261107_v1/source_chain_blueprint_final_v1.json'
OUT = ROOT/'logs/c010_C7_IO_runtime_CPU_20261107_v1'
ROLES = ('worker', 'physical_scorer', 'decision_consumer')


def binding(path):
    raw = path.read_bytes()
    return dict(path=str(path.resolve()), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def fixture_receipts(reference, root):
    result = []
    for old in reference:
        if old['track'] != 'E9':
            continue
        row = copy.deepcopy(old)
        row.update(track='C7_group', origin='synthetic_IO_fixture_not_motion')
        raw = ('C7 IO FIXTURE ONLY: '+row['case_id']+'\n').encode()
        row['committed_sha256'] = hashlib.sha256(raw).hexdigest()
        row['file'] = dict(path=str(root/'captures'/(row['case_id']+'_C7_group.npz')),
                           bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        result.append((row, raw))
    assert len(result) == 10
    return result


def child(request):
    import psutil
    from assets import c010_c7_runtime_v1 as runtime
    from utils import c010_auxiliary_bundle_prepare_v1 as original
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    namespace, _ = runtime.runtime_namespace(plan)
    root, role = Path(request['root']), request['role']
    checks = []

    def denied(name, action, contains):
        try:
            action()
        except RuntimeError as exc:
            assert contains in str(exc), (name, str(exc))
            checks.append(dict(name=name, status='EXPECTED_REJECTION', reason=str(exc)))
        else:
            raise AssertionError(name+' unexpectedly allowed')

    # Actual calls of the new public/private start gates; no gate is patched.
    denied('public_owner_stays_closed', lambda: runtime.owner_main(None, None), 'NO_NEW_ACTIVATION')
    denied('public_child_stays_closed', runtime.child_main, 'NO_NEW_ACTIVATION')
    denied('private_child_stays_closed', namespace['child_main'], 'NO_ACTIVATION')
    assert not runtime.LIVE_C7_RUNTIME_ENABLED and not namespace['LIVE_OWNED_RUNTIME_ENABLED']

    def fixture_guard(event, args):
        if event == 'import' and str(args[0]).split('.')[0] in ('torch', 'numpy', 'models', 'trainers', 'datasets'):
            raise RuntimeError('IO_FIXTURE_FORBIDS_NUMERICAL_IMPORT')
        if event.startswith(('subprocess.', 'os.system', 'socket.connect', 'socket.getaddrinfo')):
            raise RuntimeError('IO_FIXTURE_FORBIDS_PROCESS_OR_NETWORK')
    sys.addaudithook(fixture_guard)
    current = psutil.Process()
    label = Path(request['label']['path'])
    # Deliberately narrow fixture manifest. The real disabled plan is untouched.
    manifest = dict(execution_enabled=True, output_root=str(root), writer_pid=current.pid,
        protocol_sha256=request['fixture_digest'],
        archived_source_names=plan['io_manifest_template']['archived_source_names'],
        read_only_files=[dict(request['label'], readers=['worker', 'decision_consumer'])],
        read_only_trees=[], generation_gated_files=[str(label)])
    assignment = request['receipts'][0]['case_id']+'_C7_group'
    policy = namespace['RuntimeIO'](root, manifest, role=role,
                                   assigned_metric=assignment if role == 'physical_scorer' else None)
    attestation = dict(owner_pid=request['parent_pid'], owner_create_time=request['parent_created'],
        subject_pid=current.pid, subject_create_time=current.create_time(), role=role,
        protocol_sha256=request['fixture_digest'], nonce=request['fixture_nonce'],
        registration='creator' if role == 'worker' else 'attach',
        existing_inventory_verified_by_owner=True, assigned_metric=assignment)
    if role != 'worker':
        attestation['generation_manifest_binding'] = request['generation_binding']
    policy.install(attestation)
    assert policy.installed

    def write(relative, raw=b'{"origin":"synthetic_IO_fixture_not_quality"}\n'):
        path = root/relative
        with policy.open_bounded(path, 'xb') as stream:
            stream.write(raw)

    for arm in ('A_nine', 'B_four'):
        denied('reject_old_'+arm+'_write', lambda arm=arm: write(arm+'/parent_restoration.json'),
               'Unknown output path')
        assert not (root/arm).exists()

    if role == 'worker':
        assert not policy.generation_unlocked
        denied('label_read_before_C7_commit', label.read_bytes, 'before all30 generation barrier')
        (root/'fixed_risk').mkdir()
        denied('risk_write_before_C7_commit', lambda: write('fixed_risk/rows_014.json'),
               'before generation barrier')
        (root/'captures').mkdir()
        generated = fixture_receipts(request['references'], root)
        for row, raw in generated:
            write('captures/'+Path(row['file']['path']).name, raw)
        rows = [row for row, _ in generated]
        damaged = copy.deepcopy(rows)
        damaged[-1]['file']['sha256'] = '0'*64
        denied('C7_capture_hash_blocks_unlock', lambda: policy.unlock_generation_inputs(damaged),
               'All generated files committed')
        assert not policy.generation_unlocked
        policy.unlock_generation_inputs(rows)
        assert policy.generation_unlocked and label.read_bytes() == b'SYNTHETIC LABEL BYTES ONLY\n'
        checks.append(dict(name='new10_capture_hash_commit_then_label_open', status='PASS'))
        write('fixed_risk/rows_014.json')
        denied('reject_C7_risk_part_015', lambda: write('fixed_risk/rows_015.json'), 'Unknown output path')
        (root/'metrics').mkdir()
        denied('worker_cannot_write_C7_metric', lambda: write('metrics/'+assignment+'.json'), 'Role cannot write')
        denied('sealed_C7_capture_cannot_reopen', lambda: write('captures/'+Path(rows[0]['file']['path']).name),
               'Published/read-only file')
    elif role == 'physical_scorer':
        assert policy.generation_unlocked
        (root/'metrics').mkdir()
        write('metrics/'+assignment+'.json')
        other = request['receipts'][1]['case_id']+'_C7_group'
        denied('scorer_cannot_write_other_C7_case', lambda: write('metrics/'+other+'.json'),
               'One assigned metric packet only')
        denied('scorer_cannot_read_label', label.read_bytes, 'Role cannot read')
        (root/'quality_decision').mkdir()
        denied('scorer_cannot_write_C7_decision', lambda: write('quality_decision/comparisons_C7_vs_A_regressions_000.json'),
               'Role cannot write')
        checks.append(dict(name='assigned_C7_metric_written_after_attach_barrier', status='PASS'))
    else:
        assert policy.generation_unlocked and label.read_bytes() == b'SYNTHETIC LABEL BYTES ONLY\n'
        (root/'quality_decision').mkdir()
        for comparison in ('C7_vs_E9', 'C7_vs_A', 'C7_vs_B'):
            write('quality_decision/comparisons_'+comparison+'_regressions_000.json')
        denied('consumer_rejects_old_AB_comparison',
               lambda: write('quality_decision/comparisons_B_vs_A_regressions_000.json'), 'Unknown output path')
        (root/'metrics').mkdir()
        denied('consumer_cannot_write_C7_metric', lambda: write('metrics/'+assignment+'.json'), 'Role cannot write')
        checks.append(dict(name='three_C7_comparison_paths_written_after_attach_barrier', status='PASS'))

    assert original.ARMS == ('A_nine', 'B_four') and original.TRACKS == ('E9', 'A_nine', 'B_four')
    assert not any(name.split('.')[0] in ('torch', 'numpy', 'models', 'trainers', 'datasets') for name in sys.modules)
    snapshot = policy.snapshot()
    print(json.dumps(dict(schema='c010_C7_installed_IO_fixture_result_v1', role=role,
        origin='synthetic_IO_fixture_not_motion_or_quality', status='PASS', checks=checks,
        installed_IO=True, generation_unlocked=policy.generation_unlocked,
        exact_path_rules=snapshot['exact_path_rules'], expected_denials=snapshot['denied_events'],
        model_calls=0, updates=0, new_generation=0, quality_evaluator_calls=0,
        real_payloads_read=0, real_owner_or_context_started=False,
        watchdog_validated=False, actual_model_state_validated=False,
        execution_ready=False), ensure_ascii=False))


def main():
    import psutil
    OUT.mkdir(exist_ok=False)
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    frozen = [binding(PLAN)] + [binding(Path(row['path'])) for row in plan['runtime_source_bindings']]
    hand = json.loads(Path(plan['reference_handoff_binding']['path']).read_text(encoding='utf-8'))
    label = OUT/'synthetic_label.npz'
    with label.open('xb') as stream:
        stream.write(b'SYNTHETIC LABEL BYTES ONLY\n')
    save(OUT/'scope_v1.json', dict(schema='C7_installed_IO_fixture_scope_v1',
        synthetic_bytes_not_valid_arrays=True, roles=list(ROLES), model_calls=0, updates=0,
        real_owner_or_watchdog=False, quality_scores=False, actual_plan_modified=False,
        per_process_timeout_seconds=25, no_automatic_retry=True, input_bindings=frozen,
        fixture_script=binding(Path(__file__))))
    results = []
    parent = psutil.Process()
    try:
        for role in ROLES:
            root = ROOT/'logs'/('c010_C7_IO_fixture_20261107_v1_'+role)
            root.mkdir(exist_ok=False)
            pairs = fixture_receipts(hand['generation_receipts'], root)
            request = dict(role=role, root=str(root), label=binding(label),
                references=hand['generation_receipts'], receipts=[r for r, _ in pairs],
                parent_pid=parent.pid, parent_created=parent.create_time(), fixture_nonce=secrets.token_hex(24),
                fixture_digest=hashlib.sha256(('C7_IO_FIXTURE_ONLY_'+role).encode()).hexdigest())
            if role != 'worker':
                (root/'captures').mkdir()
                for row, raw in pairs:
                    with Path(row['file']['path']).open('xb') as stream:
                        stream.write(raw)
                save(root/'generation_complete.json', dict(origin='synthetic_IO_fixture_not_motion',
                                                          receipts=request['receipts']))
                request['generation_binding'] = binding(root/'generation_complete.json')
            env = dict(os.environ, C010_TRAINING_NONCE=request['fixture_nonce'], PYTHONDONTWRITEBYTECODE='1')
            run = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(Path(__file__)), '--fixture-child'],
                input=json.dumps(request), capture_output=True, text=True, timeout=25, cwd=ROOT, env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            assert len(run.stdout.encode())+len(run.stderr.encode()) <= 65536, 'Bounded fixture output'
            save(OUT/(role+'_process_v1.json'), dict(returncode=run.returncode,
                stdout=run.stdout, stderr=run.stderr, fixture_root=str(root)))
            assert run.returncode == 0, role+' IO fixture failed; process receipt retained'
            result = json.loads(run.stdout)
            assert result['status'] == 'PASS'
            results.append(result)
        assert all(binding(Path(row['path'])) == row for row in frozen)
        save(OUT/'completion_v1.json', dict(status='C7_INSTALLED_PYTHON_IO_FIXTURES_PASS_NOT_RUNTIME_ADMISSION',
            role_results=results, input_bindings_unchanged=True, fixture_processes_completed=3,
            real_owner_or_watchdog_started=False, training_or_evaluation_activation_created=False,
            model_calls=0, updates=0, new_generation=0, new_quality_scores=0,
            actual_C7_state_or_graph_validated=False, actual_watchdog_validated=False,
            execution_ready=False, queue=[],
            output_bindings=[binding(OUT/(role+'_process_v1.json')) for role in ROLES]))
        print(json.dumps(dict(status='C7_INSTALLED_IO_FIXTURES_PASS', roles=3,
            checks=sum(len(r['checks']) for r in results), model_calls=0, updates=0,
            execution_ready=False)))
    except BaseException as exc:
        save(OUT/'failure_v1.json', dict(status='IO_FIXTURE_STOP_NO_AUTOMATIC_RETRY',
            error_type=type(exc).__name__, error=str(exc), completed_roles=len(results)))
        raise


if __name__ == '__main__':
    if sys.argv[1:] == ['--fixture-child']:
        child(json.loads(sys.stdin.read(1 << 20)))
    else:
        assert not sys.argv[1:]
        main()
