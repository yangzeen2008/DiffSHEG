"""One bounded CPU source-loader verification; never GPU admission or inference."""
from pathlib import Path
import ast
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e196_inference_source_loader_20261011'
PREVIOUS = ROOT / 'logs/e195_native_cpu_reference_20261011_v2'
NEW = ['assets/development_sampling_inference_source_loader_v1.py',
       'assets/development_sampling_source_bound_cold_backend_v1.py',
       'assets/development_sampling_full_backend_v3.py',
       'assets/probe_development_sampling_inference_loader_v1.py',
       'tests/regression/development_sampling_inference_source_loader_v1_checks.py']
FROZEN = ['assets/development_sampling_full_backend_v1.py',
          'assets/development_sampling_full_backend_v2.py',
          'assets/development_sampling_backend_cleanup_v1.py',
          'assets/development_sampling_live_monitor_v1.py',
          'assets/development_sampling_live_monitor_v2.py',
          'assets/development_sampling_live_monitor_v3.py',
          'assets/development_sampling_job_admission_v1.py',
          'assets/development_sampling_job_admission_v2.py',
          'assets/development_sampling_job_admission_v3.py',
          'assets/development_sampling_full_material_v1.py',
          'assets/development_sampling_full_material_v2.py',
          'assets/probe_development_sampling_source_cost_v7.py',
          'assets/probe_development_sampling_native_reference_v2.py',
          'assets/development_sampling_native_reference_support_v2.py']
DOCS = ['paper-workbench/' + name for name in ('tasks.md', 'claims.md', 'figures.md',
        'experiments.md', 'decisions.md', 'records/README.md', 'DASHBOARD.md')]
TEST_MODULE = 'tests.regression.development_sampling_inference_source_loader_v1_checks'


def helpers():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_native_reference_v2 as prior
    from assets import development_sampling_native_reference_support_v2 as support
    return prior, support


def binding(path):
    return helpers()[0].binding(path)


def load(name):
    return helpers()[1].read_json(OUT / name, max_bytes=4 << 20)


def publish(name, value):
    _, support = helpers()
    raw = (support.canonical(value) + '\n').encode('utf8')
    support.require(len(raw) <= 4 << 20 and support.export_bytes(OUT) + len(raw)
                    + support.SEAL_RESERVE <= support.CAPS['raw_export_bytes'], 'Original export cap')
    with (OUT / name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return binding(OUT / name)


def empty_initializer_source():
    _, support = helpers()
    path = ROOT / 'utils/__init__.py'
    before = support.plain(path)
    row = dict(binding=binding(path), identity=support.identity(before))
    support.require(row['binding']['bytes'] == 0
        and row['binding']['sha256'] == hashlib.sha256(b'').hexdigest()
        and support.identity(support.plain(path)) == row['identity'],
        'The sole empty initializer must retain its original ordinary raw file')
    return row


def check_sources():
    _, support = helpers()
    protocol = load('protocol_v1.json')
    support.recheck_sources(protocol['sources'])
    support.require(empty_initializer_source() == protocol['empty_initializer_source'],
                    'Original empty initializer raw identity')
    support.require(binding(ROOT / '.venv/Scripts/python.exe') == protocol['control_interpreter'],
                    'Same control interpreter raw file')
    return protocol


def check_history():
    _, support = helpers()
    rows = load('preservation_baseline_v1.json')['protected_files']
    for row in rows:
        support.require(binding(ROOT / row['path']) == row, 'Protected raw drift: ' + row['path'])
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows),
                raw_sha256_unchanged=True, scientific_arrays_decoded=False)


def prepare():
    prior, support = helpers()
    support.require(not OUT.exists(), 'Fresh attempt namespace only')
    old_final = PREVIOUS / 'final_receipt_v1.json'
    support.require(binding(old_final)['sha256'] ==
        '63a059513207da2e311307e560a7c14c6b4193dedde1c08f9663bf1ec64502de', 'E195 immutable final receipt')
    final = support.read_json(old_final)
    before = support.read_json(PREVIOUS / 'preservation_baseline_v1.json', max_bytes=4 << 20)
    protected = {row['path']: row for row in before['protected_files'] if row['path'] not in DOCS}
    for row in final['documentation_bindings']:
        support.require(binding(ROOT / row['path']) == row, 'Last sealed documentation raw binding')
        if row['path'] not in DOCS:
            protected[row['path']] = row
    for path in PREVIOUS.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path); protected[row['path']] = row
    # Preserve the actual E195 original source snapshots, not a new recapture.
    old_protocol = support.read_json(PREVIOUS / 'protocol_v1.json')
    support.recheck_sources(old_protocol['sources'])
    for row in old_protocol['sources']:
        protected[row['binding']['path']] = row['binding']
    for row in protected.values():
        support.require(binding(ROOT / row['path']) == row, 'Protected original raw binding')
    from assets import development_sampling_full_material_v2 as material
    model_sources = [row for row in material.trusted_profile()['materials'] if row['role'].startswith('source_')]
    for row in model_sources:
        current = binding(ROOT / row['path'])
        support.require(all(current[key] == row[key] for key in ('path', 'bytes', 'sha256')),
                        'Current trusted inference source raw file')
    paths = sorted(set(NEW + FROZEN + [row['path'] for row in model_sources]))
    sources = support.capture_sources([path for path in paths if path != 'utils/__init__.py'])
    empty_source = empty_initializer_source()
    OUT.mkdir()
    publish('preservation_baseline_v1.json', dict(protected_files=sorted(protected.values(), key=lambda x:x['path']),
        mutable_workbench_before=[binding(ROOT / name) for name in DOCS], formal_thesis_body=final['formal_thesis_body']))
    publish('protocol_v1.json', dict(schema='e196_inference_source_loader_cpu_protocol_v1', sources=sources,
        empty_initializer_source=empty_source, source_binding_count=len(sources)+1,
        model_source_bindings=[{key:row[key] for key in ('path','bytes','sha256')} for row in model_sources],
        control_interpreter=binding(ROOT / '.venv/Scripts/python.exe'), test_module=TEST_MODULE,
        control_timeout_seconds=120, original_caps=support.CAPS, parent_seal_reservation_bytes=support.SEAL_RESERVE,
        control_attempts_allowed=1, inspection_attempts_allowed=1, source_peer_review_required=True,
        actual_gpu_launches=0, model_calls=0, actual_native_job_launches=0, optimizer_updates=0,
        framework_or_abi_closure_claimed=False, training_admission='NO_GO', quality='NOT_EVALUATED'))
    return dict(status='PREPARED_CPU_SOURCE_LOADER_CHECKS', sources=len(sources)+1, protected_files=len(protected))


def controls():
    _, support = helpers()
    protocol = check_sources()
    peer = load('source_peer_review_v1.json')
    support.require(peer['status'] == 'PASS' and not peer['blocking_findings']
        and peer['source_bindings'] == protocol['sources']
        and peer['empty_initializer_source'] == protocol['empty_initializer_source'], 'Exact source peer required')
    publish('controls_consumed_v1.json', dict(attempt=1, repeated=False))
    before = check_history()
    script = """import json,time,unittest
started=time.perf_counter()
suite=unittest.defaultTestLoader.loadTestsFromName(%r)
result=unittest.TextTestRunner(verbosity=2).run(suite)
print(json.dumps(dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
    failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
    elapsed_seconds=time.perf_counter()-started)))
raise SystemExit(0 if result.wasSuccessful() else 1)
""" % TEST_MODULE
    environment = {key:os.environ[key] for key in ('SystemRoot','WINDIR','PATH','TEMP','TMP') if key in os.environ}
    environment.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONUTF8='1', CUDA_VISIBLE_DEVICES='-1')
    command = [str(ROOT / '.venv/Scripts/python.exe'), '-B', '-c', script]
    started = time.perf_counter()
    outcome = dict(status='FAIL', tests=0, failures=0, errors=1, skipped=0)
    try:
        with (OUT/'controls_stdout_v1.txt').open('xb') as stdout, (OUT/'controls_stderr_v1.txt').open('xb') as stderr:
            child = subprocess.run(command, cwd=str(ROOT), env=environment, stdout=stdout, stderr=stderr,
                                   timeout=protocol['control_timeout_seconds'], shell=False, check=False)
        outcome = support.read_json(OUT/'controls_stdout_v1.txt', max_bytes=1 << 20)
        support.require(child.returncode == 0 and outcome['status'] == 'PASS'
            and outcome['tests'] > 0 and outcome['failures'] == outcome['errors'] == outcome['skipped'] == 0,
            'Single fresh control suite must completely PASS')
        check_sources()
    except BaseException as failure:
        outcome.update(status='FAIL', failure_type=type(failure).__name__, failure_message=str(failure)[:2048])
    outcome.update(administrative_control_processes=1, elapsed_outer_seconds=time.perf_counter()-started,
        history_before=before, history_after=check_history(), actual_gpu_launches=0, model_calls=0,
        actual_native_job_launches=0, optimizer_updates=0, scientific_arrays_decoded=False, automatic_task_retries=0)
    publish('control_receipt_v1.json', outcome)
    return outcome


def inspect_source():
    _, support = helpers()
    protocol = check_sources()
    support.require(load('control_receipt_v1.json')['status'] == 'PASS', 'CPU controls first')
    publish('inspection_consumed_v1.json', dict(attempt=1, actual_model_import=False))
    before = check_history()
    from assets import development_sampling_inference_source_loader_v1 as loader
    source_hashes = {row['path']:row['sha256'] for row in protocol['model_source_bindings']}
    session = loader.capture_sources(source_hashes, root=ROOT, check=lambda:None)
    edges = []
    leaf_names = {path[:-3].replace('/', '.') for path in source_hashes if not path.endswith('/__init__.py')}
    for path in sorted(source_hashes):
        if path.endswith('/__init__.py'):
            continue
        tree = ast.parse((ROOT/path).read_bytes(), filename=path)
        for node in ast.walk(tree):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                [node.module or ''] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
            for name in names:
                if name.split('.')[0] in ('models','datasets','utils','trainers'):
                    support.require(name in leaf_names, 'Every static project leaf import is declared')
                    edges.append(dict(source=path, imported=name))
    check_sources()
    value = dict(status='PASS_CURRENT_INFERENCE_RAW_SOURCE_CUSTODY', source_capture=session.receipt(),
        static_project_import_edges=edges, inference_source_files=9, executable_leaf_files=6,
        initializer_files_bound_without_execution=3, raw_source_compile_available=True,
        actual_project_modules_imported=False, framework_or_abi_closure_claimed=False,
        source_gate_connected_to_new_backend=True, fresh_gpu_issuer_implemented=False,
        actual_monitor_connected=False, real_reference_issuer_connected=False,
        actual_gpu_launches=0, model_calls=0, actual_native_job_launches=0, optimizer_updates=0,
        scientific_arrays_decoded=False, checkpoint_deserialized=False, quality='NOT_EVALUATED',
        full_gradient_scientific_completions='0/2', training_admission='NO_GO',
        history_before=before, history_after=check_history(), automatic_task_retries=0, budget_extension=False)
    publish('actual_source_custody_v1.json', value)
    return dict(status=value['status'], files=9, executable_leaves=6, protected_history=value['history_after'])


def main():
    args = sys.argv[1:]
    if not args or args == ['--describe']:
        print(json.dumps(dict(status='DESCRIBE_ONLY_CPU_SOURCE_LOADER', execution_ready=False,
            actual_gpu_launches=0, model_calls=0, scientific_arrays_decoded=False), sort_keys=True)); return 0
    actions = {'--prepare':prepare, '--controls':controls, '--inspect-source':inspect_source}
    if len(args) != 1 or args[0] not in actions:
        return 2
    value = actions[args[0]]()
    print(json.dumps(value, sort_keys=True))
    return 2 if value['status'] == 'FAIL' else 0


if __name__ == '__main__':
    raise SystemExit(main())
