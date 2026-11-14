"""E202 bounded CPU cost diagnosis and unconnected export-size candidate.

Explicit stages freeze -> reviewed CPU controls -> one CPU measurement -> archive.
No CLI launches a native worker, GPU query, model, decoder or training process.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unittest
import io

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e202_material_guard_cost_20261011'
PREVIOUS = ROOT / 'logs/e201_native_model_init_20261011'
PRIOR_FINAL_SHA = 'be18545fb9cfee7340452bc3c21d06bb533364dbdb422441c13473b35066594c'
NEW = [
    'assets/development_sampling_guard_cost_v1.py',
    'assets/development_sampling_material_cost_v1.py',
    'assets/development_sampling_export_size_v1.py',
    'assets/probe_development_sampling_guard_cost_v1.py',
    'tests/regression/development_sampling_export_size_v1_checks.py',
    'tests/regression/development_sampling_material_cost_v1_checks.py',
]
MODULES = ['tests.regression.development_sampling_export_size_v1_checks',
           'tests.regression.development_sampling_material_cost_v1_checks']
DOCS = ['paper-workbench/' + name for name in ('tasks.md', 'claims.md', 'figures.md',
        'experiments.md', 'decisions.md', 'records/README.md', 'DASHBOARD.md')]
RECORD = 'paper-workbench/records/2026-10-11-material-guard-cpu-cost.md'


def modules():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import development_sampling_native_reference_support_v2 as support
    return support


def binding(path):
    support = modules()
    path = Path(path)
    before = support.plain(path)
    ident = support.identity(before)
    hasher = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        support.require(support.identity(os.fstat(stream.fileno())) == ident, 'Original raw file descriptor')
        while True:
            block = stream.read(1 << 20)
            if not block:
                break
            hasher.update(block)
            size += len(block)
        support.require(support.identity(os.fstat(stream.fileno())) == ident, 'Stable raw descriptor')
    support.require(support.identity(support.plain(path)) == ident and size == before.st_size, 'Stable raw file bytes')
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=size, sha256=hasher.hexdigest())


def load(name):
    return modules().read_json(OUT / name, max_bytes=4 << 20)


def capture_source(relative):
    # The frozen E201 cluster contains the deliberately empty utils initializer.
    # The older generic support capture accepts positive files only; keep its
    # source untouched and carry E201's explicit empty-file exception here.
    support = modules()
    path = Path(relative)
    support.require(type(relative) is str and not path.is_absolute()
                    and '..' not in path.parts and path.as_posix() == relative
                    and relative.endswith('.py'), 'Canonical declared Python source')
    full = ROOT / path
    before = support.plain(full)
    ident = support.identity(before)
    support.require(0 <= before.st_size <= 1 << 20
                    and (before.st_size > 0 or relative == 'utils/__init__.py'),
                    'One bounded source or the original fixed empty initializer')
    with full.open('rb') as stream:
        support.require(support.identity(os.fstat(stream.fileno())) == ident, 'Original source descriptor')
        raw = stream.read(before.st_size + 1)
        support.require(support.identity(os.fstat(stream.fileno())) == ident, 'Stable source descriptor')
    support.require(support.identity(support.plain(full)) == ident and len(raw) == before.st_size,
                    'Original source path and complete raw bytes')
    return dict(binding=dict(path=relative, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()), identity=ident)


def publish(name, value):
    support = modules()
    raw = (support.canonical(value) + '\n').encode('utf8')
    support.require(len(raw) <= 4 << 20 and support.export_bytes(OUT) + len(raw) + support.SEAL_RESERVE
                    <= support.CAPS['raw_export_bytes'], 'Bounded exclusive CPU evidence publication')
    with (OUT / name).open('xb') as stream:
        support.require(stream.write(raw) == len(raw), 'Complete evidence publication')
        stream.flush()
        os.fsync(stream.fileno())
    return binding(OUT / name)


def check_sources(protocol):
    support = modules()
    for row in protocol['frozen_probe_sources']:
        support.require(capture_source(row['binding']['path']) == row,
                        'Frozen probe source original identity and raw SHA')
    from assets import development_sampling_cpu_runtime_v1 as runtime
    support.require(runtime.recheck_runtime(protocol['runtime_snapshot']), 'Original eight runtime raw files')
    support.require(binding(PREVIOUS / 'final_receipt_v1.json') == protocol['prior_final_binding'],
                    'Original failed native archive remains unchanged')


def check_history():
    support = modules()
    rows = load('preservation_baseline_v1.json')['protected_files']
    for row in rows:
        support.require(binding(ROOT / row['path']) == row, 'Protected raw history remains unchanged')
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows),
                raw_sha256_unchanged=True, scientific_arrays_decoded=False)


def case_names():
    result = []
    for module in MODULES:
        path = ROOT / (module.replace('.', '/') + '.py')
        tree = ast.parse(path.read_bytes())
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
                   and any(isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)
                           and base.value.id == 'unittest' and base.attr == 'TestCase' for base in node.bases)]
        modules().require(len(classes) == 1, 'One explicit CPU control class per module')
        cls = classes[0]
        names = sorted(node.name for node in cls.body if isinstance(node, ast.FunctionDef)
                       and node.name.startswith('test_'))
        modules().require(4 <= len(names) <= 16, 'Fixed small named CPU control suite')
        result.extend(name + ' (' + module + '.' + cls.name + ')' for name in names)
    modules().require(len(set(result)) == len(result), 'Distinct CPU control case names')
    return result


def prepare():
    support = modules()
    support.require(not OUT.exists(), 'Fresh E202 namespace, never replace original evidence')
    prior = support.read_json(PREVIOUS / 'final_receipt_v1.json', max_bytes=4 << 20)
    prior_binding = binding(PREVIOUS / 'final_receipt_v1.json')
    support.require(prior_binding['sha256'] == PRIOR_FINAL_SHA and prior['archive_complete'] is True
                    and prior['actual_attempt_succeeded'] is False,
                    'Exact E201 failed native archive before CPU diagnosis')
    old = support.read_json(PREVIOUS / 'protocol_v1.json')
    for row in old['sources']:
        support.require(capture_source(row['binding']['path']) == row,
                        'Every original E201 source keeps its original five-field identity and raw bytes')
    protected = {row['path']: row for row in support.read_json(
        PREVIOUS / 'preservation_baseline_v1.json', max_bytes=4 << 20)['protected_files']}
    for path in PREVIOUS.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path)
            protected[row['path']] = row
    for row in old['sources']:
        protected[row['binding']['path']] = row['binding']
    protected['paper-workbench/records/2026-10-11-native-model-init-progress.md'] = binding(
        ROOT / 'paper-workbench/records/2026-10-11-native-model-init-progress.md')
    for row in protected.values():
        support.require(binding(ROOT / row['path']) == row, 'Previous source and complete raw history')
    paths = sorted({row['binding']['path'] for row in old['sources']} | set(NEW))
    sources = [capture_source(path) for path in paths]
    by_path = {row['binding']['path']: row for row in sources}
    support.require(all(by_path[row['binding']['path']] == row for row in old['sources']),
                    'Original source identities cannot be refreshed by same-byte replacement')
    from assets import development_sampling_cpu_runtime_v1 as runtime
    support.require(runtime.capture_runtime(old['runtime_profile']) == old['runtime_snapshot'],
                    'Same complete raw CPU runtime snapshot')
    OUT.mkdir()
    publish('preservation_baseline_v1.json', dict(protected_files=sorted(protected.values(), key=lambda row: row['path']),
        mutable_workbench_before=[binding(ROOT / path) for path in DOCS],
        formal_thesis_body=binding(ROOT / 'article/thesis_draft.md')))
    protocol = dict(schema='e202_cpu_material_guard_cost_protocol_v1',
        frozen_probe_sources=sources, measurement_source_rows=old['sources'],
        runtime_snapshot=old['runtime_snapshot'], prior_final_binding=prior_binding,
        export_directory=PREVIOUS.relative_to(ROOT).as_posix(),
        fixed_component_iterations=64, fixed_paired_export_iterations=64,
        paired_order='ALTERNATING_ORIGINAL_CANDIDATE_THEN_CANDIDATE_ORIGINAL',
        fixed_material_capture_passes=1, fixed_material_recheck_passes=1,
        component_cpu_wall_seconds=60, component_observed_self_rss_bytes=512 << 20,
        cpu_limits_are_cooperative_not_os_enforced=True,
        material_cpu_wall_seconds=60, material_cpu_rss_bytes=512 << 20,
        paired_export_cpu_wall_seconds=60, cpu_timer='PERF_COUNTER_NS_DIAGNOSTICS_ONLY',
        control_cases=case_names(), control_attempts_allowed=1, cpu_measurement_attempts_allowed=1,
        current_export_directory_is_archived_not_original_busy_stage=True,
        self_process_queries_are_not_original_worker_or_owner=True,
        original_native_guard_or_Job_or_STOP_or_entry_measured=False,
        candidate_connected_to_production=False, native_worker_launches=0, gpu_queries=0,
        model_calls=0, optimizer_updates=0, arrays_decoded=False, actual_authority=False,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', full_gradient_scientific_completions='0/2',
        training_admission='NO_GO', default_execution_chain_changed=False,
        original_native_attempt_repeated=False, automatic_retries=0, budget_extension=False)
    publish('protocol_v1.json', protocol)
    return dict(status='FROZEN_CPU_COST_DIAGNOSTIC_NOT_EXECUTED', sources=len(sources),
                protected_files=len(protected), fresh_cpu_cases=len(protocol['control_cases']))


def reviewed_protocol():
    support = modules()
    protocol = load('protocol_v1.json')
    check_sources(protocol)
    peer = load('source_peer_review_v1.json')
    support.require(peer['status'] == 'PASS' and peer['blocking_findings'] == []
                    and peer['protocol_binding'] == binding(OUT / 'protocol_v1.json')
                    and peer['frozen_probe_sources'] == protocol['frozen_probe_sources'],
                    'Exact independent source review before any controls or measurement')
    return protocol


def controls():
    support = modules()
    protocol = reviewed_protocol()
    history = check_history()
    publish('controls_consumed_v1.json', dict(attempt=1, automatic_retries=0,
        protocol_binding=binding(OUT / 'protocol_v1.json')))
    stream = io.StringIO()
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(module) for module in MODULES)
    begin = time.perf_counter_ns()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    raw = stream.getvalue().encode('utf8')
    with (OUT / 'controls_stderr_v1.txt').open('xb') as out:
        support.require(out.write(raw) == len(raw), 'Complete named control log')
        out.flush()
        os.fsync(out.fileno())
    headers = [line.rsplit(' ... ', 1) for line in stream.getvalue().splitlines()
               if line.startswith('test_') and ' ... ' in line]
    exact = len(headers) == len(protocol['control_cases']) and {row[0] for row in headers} == set(
        protocol['control_cases']) and all(row[1] == 'ok' for row in headers)
    value = dict(status='PASS' if result.wasSuccessful() and exact else 'FAIL', tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        expected_cases=protocol['control_cases'], exact_named_headers=exact,
        elapsed_ns=time.perf_counter_ns() - begin, control_attempts=1,
        protocol_binding=binding(OUT / 'protocol_v1.json'), raw_log_binding=binding(OUT / 'controls_stderr_v1.txt'),
        history_before=history, history_after=None, terminal_check_errors=[], model_calls=0, gpu_queries=0,
        native_worker_launches=0, actual_authority=False, optimizer_updates=0)
    for stage, operation in (('terminal_source_check', lambda: check_sources(protocol)),
                             ('terminal_history_check', check_history)):
        try:
            observed = operation()
            if stage == 'terminal_history_check':
                value['history_after'] = observed
        except BaseException as error:
            value['terminal_check_errors'].append(dict(stage=stage, type=type(error).__name__, message=str(error)))
            value['status'] = 'FAIL'
    publish('control_receipt_v1.json', value)
    return value


def measure():
    support = modules()
    protocol = reviewed_protocol()
    controls = load('control_receipt_v1.json')
    support.require(controls['status'] == 'PASS' and controls['tests'] == len(protocol['control_cases'])
                    and controls['failures'] == controls['errors'] == controls['skipped'] == 0
                    and controls['exact_named_headers'] is True
                    and controls['protocol_binding'] == binding(OUT / 'protocol_v1.json')
                    and binding(ROOT / controls['raw_log_binding']['path']) == controls['raw_log_binding'],
                    'All exact fresh CPU controls first')
    history = check_history()
    publish('measurement_consumed_v1.json', dict(attempt=1, automatic_retries=0,
        protocol_binding=binding(OUT / 'protocol_v1.json')))
    from assets import development_sampling_guard_cost_v1 as guard
    from assets import development_sampling_material_cost_v1 as reader
    from assets import development_sampling_full_material_v2 as material
    from assets import development_sampling_export_size_v1 as candidate
    begin = time.perf_counter_ns()
    value = dict(status='FAIL_CPU_COST_DIAGNOSTIC', errors=[], components=None, material_reader=None,
        paired_exports=None, actual_authority=False, candidate_connected_to_production=False,
        original_native_guard_or_Job_or_STOP_or_entry_measured=False,
        original_native_attempt_repeated=False, native_worker_launches=0, gpu_queries=0,
        model_calls=0, arrays_decoded=False, optimizer_updates=0, automatic_retries=0,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', training_admission='NO_GO',
        full_gradient_scientific_completions='0/2', budget_extension=False,
        protocol_binding=binding(OUT / 'protocol_v1.json'), history_before=history)
    try:
        value['components'] = guard.measure_guard_cost(protocol['measurement_source_rows'],
            protocol['runtime_snapshot'], root=ROOT, export_directory=PREVIOUS, iterations=64)
        fixed_start = time.perf_counter_ns()
        paired = []
        for index in range(64):
            support.require(time.perf_counter_ns() - fixed_start < 60 * 1000000000,
                            'Fixed CPU paired export deadline')
            names = ('original', 'candidate') if index % 2 == 0 else ('candidate', 'original')
            row = dict(iteration=index + 1, order=list(names))
            for name in names:
                start = time.perf_counter_ns()
                size = support.export_bytes(PREVIOUS) if name == 'original' else candidate.export_bytes(PREVIOUS)
                row[name] = dict(bytes=size, elapsed_ns=time.perf_counter_ns() - start)
            support.require(row['original']['bytes'] == row['candidate']['bytes'], 'Exact paired current export bytes')
            paired.append(row)
        value['paired_exports'] = dict(pairs=paired, all_bytes_equal=True,
            scope='CURRENT_IMMUTABLE_ARCHIVED_DIRECTORY_NOT_ORIGINAL_LIVE_STAGE',
            iterations=64, candidate_connected_to_production=False)
        value['material_reader'] = reader.profile_material_reader(ROOT, material.trusted_profile(),
                                                                  protocol['runtime_snapshot'])
        support.require(value['material_reader']['original_material_receipt']['raw_read_passes'] == 2,
                        'Exactly one real raw capture and recheck, no decoding')
        value['status'] = 'PASS_CPU_MATERIAL_AND_GUARD_COST_DIAGNOSTICS_ONLY'
    except BaseException as error:
        value['errors'].append(dict(type=type(error).__name__, message=str(error)))
        for attr in ('material_cost_partial_observation', 'guard_cost_partial_receipt'):
            if hasattr(error, attr):
                value[attr] = getattr(error, attr)
    value['elapsed_ns'] = time.perf_counter_ns() - begin
    value['history_after'] = None
    for stage, operation in (('terminal_source_check', lambda: check_sources(protocol)),
                             ('terminal_history_check', check_history)):
        try:
            observed = operation()
            if stage == 'terminal_history_check':
                value['history_after'] = observed
        except BaseException as error:
            value['errors'].append(dict(stage=stage, type=type(error).__name__, message=str(error)))
            value['status'] = 'FAIL_CPU_COST_DIAGNOSTIC'
    publish('cpu_cost_receipt_v1.json', value)
    return dict(status=value['status'], errors=value['errors'], elapsed_ns=value['elapsed_ns'])


def archive():
    support = modules()
    protocol = reviewed_protocol()
    control = load('control_receipt_v1.json')
    actual = load('cpu_cost_receipt_v1.json')
    actual_peer = load('cpu_cost_independent_review_v1.json')
    doc_peer = load('documentation_independent_review_v1.json')
    support.require(actual_peer['status'] == 'PASS' and actual_peer['blocking_findings'] == []
                    and actual_peer['actual_receipt_binding'] == binding(OUT / 'cpu_cost_receipt_v1.json'),
                    'Original saved CPU observations independently reviewed')
    docs = DOCS + [RECORD]
    current_docs = [binding(ROOT / path) for path in docs]
    support.require(doc_peer['status'] == 'PASS' and doc_peer['blocking_findings'] == []
                    and doc_peer['documentation_bindings'] == current_docs
                    and doc_peer['driver_binding'] == binding(Path(__file__)), 'Exact final documents and driver review')
    before = load('preservation_baseline_v1.json')
    support.require(binding(ROOT / 'article/thesis_draft.md') == before['formal_thesis_body'],
                    'Formal thesis body unchanged')
    history = check_history()
    artifacts = [binding(path) for path in sorted(OUT.rglob('*')) if path.is_file() and '__pycache__' not in path.parts]
    value = dict(status='COMPLETE_CPU_COST_DIAGNOSTICS_ARCHIVE', actual_status=actual['status'],
        actual_failure_preserved=actual['status'] != 'PASS_CPU_MATERIAL_AND_GUARD_COST_DIAGNOSTICS_ONLY',
        archive_complete=True, source_peer_review='PASS', cpu_actual_facts_review='PASS', documentation_review='PASS',
        protocol_binding=binding(OUT / 'protocol_v1.json'), frozen_probe_sources=protocol['frozen_probe_sources'],
        artifact_bindings=artifacts, documentation_bindings=current_docs, protected_history_after=history,
        formal_thesis_body=before['formal_thesis_body'], control_tests=control['tests'],
        control_status=control['status'], fresh_control_attempts=1, cpu_measurement_attempts=1,
        prior_final_binding=protocol['prior_final_binding'], original_native_attempt_repeated=False,
        candidate_connected_to_production=False, actual_authority=False, quality='NOT_EVALUATED',
        formal_margin='NOT_SET', optimizer_updates=0, full_gradient_scientific_completions='0/2',
        training_admission='NO_GO', native_worker_launches=0, gpu_queries=0, model_calls=0,
        arrays_decoded=False, automatic_retries=0, budget_extension=False,
        default_execution_chain_changed=False)
    publish('final_receipt_v1.json', value)
    return dict(status=value['status'], actual_status=actual['status'], final_receipt=binding(OUT / 'final_receipt_v1.json'))


if __name__ == '__main__':
    _require = modules().require
    _require(len(sys.argv) == 2 and sys.argv[1] in ('--prepare', '--controls', '--measure', '--archive'),
             'Explicit fixed E202 stage only')
    result = {'--prepare': prepare, '--controls': controls, '--measure': measure, '--archive': archive}[sys.argv[1]]()
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    if result.get('status', '').startswith('FAIL'):
        raise SystemExit(1)
