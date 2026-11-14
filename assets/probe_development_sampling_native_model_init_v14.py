"""E223 source-prepared native model-init candidate with activation disabled.

All staging actions refuse before IO. No current native/model protocol is issued;
saved metadata or historical PASS cannot activate this candidate.
"""
from pathlib import Path
import hashlib
import copy
import json
import os
import subprocess
import sys
import time
import ast
import stat

ROOT = Path(__file__).absolute().parents[1]
NATIVE_ACTIVATION_ENABLED = False
NATIVE_PROTOCOL_PRODUCER_READY = False
_CURRENT_READER_CPU_NAMESPACE = 'logs/e225_native_reader_adapters_cpu_r2_20261012'
_CURRENT_READER_SOURCE = 'assets/probe_development_sampling_native_model_init_v14.py'


def require(ok,message):
    """Pure staging/helper guard; no historical protocol can enable activation."""
    if not ok:raise ValueError(message)


OUT = ROOT / 'logs/e225_native_reader_adapters_candidate_r2_20261012'
PREVIOUS = ROOT / 'logs/e207_native_process_roles_20261012'
ORIGINAL = ROOT / 'logs/e200_native_model_init_v2_20261011'
NATIVE_PREVIOUS = ROOT / 'logs/e204_guard_fastpath_model_init_20261012'
REPAIR_PREVIOUS = ROOT / 'logs/e208_debug_model_init_20261012'
CPU_PREVIOUS = ROOT / 'logs/e209_model_init_repair_20261012'
E210_PREVIOUS = ROOT / 'logs/e210_repaired_model_init_20261012'
E211_PREVIOUS = ROOT / 'logs/e211_comspec_model_init_20261012'
INIT_PREVIOUS = ROOT / 'logs/e212_hash_guard_model_init_20261012'
LATEST = ROOT / 'logs/e214_metadata_pair_cpu_20261012'
NEW = [
    'assets/development_sampling_current_native_protocol_v4.py',
    'assets/development_sampling_native_reader_adapter_v2.py',
    'assets/development_sampling_native_model_init_bootstrap_v14.py',
    'assets/development_sampling_native_model_init_parent_v14.py',
    'assets/development_sampling_native_model_init_worker_v14.py',
    'assets/development_sampling_model_init_admission_v14.py',
    'assets/development_sampling_actual_model_monitor_v14.py',
    'assets/development_sampling_native_gpu_target_v14.py',
    'assets/development_sampling_inference_source_loader_v15.py',
    'assets/development_sampling_source_bound_model_init_backend_v14.py',
    'assets/probe_development_sampling_native_model_init_v14.py',
    'assets/development_sampling_model_init_debug_pump_v2.py',
    'assets/development_sampling_native_process_roles_v2.py',
    'assets/development_sampling_worker_singleton_barrier_v1.py',
    'assets/development_sampling_model_init_phase_plan_v1.py',
]

DOCS = ['paper-workbench/' + name for name in ('tasks.md','claims.md','figures.md',
    'experiments.md','decisions.md','records/README.md','DASHBOARD.md')]
TEST_MODULES = ['tests.regression.development_sampling_observed_init_v1_checks']
TEST_CLASSES = dict(zip(TEST_MODULES, ('ObservedInitChecks',)))
TEST_COUNTS = dict(zip(TEST_MODULES, (8,)))
CONTROL_TESTS = 50

def fresh_case_names():
    result = []
    for module in TEST_MODULES:
        tree = ast.parse((ROOT/(module.replace('.', '/')+'.py')).read_bytes())
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
            and any(isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)
                and base.value.id == 'unittest' and base.attr == 'TestCase' for base in node.bases)]
        if len(classes) != 1 or classes[0].name != TEST_CLASSES[module]:
            raise RuntimeError('Exactly one fixed fresh E215 class per module')
        names = sorted(node.name for node in classes[0].body if isinstance(node, ast.FunctionDef)
                       and node.name.startswith('test_'))
        if len(names) != TEST_COUNTS[module]: raise RuntimeError('Exactly eight current CPU methods')
        result.extend(name+' ('+module+'.'+classes[0].name+')' for name in names)
    if len(result) != len(set(result)) or len(result) != 8:
        raise RuntimeError('Exactly eight distinct current CPU names')
    return result


FAILED_CASE = 'test_initializer_ast_preserves_every_other_e9_loading_and_bank_operation (tests.regression.development_sampling_model_init_backend_v1_checks.ModelInitBackendChecks)'
RETAINED_FILES = ['protocol_v1.json','source_peer_review_v1.json','control_receipt_v1.json',
                  'controls_stdout_v1.txt','controls_stderr_v1.txt','controls_consumed_v1.json',
                  'actual_outcome_v1.json','actual_independent_review_v1.json','final_receipt_v1.json']


def helpers():
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    from assets import development_sampling_native_reference_support_v2 as support
    return None, support


def capture_snapshot(path):
    support = helpers()[1]
    path = Path(path).absolute()
    before = support.identity(support.plain(path))
    digest = hashlib.sha256(); count = 0
    with path.open('rb') as stream:
        support.require(support.identity(os.fstat(stream.fileno())) == before, 'Original raw binding handle')
        while True:
            raw = stream.read(1 << 20)
            if not raw: break
            count += len(raw); digest.update(raw)
        support.require(support.identity(os.fstat(stream.fileno())) == before, 'Stable raw binding handle')
    support.require(support.identity(support.plain(path)) == before and count == before['size'],
                    'Stable current raw bytes and inode')
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        name = str(path)
    return dict(binding=dict(path=name, bytes=count, sha256=digest.hexdigest()), identity=before)


def binding(path):
    return capture_snapshot(path)['binding']


def resolve(name):
    path = Path(name)
    return path if path.is_absolute() else ROOT / path


def recheck_snapshots(rows):
    support = helpers()[1]
    support.require(type(rows) is list, 'Explicit original snapshot list')
    for row in rows:
        support.require(type(row) is dict and set(row) == {'binding', 'identity'}
            and type(row['identity']) is dict and set(row['identity']) ==
                {'device', 'inode', 'size', 'mtime_ns', 'ctime_ns'}, 'Exact five-field physical snapshot')
        support.require(capture_snapshot(resolve(row['binding']['path'])) == row,
                        'Protected raw SHA and original five-field identity: ' + row['binding']['path'])


def load(name):
    return helpers()[1].read_json(OUT/name, max_bytes=4 << 20)


def publish(name, value):
    support = helpers()[1]
    from assets import development_sampling_export_size_v2 as export
    raw = (support.canonical(value)+'\n').encode('utf8')
    support.require(len(raw) <= 4 << 20 and export.export_bytes(OUT)+len(raw)+support.SEAL_RESERVE
        <= support.CAPS['raw_export_bytes'], 'Original recursive export cap with declared scoped directory policy')
    with (OUT/name).open('xb') as stream:
        support.require(stream.write(raw) == len(raw), 'Complete exclusive evidence write')
        stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def read_raw(path, maximum):
    from assets import development_sampling_native_model_init_bootstrap_v14 as boot
    return boot.read_raw(path, maximum)


def strict_json(raw):
    from assets import development_sampling_native_model_init_bootstrap_v14 as boot
    return boot.strict_json(raw)


def read_source(row):
    from assets import development_sampling_native_model_init_bootstrap_v14 as boot
    return boot.read_source(row)


def _capture_current_reader_evidence(binding, filename, maximum):
    require(type(binding) is dict and set(binding) == {'path','bytes','sha256'}
        and binding['path'] == _CURRENT_READER_CPU_NAMESPACE+'/'+filename
        and type(binding['bytes']) is int and 0 < binding['bytes'] <= maximum
        and type(binding['sha256']) is str and len(binding['sha256']) == 64
        and all(c in '0123456789abcdef' for c in binding['sha256']),
        'Fixed bounded current reader evidence binding')
    raw, unused = read_raw(ROOT/binding['path'], maximum)
    require(len(raw) == binding['bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256'],
            'Fresh original current reader evidence bytes and SHA')
    return raw


def _verify_current_reader_metadata(bundle, *, reader_role, payloads, bindings):
    if type(reader_role) is not str or reader_role not in ('outer_sources','outer_run'):
        raise ValueError('Closed current reader role for this source')
    from assets import development_sampling_native_reader_adapter_v2 as adapter
    result = adapter.validate_reader_metadata(bundle, reader_role=reader_role,
                                              payloads=payloads, bindings=bindings)
    if not (type(result) is dict and result.get('status') == 'CURRENT_READER_METADATA_VALID_STAGED'
        and result.get('reader_role') == reader_role
        and all(result.get(name) is True for name in
            ('current_reader_proof_valid','source_catalog_verified','current_controls_verified','metadata_only'))
        and all(result.get(name) is False for name in
            ('native_authority_issued','capability_issued','can_launch','current_native_activation',
             'resource_ready','physical_inputs_observed','native_configuration_fresh_verified',
             'native_protocol_producer_ready','current_adapter_controls_cover_complete_native_50',
             'actor_loader_compatible','physical_resource_release_certified'))
        and type(result.get('current_fresh_cases')) is int and result['current_fresh_cases'] == 32
        and type(result.get('retained_cases_counted')) is int and result['retained_cases_counted'] == 0):
        raise ValueError('Positive current reader metadata with no native authority is required')
    return result


def _read_current_reader_metadata(protocol, *, reader_role):
    """Recapture every current proof/source input; never cache registration evidence."""
    if type(reader_role) is not str or reader_role not in ('outer_sources','outer_run'):
        raise ValueError('Closed current reader role before evidence I/O')
    from assets import development_sampling_current_native_protocol_v4 as current
    require(type(protocol) is dict, 'Typed current reader metadata input')
    descriptor = protocol if set(protocol) == {'current_reader_contract','reader_evidence','operational_envelope'} \
        else protocol.get('current_reader_descriptor')
    require(type(descriptor) is dict and set(descriptor) ==
        {'current_reader_contract','reader_evidence','operational_envelope'}, 'Closed current reader descriptor')
    contract, evidence, envelope = (descriptor[k] for k in
        ('current_reader_contract','reader_evidence','operational_envelope'))
    current.metadata._closed(evidence,
        ('protocol_binding','control_receipt_binding','marker_binding','stderr_binding','stdout_binding',
         'source_review_binding'), 'Closed current reader evidence pointers')
    if descriptor is not protocol:
        # A thin proof descriptor cannot replace the original native flat contracts.
        for name in ('schema','sources','source_count','source_count_cap','source_input_byte_cap',
            'runtime_profile','runtime_snapshot','caps','diagnostic_caps','outer_watchdog','model_init',
            'debug_launch_policy','export_observation_policy','phase_contract'):
            current.metadata._same(protocol[name], envelope[name], 'Same flat original reader field '+name)
    captured = {}
    for key, filename, maximum in (
        ('protocol_binding','protocol_v1.json',4 << 20),
        ('control_receipt_binding','control_receipt_v1.json',4 << 20),
        ('marker_binding','controls_consumed_v1.json',128 << 10),
        ('stderr_binding','controls_stderr_v1.txt',128 << 10),
        ('stdout_binding','controls_stdout_v1.txt',128 << 10),
        ('source_review_binding','source_peer_review_v1.json',512 << 10)):
        captured[key] = _capture_current_reader_evidence(evidence[key], filename, maximum)
    cpu_protocol = strict_json(captured['protocol_binding'])
    control = strict_json(captured['control_receipt_binding'])
    require(type(control) is dict and {
        'status','tests','fresh_tests','retained_tests','control_attempts','failures','errors','skipped',
        'protocol_binding','raw_log_binding','raw_stdout_binding','control_marker_binding','source_review_binding',
        'current_contract_sha256','sources','case_facts','exact_named_headers','case_facts_match_named_methods',
        'native_jobs_created','native_process_launches','native_worker_launches','gpu_queries',
        'model_calls','optimizer_updates','issued_live_capabilities','torch_imported','arrays_decoded',
        'checkpoint_read','sealed_outputs_read','physical_inputs_observed','default_execution_changed',
        'actual_authority','can_launch','native_activation_enabled','native_execution_authorized',
        'native_protocol_producer_ready','real_native_completion_verified','actor_loader_compatible',
        'native_configuration_fresh_verified','physical_resource_release_certified'} <= set(control),
        'Original actual control receipt includes all unnormalized evidence fields')
    require(type(control['case_facts']) is dict and control['exact_named_headers'] is True
        and control['case_facts_match_named_methods'] is True and set(control['case_facts']) ==
        {name.split(' ',1)[0] for name in contract['control_contract']['cases']},
        'Original saved case facts match the current source catalog')
    current.metadata._same(cpu_protocol['frozen_probe_sources'], contract['blueprint']['frozen_probe_sources'],
                           'Same selected current reader source snapshots')
    rows = contract['blueprint']['frozen_probe_sources']
    current.metadata._source_rows(rows)
    payloads, bindings = {}, {}
    for row in rows:
        path = row['binding']['path']
        raw = read_source(row)
        require(type(raw) is bytes and len(raw) == row['binding']['bytes']
            and hashlib.sha256(raw).hexdigest() == row['binding']['sha256'], 'Fresh selected reader source bytes')
        payloads[path], bindings[path] = raw, copy.deepcopy(row['binding'])
    for key, expected in (('protocol_binding','protocol_binding'),('raw_log_binding','stderr_binding'),
        ('raw_stdout_binding','stdout_binding'),('control_marker_binding','marker_binding'),
        ('source_review_binding','source_review_binding')):
        current.metadata._same(control[key], evidence[expected], 'Actual control evidence pointer '+key)
    require(all(type(control[k]) is int and control[k] == expected for k, expected in
        (('tests',32),('fresh_tests',32),('retained_tests',0),('control_attempts',1)))
        and all(type(control[k]) is int for k in ('failures','errors','skipped')),
        'Actual typed current counts; retained controls cannot become fresh')
    current.metadata._same(control['current_contract_sha256'], current.canonical_contract_sha256(contract),
                           'Actual control receipt belongs to this current contract')
    current.metadata._same(control['sources'], contract['sources'], 'Actual current native source bindings')
    require(all(type(control[k]) is int and control[k] == 0 for k in
        ('native_jobs_created','native_process_launches','native_worker_launches','gpu_queries',
         'model_calls','optimizer_updates','issued_live_capabilities'))
        and all(control[k] is False for k in
        ('torch_imported','arrays_decoded','checkpoint_read','sealed_outputs_read','physical_inputs_observed',
         'default_execution_changed','actual_authority','can_launch','native_activation_enabled',
         'native_execution_authorized','native_protocol_producer_ready','real_native_completion_verified',
         'actor_loader_compatible','native_configuration_fresh_verified','physical_resource_release_certified')),
        'Actual saved controls retain all zero resource and no authority observations')
    observations = dict(actual_native_jobs=control['native_jobs_created'],
        actual_native_processes=control['native_process_launches'],actual_gpu_queries=control['gpu_queries'],
        model_calls=control['model_calls'],optimizer_updates=control['optimizer_updates'],
        issued_live_capabilities=control['issued_live_capabilities'],arrays_decoded=control['arrays_decoded'],
        torch_imported=control['torch_imported'],checkpoint_payload_read=control['checkpoint_read'],
        sealed_outputs_read=control['sealed_outputs_read'],native_authority=control['actual_authority'],
        can_launch=control['can_launch'])
    receipt = dict(schema=current.RECEIPT_SCHEMA, status=control['status'],
        tests=control['tests'], fresh_tests=control['fresh_tests'], retained_tests=control['retained_tests'],
        failures=control['failures'], errors=control['errors'], skipped=control['skipped'],
        control_attempts=control['control_attempts'], protocol_binding=control['protocol_binding'],
        contract_sha256=control['current_contract_sha256'], sources=copy.deepcopy(control['sources']),
        log_binding=control['raw_log_binding'], stdout_binding=control['raw_stdout_binding'],
        marker_binding=control['control_marker_binding'], source_review_binding=control['source_review_binding'],
        observations=observations)
    require(_CURRENT_READER_SOURCE in bindings, 'Current reader source is explicitly captured')
    bundle = dict(current_contract=contract, control_receipt=receipt,
        marker_raw=captured['marker_binding'], stderr_raw=captured['stderr_binding'],
        stdout_raw=captured['stdout_binding'], protocol_binding=evidence['protocol_binding'],
        stderr_binding=evidence['stderr_binding'], stdout_binding=evidence['stdout_binding'],
        marker_binding=evidence['marker_binding'], source_review_raw=captured['source_review_binding'],
        source_review_binding=evidence['source_review_binding'], operational_envelope=envelope,
        reader_source_binding=copy.deepcopy(bindings[_CURRENT_READER_SOURCE]))
    return _verify_current_reader_metadata(bundle, reader_role=reader_role,
                                           payloads=payloads, bindings=bindings)


def check_sources():
    support = helpers()[1]
    protocol = load('protocol_v1.json')
    for row in protocol['sources']:
        support.require(capture_source(row['binding']['path']) == row, 'Current exact source inode and raw bytes')
    from assets import development_sampling_native_model_init_bootstrap_v14 as boot
    boot.validate_source_rows(protocol['sources'])
    support.require([r['binding']['path'] for r in protocol['sources']] == source_names(),
                    'Derived current native static source inventory, separate from protected history')
    support.require(type(protocol['source_count']) is int and protocol['source_count'] == len(protocol['sources'])
        and protocol['source_count_cap'] == 128 and type(protocol['source_count_cap']) is int
        and protocol['source_input_byte_cap'] == 16 << 20 and type(protocol['source_input_byte_cap']) is int,
        'Bounded derived current source inputs without a historical source count')
    support.require(binding(ROOT/'.venv/Scripts/python.exe') == protocol['control_interpreter'], 'Bound control interpreter')
    recheck_snapshots([protocol['stdlib_shell_source_snapshot']])
    support.require(protocol['closed_shell_environment'] == {'COMSPEC': r'C:\Windows\System32\cmd.exe'},
                    'Original closed explicit shell declaration; native environment remains freshly checked')
    support.require(protocol['tensor_hash_callback_policy'] == dict(full_native_checks_per_callback=1,
        previous_full_native_checks_per_callback=3, original_hash_bytes_and_operations_unchanged=True,
        before_after_operation_callbacks_preserved=True, outer_action_guard_unchanged=True,
        sampled_observations_are_not_identical=True, inner_guard_rows_replaced_by_native_trace=True),
        'Original hash bytes, callbacks, observations and frequency')
    support.require(protocol['schema'] == boot.SCHEMA and protocol['export_observation_policy'] == boot.EXPORT_OBSERVATION_POLICY
        and protocol['phase_contract'] == boot.phase_contract() and protocol['automatic_retries'] == 0
        and type(protocol['automatic_retries']) is int and protocol['budget_extension'] is False,
        'Current source-derived initialization contract without an execution authority claim')
    _read_current_reader_metadata(protocol, reader_role='outer_sources')
    return protocol


def check_original_controls(expected=None):
    """Rejoin immutable saved CPU facts without importing or rerunning old chains."""
    support = helpers()[1]
    def old(name): return support.read_json(ORIGINAL/name, max_bytes=4 << 20)
    protocol, control, peer = (old(name) for name in ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json'))
    support.require(control['status'] == 'PASS' and control['tests'] == 20
        and all(type(control[k]) is int and control[k] == 0 for k in ('failures','errors','skipped',
            'actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and type(control['fresh_tests']) is int and control['fresh_tests'] == 1
        and type(control['retained_tests']) is int and control['retained_tests'] == 19
        and control['original_suite_status'] == 'FAIL' and control['scientific_arrays_decoded'] is False,
        'Saved nineteen passing cases and unique correction preserve the failed original suite')
    support.require(control['sources'] == peer['sources'] == protocol['sources'] and peer['status'] == 'PASS'
        and peer['protocol_binding'] == control['protocol_binding'] == binding(ORIGINAL/'protocol_v1.json'),
        'Saved exact source/control raw association')
    marker = old('controls_consumed_v1.json')
    support.require(marker == dict(attempt=1, automatic_retries=0, protocol_binding=binding(ORIGINAL/'protocol_v1.json'))
        and type(marker['attempt']) is int and type(marker['automatic_retries']) is int
        and control['control_marker_binding'] == binding(ORIGINAL/'controls_consumed_v1.json'),
        'Saved one correction attempt and exact raw marker')
    fresh = old('controls_stdout_v1.txt')
    support.require(fresh['status'] == 'PASS' and type(fresh['tests']) is int and fresh['tests'] == 1
        and all(type(fresh[k]) is int and fresh[k] == 0 for k in ('failures','errors','skipped'))
        and fresh['elapsed_seconds'] == control['elapsed_seconds']
        and control['fresh_stdout_binding'] == binding(ORIGINAL/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding'] == binding(ORIGINAL/'controls_stderr_v1.txt'),
        'Saved unique raw correction output, never rerun')
    headers = [line for line in (ORIGINAL/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
               if line.startswith('test_') and ' ... ' in line]
    case = ('test_original_bound_eval_and_readonly_encoder_are_inherited_with_observed_facts '
        '(tests.regression.development_sampling_model_init_eval_v2_checks.ModelInitEvalCorrectionChecks)')
    support.require(headers == [case+' ... ok'], 'Saved exact one corrected CPU case')
    failed = control['retained_control_evidence']
    support.require(failed == protocol['retained_control_evidence'], 'Saved raw failed-suite association')
    failed_out = ROOT/'logs/e200_native_model_init_20261011'
    support.require(type(failed['case_count']) is int and failed['case_count'] == 19
        and failed['failed_case'] == FAILED_CASE and len(failed['artifact_bindings']) == 6,
        'Original nineteen-case failed-suite declaration')
    for row in failed['artifact_bindings']:
        support.require(binding(ROOT/row['path']) == row, 'Original failed-suite raw artifact binding')
    failed_protocol, failed_control, failed_peer, failed_stdout, failed_marker = (
        support.read_json(failed_out/name, max_bytes=4 << 20) for name in
        ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json',
         'controls_stdout_v1.txt','controls_consumed_v1.json'))
    support.require(failed_control['status'] == failed_stdout['status'] == 'FAIL'
        and failed_control['tests'] == failed_stdout['tests'] == 20
        and failed_control['failures'] == failed_stdout['failures'] == 1
        and failed_control['errors'] == failed_control['skipped'] == failed_stdout['errors'] == failed_stdout['skipped'] == 0
        and failed_control['actual_native_jobs'] == failed_control['actual_gpu_launches'] == 0
        and failed_control['sources'] == failed_peer['sources'] == failed_protocol['sources']
        and failed_peer['status'] == 'PASS'
        and failed_peer['protocol_binding'] == failed_control['protocol_binding'] == binding(failed_out/'protocol_v1.json'),
        'Original failed CPU suite retains zero native/GPU launches and exact source association')
    support.require(failed_marker == dict(attempt=1, automatic_retries=0, protocol_binding=binding(failed_out/'protocol_v1.json'))
        and type(failed_marker['attempt']) is int and type(failed_marker['automatic_retries']) is int
        and failed_control['control_marker_binding'] == binding(failed_out/'controls_consumed_v1.json')
        and not (failed_out/'native_parent_attempt_consumed_v1.json').exists(),
        'Original failed suite never admitted native work')
    failed_headers = [line for line in (failed_out/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
                      if line.startswith('test_') and ' ... ' in line]
    support.require(len(failed_headers) == len(set(failed_headers)) == 20
        and failed_headers.count(FAILED_CASE+' ... FAIL') == 1
        and sum(line.endswith(' ... ok') for line in failed_headers) == 19,
        'Original nineteen passing cases and the unique original failed case')
    for saved_protocol in (protocol, failed_protocol):
        for row in saved_protocol['sources']:
            support.require(capture_source(row['binding']['path']) == row, 'Unchanged original control source raw/inode')
    actual, final = old('actual_outcome_v1.json'), old('final_receipt_v1.json')
    support.require(actual['status'] == 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and actual['automatic_retries'] == 0 and actual['budget_extension'] is False
        and final['status'] == 'COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE'
        and final['actual_attempt_succeeded'] is False and final['actual_failure_preserved'] is True
        and final['native_outcome_binding'] == binding(ORIGINAL/'actual_outcome_v1.json')
        and final['retained_control_evidence'] == failed
        and binding(ORIGINAL/'final_receipt_v1.json')['sha256'] ==
            '8432b17ae0842c44fc100d4de1ac044296b0742813dc5acca2d43f3942909f60',
        'Original actual FAIL and immutable final archive grant no new authority')
    for row in final['artifact_bindings']:
        support.require(binding(ROOT/row['path']) == row, 'Saved raw artifact drift')
    evidence = dict(case_count=20, fresh_case=case, original_suite_status='FAIL',
        original_failure_evidence=failed, artifact_bindings=[binding(ORIGINAL/name) for name in RETAINED_FILES])
    if expected is not None: support.require(evidence == expected, 'Exact saved CPU evidence')
    return evidence


def check_e209_controls(expected=None):
    """Rejoin original twenty and E209 twelve saved cases; never rerun either."""
    support = helpers()[1]
    original = check_original_controls()
    def saved(name): return support.read_json(CPU_PREVIOUS/name, max_bytes=4 << 20)
    protocol, control, peer, final = (saved(name) for name in
        ('protocol_v1.json', 'control_receipt_v1.json', 'source_peer_review_v1.json', 'final_receipt_v1.json'))
    protocol_binding = binding(CPU_PREVIOUS/'protocol_v1.json')
    marker_binding = binding(CPU_PREVIOUS/'controls_consumed_v1.json')
    support.require(binding(CPU_PREVIOUS/'final_receipt_v1.json') == dict(
        path='logs/e209_model_init_repair_20261012/final_receipt_v1.json', bytes=126043,
        sha256='1587753783353cb275a6f4efab0a77cabdf8d4dab8c0672f7251b5277ca0a9c9'),
        'Exact independently archived E209 CPU repair final')
    support.require(protocol['execution_scope'] == 'CPU_REPAIR_ONLY'
        and protocol['native_execution_authorized'] is False
        and protocol['control_tests'] == 32 and protocol['fresh_control_tests'] == 12
        and protocol['retained_control_tests'] == 20 and protocol['retained_control_evidence'] == original
        and len(protocol['fresh_control_cases']) == len(set(protocol['fresh_control_cases'])) == 12,
        'Original E209 CPU-only 12 plus saved 20 contract')
    support.require(control['status'] == peer['status'] == 'PASS' and not peer['blocking_findings']
        and control['tests'] == 32 and control['fresh_tests'] == 12 and control['retained_tests'] == 20
        and control['original_suite_status'] == 'FAIL' and control['retained_control_evidence'] == original
        and all(type(control[k]) is int and control[k] == 0 for k in ('failures','errors','skipped',
            'actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and control['sources'] == peer['sources'] == protocol['sources']
        and control['protocol_binding'] == peer['protocol_binding'] == protocol_binding
        and control['control_marker_binding'] == marker_binding,
        'Exact immutable E209 control/source association and historical FAIL retained')
    support.require(saved('controls_consumed_v1.json') == dict(attempt=1,automatic_retries=0,
        protocol_binding=protocol_binding) and not (CPU_PREVIOUS/'native_parent_attempt_consumed_v1.json').exists(),
        'E209 consumed only one ordinary CPU control run')
    raw = saved('controls_stdout_v1.txt')
    support.require(raw['status'] == 'PASS' and raw['tests'] == 12
        and all(type(raw[k]) is int and raw[k] == 0 for k in ('failures','errors','skipped'))
        and control['fresh_stdout_binding'] == binding(CPU_PREVIOUS/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding'] == binding(CPU_PREVIOUS/'controls_stderr_v1.txt'),
        'Saved twelve raw complete control results')
    lines = (CPU_PREVIOUS/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
    headers = [line for line in lines if line.startswith('test_')]
    support.require(sorted(headers) == sorted(name+' ... ok' for name in protocol['fresh_control_cases'])
        and len(headers) == len(set(headers)) == 12
        and len([line for line in lines if line.startswith('Ran 12 tests in ')]) == 1
        and [line for line in lines if line][-1] == 'OK', 'Saved exact twelve unique headers and final OK')
    support.require(final['status'] == 'PASS_CPU_MODEL_INIT_REPAIRS_AND_DOCUMENTATION_ARCHIVED'
        and final['archive_complete'] is True and final['native_attempt_consumed'] is False
        and final['actual_native_jobs'] == final['actual_gpu_launches'] == final['actual_torch_imports'] == 0
        and final['source_snapshots'] == protocol['sources']
        and final['control_receipt_binding'] == binding(CPU_PREVIOUS/'control_receipt_v1.json'),
        'E209 final is CPU evidence only and binds this control')
    recheck_snapshots(final['source_snapshots'])
    recheck_snapshots(final['artifact_snapshots'])
    evidence = dict(case_count=32, original_suite_status='FAIL', original_twenty_evidence=original,
        e209_fresh_case_count=12, e209_fresh_cases=protocol['fresh_control_cases'],
        e209_protocol_binding=protocol_binding, e209_final_binding=binding(CPU_PREVIOUS/'final_receipt_v1.json'),
        e209_artifact_snapshots=final['artifact_snapshots'])
    if expected is not None: support.require(evidence == expected, 'Exact saved thirty-two CPU evidence')
    return evidence


def check_e210_controls(expected=None):
    """Join E210 one saved CPU case to E209 thirty-two; never rerun history."""
    support = helpers()[1]
    prior = check_e209_controls()
    def saved(name): return support.read_json(E210_PREVIOUS/name, max_bytes=4 << 20)
    protocol, control, peer, final = (saved(name) for name in
        ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json','final_receipt_v1.json'))
    protocol_binding = binding(E210_PREVIOUS/'protocol_v1.json')
    support.require(binding(E210_PREVIOUS/'final_receipt_v1.json') == dict(
        path='logs/e210_repaired_model_init_20261012/final_receipt_v1.json', bytes=45271,
        sha256='750eedcd8d219d370ac97fa792addb0c4221324a6fdd5e1486d534cdd55c24b8'), 'Exact E210 final raw archive')
    support.require(control['status'] == peer['status'] == 'PASS' and not peer['blocking_findings']
        and control['tests'] == protocol['control_tests'] == 33
        and control['fresh_tests'] == protocol['fresh_control_tests'] == 1
        and control['retained_tests'] == protocol['retained_control_tests'] == 32
        and control['original_suite_status'] == 'FAIL'
        and control['retained_control_evidence'] == protocol['retained_control_evidence'] == prior
        and all(type(control[k]) is int and control[k] == 0 for k in ('failures','errors','skipped',
            'actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and control['sources'] == peer['sources'] == protocol['sources'] == final['source_snapshot']
        and control['protocol_binding'] == peer['protocol_binding'] == final['protocol_binding'] == protocol_binding,
        'Saved E210 one plus thirty-two controls and source/protocol association')
    support.require(saved('controls_consumed_v1.json') == dict(attempt=1, automatic_retries=0,
        protocol_binding=protocol_binding)
        and control['control_marker_binding'] == binding(E210_PREVIOUS/'controls_consumed_v1.json'),
        'Original one CPU control marker')
    raw = saved('controls_stdout_v1.txt')
    support.require(raw['status'] == 'PASS' and type(raw['tests']) is int and raw['tests'] == 1
        and all(type(raw[k]) is int and raw[k] == 0 for k in ('failures','errors','skipped'))
        and raw['elapsed_seconds'] == control['elapsed_seconds']
        and control['fresh_stdout_binding'] == binding(E210_PREVIOUS/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding'] == binding(E210_PREVIOUS/'controls_stderr_v1.txt'), 'Saved unique fresh raw CPU output')
    lines = (E210_PREVIOUS/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
    headers = [line for line in lines if line.startswith('test_')]
    support.require(len(protocol['fresh_control_cases']) == 1
        and headers == [protocol['fresh_control_cases'][0]+' ... ok']
        and len([line for line in lines if line.startswith('Ran 1 test in ')]) == 1
        and [line for line in lines if line][-1] == 'OK', 'Exact saved unique test header and unittest terminal')
    actual = saved('actual_outcome_v1.json')
    support.require(actual['status'] == 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and final['status'] == 'COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE'
        and final['actual_failure_preserved'] is True and final['actual_attempt_succeeded'] is False
        and final['native_outcome_binding'] == binding(E210_PREVIOUS/'actual_outcome_v1.json')
        and actual['automatic_retries'] == 0 and actual['budget_extension'] is False,
        'Saved E210 actual FAIL remains distinct from its passing CPU case')
    recheck_snapshots(final['source_snapshot'])
    for row in final['artifact_bindings']:
        support.require(binding(resolve(row['path'])) == row, 'Original E210 immutable artifact bytes')
    evidence = dict(case_count=33, original_suite_status='FAIL', original_thirty_two_evidence=prior,
        e210_fresh_case_count=1, e210_fresh_cases=protocol['fresh_control_cases'],
        e210_protocol_binding=protocol_binding, e210_final_binding=binding(E210_PREVIOUS/'final_receipt_v1.json'),
        e210_artifact_bindings=final['artifact_bindings'])
    if expected is not None: support.require(evidence == expected, 'Exact saved thirty-three control evidence')
    return evidence


def check_e211_controls(expected=None):
    """Join E211 three saved CPU cases to thirty-three; never rerun history."""
    support = helpers()[1]
    prior = check_e210_controls()
    def saved(name): return support.read_json(E211_PREVIOUS/name, max_bytes=4 << 20)
    protocol, control, peer, final = (saved(name) for name in
        ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json','final_receipt_v1.json'))
    protocol_binding = binding(E211_PREVIOUS/'protocol_v1.json')
    support.require(binding(E211_PREVIOUS/'final_receipt_v1.json') == dict(
        path='logs/e211_comspec_model_init_20261012/final_receipt_v1.json', bytes=25278,
        sha256='5ec1ba889c710a6501a385b9c75f241aaa37e5a1718ff1e9739c80aac90e0d8e'), 'Exact E211 final raw archive')
    support.require(control['status'] == peer['status'] == 'PASS' and not peer['blocking_findings']
        and control['tests'] == protocol['control_tests'] == 36
        and control['fresh_tests'] == protocol['fresh_control_tests'] == 3
        and control['retained_tests'] == protocol['retained_control_tests'] == 33
        and control['original_suite_status'] == 'FAIL'
        and control['retained_control_evidence'] == protocol['retained_control_evidence'] == prior
        and all(type(control[k]) is int and control[k] == 0 for k in ('failures','errors','skipped',
            'actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and control['sources'] == peer['sources'] == protocol['sources'] == final['source_snapshot']
        and control['protocol_binding'] == peer['protocol_binding'] == final['protocol_binding'] == protocol_binding,
        'Saved E211 three plus thirty-three controls and source/protocol association')
    support.require(saved('controls_consumed_v1.json') == dict(attempt=1, automatic_retries=0,
        protocol_binding=protocol_binding)
        and control['control_marker_binding'] == binding(E211_PREVIOUS/'controls_consumed_v1.json'), 'Original one CPU control marker')
    raw = saved('controls_stdout_v1.txt')
    support.require(raw['status'] == 'PASS' and type(raw['tests']) is int and raw['tests'] == 3
        and all(type(raw[k]) is int and raw[k] == 0 for k in ('failures','errors','skipped'))
        and raw['elapsed_seconds'] == control['elapsed_seconds']
        and control['fresh_stdout_binding'] == binding(E211_PREVIOUS/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding'] == binding(E211_PREVIOUS/'controls_stderr_v1.txt'), 'Saved three-case fresh raw CPU output')
    lines = (E211_PREVIOUS/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
    headers = [line for line in lines if line.startswith('test_')]
    support.require(len(protocol['fresh_control_cases']) == 3
        and sorted(headers) == sorted(case+' ... ok' for case in protocol['fresh_control_cases'])
        and len(headers) == 3 and len(set(headers)) == 3
        and len([line for line in lines if line.startswith('Ran 3 tests in ')]) == 1
        and [line for line in lines if line][-1] == 'OK', 'Exact saved three test headers and unittest terminal')
    actual = saved('actual_outcome_v1.json')
    support.require(actual['status'] == 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and final['status'] == 'COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE'
        and final['actual_failure_preserved'] is True and final['actual_attempt_succeeded'] is False
        and final['native_outcome_binding'] == binding(E211_PREVIOUS/'actual_outcome_v1.json')
        and actual['automatic_retries'] == 0 and actual['budget_extension'] is False,
        'Saved E211 deadline FAIL remains distinct from its passing CPU cases')
    recheck_snapshots(final['source_snapshot'])
    for row in final['artifact_bindings']:
        support.require(binding(resolve(row['path'])) == row, 'Original E211 immutable artifact bytes')
    evidence = dict(case_count=36, original_suite_status='FAIL', original_thirty_three_evidence=prior,
        e211_fresh_case_count=3, e211_fresh_cases=protocol['fresh_control_cases'],
        e211_protocol_binding=protocol_binding, e211_final_binding=binding(E211_PREVIOUS/'final_receipt_v1.json'),
        e211_artifact_bindings=final['artifact_bindings'])
    if expected is not None: support.require(evidence == expected, 'Exact saved thirty-six control evidence')
    return evidence


def check_retained_controls(expected=None):
    """Rejoin all saved E212 42 controls, including original FAIL; never rerun."""
    support=helpers()[1]; prior=check_e211_controls()
    def saved(name): return support.read_json(INIT_PREVIOUS/name,max_bytes=4 << 20)
    protocol,control,peer,final=(saved(n) for n in
        ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json','final_receipt_v1.json'))
    pb=binding(INIT_PREVIOUS/'protocol_v1.json')
    support.require(binding(INIT_PREVIOUS/'final_receipt_v1.json')==dict(
        path='logs/e212_hash_guard_model_init_20261012/final_receipt_v1.json',bytes=25003,
        sha256='ad3dfa202b3fc3dbf94db9224c12cffbccca22e9a2ddc04bf30b8ac280b1f205'),'Immutable E212 FAIL final')
    support.require(control['status']==peer['status']=='PASS' and not peer['blocking_findings']
        and control['tests']==protocol['control_tests']==42
        and control['fresh_tests']==protocol['fresh_control_tests']==6
        and control['retained_tests']==protocol['retained_control_tests']==36
        and control['original_suite_status']=='FAIL'
        and control['retained_control_evidence']==protocol['retained_control_evidence']==prior
        and all(type(control[k]) is int and control[k]==0 for k in
            ('errors','failures','skipped','actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and control['sources']==peer['sources']==protocol['sources']==final['source_snapshot']
        and control['protocol_binding']==peer['protocol_binding']==final['protocol_binding']==pb,
        'Exact saved E212 six plus thirty-six CPU association')
    support.require(saved('controls_consumed_v1.json')==dict(attempt=1,automatic_retries=0,protocol_binding=pb)
        and control['control_marker_binding']==binding(INIT_PREVIOUS/'controls_consumed_v1.json'),
        'Saved E212 once-only control marker')
    fresh=saved('controls_stdout_v1.txt')
    support.require(fresh['status']=='PASS' and type(fresh['tests']) is int and fresh['tests']==6
        and all(type(fresh[k]) is int and fresh[k]==0 for k in ('errors','failures','skipped'))
        and fresh['elapsed_seconds']==control['elapsed_seconds']
        and control['fresh_stdout_binding']==binding(INIT_PREVIOUS/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding']==binding(INIT_PREVIOUS/'controls_stderr_v1.txt'),'Saved six raw CPU cases')
    lines=(INIT_PREVIOUS/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
    headers=[line for line in lines if line.startswith('test_')]
    support.require(len(protocol['fresh_control_cases'])==6
        and sorted(headers)==sorted(case+' ... ok' for case in protocol['fresh_control_cases'])
        and len(headers)==len(set(headers))==6
        and len([line for line in lines if line.startswith('Ran 6 tests in ')])==1
        and [line for line in lines if line][-1]=='OK','Six distinct saved raw headers')
    actual=saved('actual_outcome_v1.json')
    support.require(actual['status']=='FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and final['archive_complete'] is True and final['actual_attempt_succeeded'] is False
        and final['actual_failure_preserved'] is True
        and final['native_outcome_binding']==binding(INIT_PREVIOUS/'actual_outcome_v1.json')
        and actual['automatic_retries']==0 and actual['budget_extension'] is False,
        'Actual E212 deadline FAIL stays distinct from CPU PASS')
    recheck_snapshots(final['source_snapshot'])
    for row in final['artifact_bindings']:
        support.require(binding(resolve(row['path']))==row,'Saved E212 artifact bytes')
    evidence=dict(case_count=42,original_suite_status='FAIL',original_thirty_six_evidence=prior,
        e212_fresh_case_count=6,e212_fresh_cases=protocol['fresh_control_cases'],
        e212_protocol_binding=pb,e212_final_binding=binding(INIT_PREVIOUS/'final_receipt_v1.json'),
        e212_artifact_bindings=final['artifact_bindings'])
    if expected is not None: support.require(evidence==expected,'Exact retained forty-two control evidence')
    return evidence


def capture_source(name):
    support=helpers()[1]
    path=ROOT/name
    for member in (*reversed(path.parents),path):
        info=member.lstat()
        support.require(not stat.S_ISLNK(info.st_mode)
            and not getattr(info,'st_file_attributes',0)&0x400,'Plain captured source ancestry')
    support.require(stat.S_ISREG(info.st_mode) and 0 <= info.st_size <= 1 << 20
        and (info.st_size>0 or name=='utils/__init__.py'),'Only original utils initializer may be empty')
    identity=dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,
                  mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)
    bound=binding(path)
    after=path.lstat()
    support.require(identity==dict(device=after.st_dev,inode=after.st_ino,size=after.st_size,
        mtime_ns=after.st_mtime_ns,ctime_ns=after.st_ctime_ns),'Stable captured source identity')
    return dict(binding=bound,identity=identity)


def check_history():
    support = helpers()[1]
    support.require(binding(OUT/'preservation_baseline_v1.json') ==
        load('protocol_v1.json')['preservation_baseline_binding'], 'Original protocol-bound preservation baseline')
    baseline = load('preservation_baseline_v1.json')
    rows = baseline['protected_files']
    snapshots = baseline['protected_snapshots']
    support.require(rows == [row['binding'] for row in snapshots], 'Same sorted protected raw/physical declarations')
    recheck_snapshots(snapshots)
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True, scientific_arrays_decoded=False)


def checked_cleanup(facts):
    support = helpers()[1]
    support.require(type(facts) is dict and facts['job_empty'] is True
        and facts['failure_facts'] == facts['ledger_failure_facts'] == []
        and type(facts['job_close']) is dict and facts['job_close'].get('closed') is True
        and facts['job_close'].get('close_handle_checked') is True
        and type(facts['popen_close']) is dict
        and facts['popen_close'].get('physical_handle_closed') is True
        and facts['popen_close'].get('primary_failure') is None
        and facts['popen_close'].get('secondary_failures') == [],
        'Complete original Job and Popen physical cleanup facts')



def source_names():
    from assets import development_sampling_native_model_init_bootstrap_v14 as boot
    names = set(NEW) | boot.MINIMUM_SOURCES
    # Historical source files remain separately protected raw custody; only current executable dependencies enter this closure.
    pending = list(names)
    while pending:
        path = pending.pop()
        for node in ast.walk(ast.parse((ROOT/path).read_bytes())):
            dependencies = []
            if isinstance(node, ast.ImportFrom):
                if node.module == 'assets': dependencies = ['assets/'+item.name+'.py' for item in node.names]
                elif (node.module or '').startswith(('assets.', 'utils.', 'models.', 'datasets.')):
                    dependencies = [node.module.replace('.', '/')+'.py']
            elif isinstance(node, ast.Import):
                dependencies = [item.name.replace('.', '/')+'.py' for item in node.names
                    if item.name.startswith(('assets.', 'utils.', 'models.', 'datasets.'))]
            for dependency in dependencies:
                if (ROOT/dependency).is_file() and dependency not in names:
                    names.add(dependency); pending.append(dependency)
    helpers()[1].require(len(names) <= 128, 'Actual recursive bounded source closure')
    return sorted(names)



def prepare():
    require(NATIVE_PROTOCOL_PRODUCER_READY, 'E225 native producer not implemented; CPU adapter evidence cannot issue a native protocol')
    require(NATIVE_ACTIVATION_ENABLED,'E225 source-prepared reader adapters; native producer and activation are staging-disabled')
    support=helpers()[1]
    support.require(not OUT.exists(),'Fresh E215 namespace only')
    previous=support.read_json(LATEST/'final_receipt_v1.json',max_bytes=4 << 20)
    pp=support.read_json(LATEST/'protocol_v1.json',max_bytes=4 << 20)
    baseline=support.read_json(LATEST/'preservation_baseline_v1.json',max_bytes=4 << 20)
    support.require(binding(LATEST/'final_receipt_v1.json')==dict(
        path='logs/e214_metadata_pair_cpu_20261012/final_receipt_v1.json',bytes=28867,
        sha256='dbd07887bb3b01dd58a782ba748351f08b11d4e0d1981a24657f0451c8724980')
        and previous['status']=='COMPLETE_CPU_METADATA_PAIR_ARCHIVE_WITH_REVIEW_CORRECTION'
        and previous['archive_complete'] is True and previous['actual_status']=='PASS_CPU_METADATA_PAIR_DIAGNOSTICS_ONLY'
        and previous['original_actual_review_status']=='FAIL'
        and previous['corrected_actual_review_status']=='PASS'
        and previous['original_failed_review_overwritten'] is False,
        'Immutable E214 archive preserves the failed audit and corrected reread')
    support.require(previous['protocol_binding']==binding(LATEST/'protocol_v1.json')
        and previous['frozen_probe_sources']==pp['frozen_probe_sources']
        and len(pp['frozen_probe_sources'])==69 and len(baseline['protected_snapshots'])==418
        and len(previous['artifact_bindings'])==24
        and previous['formal_thesis_body']==baseline['formal_thesis_body'],'Closed E214 source/history joins')
    recheck_snapshots(pp['frozen_probe_sources']);recheck_snapshots(baseline['protected_snapshots'])
    for row in previous['artifact_bindings']:
        support.require(binding(resolve(row['path']))==row,'Immutable E214 artifact bytes')
    expected={r['path'] for r in previous['artifact_bindings']}|{binding(LATEST/'final_receipt_v1.json')['path']}
    support.require({p.relative_to(ROOT).as_posix() for p in LATEST.rglob('*') if p.is_file()}==expected,
        'Closed E214 twenty-five artifacts')
    records=[r for r in previous['documentation_bindings'] if r['path']==
        'paper-workbench/records/2026-10-12-metadata-pair-cpu.md']
    support.require(len(records)==1 and binding(resolve(records[0]['path']))==records[0],'Immutable R056 record')
    protected={}
    for group in (baseline['protected_snapshots'],pp['frozen_probe_sources'],
        [capture_snapshot(resolve(r['path'])) for r in previous['artifact_bindings']],
        [capture_snapshot(LATEST/'final_receipt_v1.json')],[capture_snapshot(resolve(records[0]['path']))]):
        for row in group:
            name=row['binding']['path']
            support.require(name not in DOCS and (name not in protected or protected[name]==row),
                'No historical source or record promoted to mutable indices')
            protected[name]=row
    protected_rows=sorted(protected.values(),key=lambda r:r['binding']['path'])
    recheck_snapshots(protected_rows)
    retained=check_retained_controls()
    from assets import development_sampling_native_model_init_bootstrap_v14 as boot
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_native_gpu_target_v14 as target
    from assets import development_sampling_model_init_phase_plan_v1 as phase_plan
    sources=[capture_source(n) for n in source_names()];boot.validate_source_rows(sources)
    ip=support.read_json(INIT_PREVIOUS/'protocol_v1.json',max_bytes=4 << 20)
    runtime_snapshot=runtime.capture_runtime(pp['runtime_snapshot']['profile'])
    support.require(runtime_snapshot==pp['runtime_snapshot']==ip['runtime_snapshot'],
        'Same original eight-file base runtime')
    dll=Path(target.DLL_PATH);before=dll.stat();raw=dll.read_bytes()
    support.require(target._identity(dll.stat())==target._identity(before)
        and len(raw)==before.st_size and 0<len(raw)<=4 << 20,'Stable original raw NVML DLL')
    dll_snapshot=dict(path=target.DLL_PATH,identity=target._identity(before),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    support.require(dll_snapshot==ip['gpu_target_snapshot'],'Original target DLL retained')
    shell=capture_snapshot(Path(subprocess.__file__))
    support.require(shell==ip['stdlib_shell_source_snapshot'],'Original shell builder raw/five-field identity')
    support.require(boot.PHASE_NAMES==frozenset(phase_plan.PHASE_NAMES)
        and boot.PHASE_EVENT_CAP==44 and boot.PHASE_LINE_CAP_BYTES==2048,'Exact planned 22 phase names/44 events/2048 bytes')
    cases=fresh_case_names()
    OUT.mkdir()
    base_binding=publish('preservation_baseline_v1.json',dict(protected_files=[r['binding'] for r in protected_rows],
        protected_snapshots=protected_rows,mutable_workbench_before=[binding(ROOT/n) for n in DOCS],
        formal_thesis_body=baseline['formal_thesis_body']))
    protocol={k:v for k,v in ip.items() if k not in ('sources','schema','preservation_baseline_binding',
        'retained_control_evidence','control_tests','fresh_control_tests','retained_control_tests','fresh_control_cases')}
    protocol.update(schema=boot.SCHEMA,sources=sources,source_count=len(sources),preserved_latest_source_count=69,
        preservation_baseline_binding=base_binding,
        prior_e212_final_binding=binding(INIT_PREVIOUS/'final_receipt_v1.json'),
        prior_e214_final_binding=binding(LATEST/'final_receipt_v1.json'),
        control_tests=CONTROL_TESTS,fresh_control_tests=8,retained_control_tests=42,
        retained_control_evidence=retained,fresh_control_cases=cases,runtime_snapshot=runtime_snapshot,
        runtime_profile=runtime_snapshot['profile'],gpu_target_snapshot=dll_snapshot,
        stdlib_shell_source_snapshot=shell,control_interpreter=binding(ROOT/'.venv/Scripts/python.exe'),
        export_observation_policy=boot.EXPORT_OBSERVATION_POLICY,phase_contract=boot.phase_contract(),
        phase_plan_binding=binding(ROOT/'assets/development_sampling_model_init_phase_plan_v1.py'),
        phase_replacements=[list(r) for r in phase_plan.PHASE_REPLACEMENTS],
        independent_old_phase_timings_removed=True,original_operations_and_hashes_preserved=True,
        identity_candidate_v2_adopted=False,export_candidate_v2_adopted=True,
        native_execution_authorized=True,execution_scope='MODEL_INIT_ZERO_FORWARD',
        control_attempts_allowed=1,native_parent_attempts_allowed=1,native_worker_attempts_allowed=1,
        automatic_retries=0,budget_extension=False,default_execution_changed=False,
        full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    publish('protocol_v1.json',protocol)
    return dict(status='PREPARED_NATIVE_MODEL_INIT',sources=len(sources),protected_files=len(protected),
        fresh_controls=8,retained_controls=42,model_calls=0,checkpoint_deserialized=False,arrays_decoded=False)


def verify_parent_completion(parent):
    from assets import development_sampling_native_model_init_parent_v14 as module
    from assets import development_sampling_native_model_init_bootstrap_v14 as boot
    support=helpers()[1]
    protocol=check_sources()
    review=module.validate_model_init_completion(parent)
    context=parent['context']
    boot.validate_context(context,protocol)
    captures={}
    expected={'request_v1.json':parent['request_publication']['final_capture'],
              'worker_ready_v1.json':parent['worker_ready_capture'],
              'worker_done_v1.json':parent['worker_done_capture']}
    for name,saved in expected.items():
        raw,identity=boot.read_raw(OUT/name,2<<20)
        current=dict(value=boot.strict_json(raw),identity=identity,
            binding=dict(path=boot.NAMESPACE+'/'+name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        support.require(current==saved,'Root independent original raw publication join: '+name)
        captures[name]=current
    support.require(captures['request_v1.json']['value']==context
        and captures['worker_done_v1.json']['value']['native_entry']['request_capture']==captures['request_v1.json'],
        'Root original worker request capture joins parent publication')
    review.update(root_independent_raw_captures=captures,
                  root_original_protocol_binding=binding(OUT/'protocol_v1.json'),actual_authority=False)
    return review


def capture_phase_progress(protocol):
    """Read original saved stderr after exit; partial observations grant nothing."""
    support=helpers()[1]
    from assets import development_sampling_native_model_init_bootstrap_v14 as boot
    path=OUT/'worker_stderr_v1.txt'
    contract=boot.phase_contract()
    try: path.lstat()
    except FileNotFoundError:
        return dict(status='UNOBSERVED',log_binding=None,events=[],observation_only=True,actual_authority=False)
    raw,original_identity=boot.read_raw(path,contract['maximum_events']*contract['line_cap_bytes']+(32 << 10),allow_empty=True)
    bound=dict(path=path.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    events=[]; non_event_lines=0
    for line in raw.splitlines(keepends=True):
        try: event=boot.strict_json(line)
        except (ValueError,UnicodeError):
            non_event_lines+=1;continue
        if type(event) is not dict or event.get('schema')!=contract['schema']:
            non_event_lines+=1;continue
        support.require(len(line)<=contract['line_cap_bytes'], 'Bounded saved phase line')
        events.append(event)
    support.require(len(events)<=contract['maximum_events'],'Bounded original partial phase observations')
    context=load('request_v1.json') if events else None
    if context is not None: boot.validate_context(context,protocol)
    source_digest=hashlib.sha256(support.canonical(protocol['sources']).encode('ascii')).hexdigest()
    last_tick=None; pairs=set()
    for index,event in enumerate(events,1):
        pair=boot.validate_phase_request(event['name'],event['stage'])
        support.require(pair not in pairs and type(event['sequence']) is int and event['sequence']==index,
            'Original unique ordered phase pairs; no replay')
        pairs.add(pair)
        support.require(type(event['current_pid']) is int
            and event['current_pid']==event['original_worker_pid']==context['worker']['pid']
            and type(event['original_worker_native_create_time_100ns']) is int
            and event['original_worker_native_create_time_100ns']==context['worker']['native_create_time_100ns']
            and event['owner_nonce']==context['descriptor']['owner_nonce']
            and event['job_name']==context['job_name']
            and event['protocol_binding']==binding(OUT/'protocol_v1.json')
            and type(event['source_count']) is int and event['source_count']==len(protocol['sources'])
            and event['source_manifest_sha256']==source_digest
            and event['observation_only'] is True and event['actual_authority'] is False
            and event['scientific_completion'] is False and event['native_birth_freshly_requeried'] is False,
            'Same original protocol, source manifest, process registration and observation-only phase')
        sample=event['sample']
        if sample is not None:
            support.require(event['clock_observed'] is True and event['clock_failure_type'] is None
                and all(sample[k]==context['descriptor'][k] for k in ('backend','host_id','boot_id','frequency_hz'))
                and type(sample['tick']) is int and sample['tick']>=context['descriptor']['owner_start_tick']
                and (last_tick is None or sample['tick']>=last_tick), 'Original monotonic phase QPC domain')
            last_tick=sample['tick']
        else:
            support.require(event['clock_observed'] is False and type(event['clock_failure_type']) is str,
                'Missing phase clock stays an explicit observation failure')
    return dict(status='PASS_SAVED_PARTIAL_PHASE_OBSERVATIONS' if events else 'NO_PHASE_EVENT_SAVED',
        log_binding=bound,log_identity=original_identity,events=events,non_event_lines=non_event_lines,
        last_saved_phase=None if not events else dict(name=events[-1]['name'],stage=events[-1]['stage']),
        observation_only=True,actual_authority=False,scientific_completion=False,
        native_birth_freshly_requeried=False,callback_return_is_not_whole_init_completion=True)


def controls():
    require(NATIVE_PROTOCOL_PRODUCER_READY, 'E225 legacy control producer disabled; current adapter controls have their own CPU driver')
    require(NATIVE_ACTIVATION_ENABLED,'E225 source-prepared reader adapters; native producer and activation are staging-disabled')
    support = helpers()[1]
    protocol = check_sources()
    peer = load('source_peer_review_v1.json')
    support.require(peer['status'] == 'PASS' and peer['sources'] == protocol['sources']
        and peer['protocol_binding'] == binding(OUT/'protocol_v1.json')
        and not peer['blocking_findings'], 'Exact independent source review required')
    protocol_binding = binding(OUT/'protocol_v1.json')
    marker_binding = publish('controls_consumed_v1.json', dict(attempt=1, automatic_retries=0,
                                                            protocol_binding=protocol_binding))
    before = check_history()
    script = """import json,time,unittest
start=time.perf_counter()
suite=unittest.defaultTestLoader.loadTestsFromNames(%r)
result=unittest.TextTestRunner(verbosity=2).run(suite)
print(json.dumps(dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
 failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped), elapsed_seconds=time.perf_counter()-start)))
raise SystemExit(0 if result.wasSuccessful() else 2)
""" % TEST_MODULES
    env = {key:os.environ[key] for key in ('SystemRoot','WINDIR','PATH','TEMP','TMP') if key in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONUTF8='1')
    result = dict(status='FAIL', tests=0, failures=0, errors=1, skipped=0)
    try:
        with (OUT/'controls_stdout_v1.txt').open('xb') as stdout, (OUT/'controls_stderr_v1.txt').open('xb') as stderr:
            try:
                child = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','-c',script], cwd=str(ROOT),
                    env=env, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL, timeout=60, shell=False)
            finally:
                stdout.flush(); os.fsync(stdout.fileno())
                stderr.flush(); os.fsync(stderr.fileno())
        result = support.read_json(OUT/'controls_stdout_v1.txt')
        support.require(child.returncode == 0 and result['status'] == 'PASS' and result['tests'] == 8
            and result['failures'] == result['errors'] == result['skipped'] == 0
            and all(type(result[key]) is int for key in ('tests','failures','errors','skipped')),
            'Original complete fresh init-only control run')
        lines = (OUT/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
        headers = [line for line in lines if line.startswith('test_')]
        expected_headers = sorted(name + ' ... ok' for name in protocol['fresh_control_cases'])
        support.require(sorted(headers) == expected_headers and len(headers) == len(set(headers)) == 8
            and len([line for line in lines if line.startswith('Ran 8 tests in ')]) == 1
            and [line for line in lines if line][-1] == 'OK',
            'Exactly eight current complete headers and final unittest OK across CRLF')
        check_sources()
    except BaseException as error:
        result.update(status='FAIL', failure_type=type(error).__name__, failure_message=str(error))
    result.update(fresh_tests=result['tests'],retained_tests=42,original_suite_status='FAIL',
        retained_control_evidence=check_retained_controls(protocol['retained_control_evidence']))
    if result['status']=='PASS':
        result['tests']=CONTROL_TESTS
    result.update(history_before=before, history_after=check_history(), control_attempts=1, ordinary_python_control_processes=1,
        actual_native_jobs=0, actual_gpu_launches=0, model_calls=0, scientific_arrays_decoded=False, optimizer_updates=0)
    result.update(protocol_binding=protocol_binding, control_marker_binding=marker_binding, sources=protocol['sources'])
    result.update(fresh_stdout_binding=binding(OUT/'controls_stdout_v1.txt') if (OUT/'controls_stdout_v1.txt').is_file() else None,
                  fresh_stderr_binding=binding(OUT/'controls_stderr_v1.txt') if (OUT/'controls_stderr_v1.txt').is_file() else None)
    publish('control_receipt_v1.json', result)
    return result



def _observe_outer_watchdog_check(original_check,guard_timing,*,parent_api):
    return parent_api._observe_parent_guard_check(original_check,guard_timing,stage='outer_watchdog_check_total')


def _guarded_outer_cleanup(original_cleanup,process,job,closer,remember,*,parent_api,
        shield_module,attempt,guard_timing):
    """Adapt the unchanged protected outer cleanup to one shield/token call."""
    def original_adapter(p,j,b,c,ledger,debug_pump=None,clock=None,descriptor=None):
        return original_cleanup(p,j,c,ledger)
    class TimingAdapter:
        def observe(self,stage,parent,operation,validate,*,critical):
            require(critical is True,'Outer cleanup is a critical operation')
            def observed():
                value=operation();validate(value);return value
            return guard_timing.observe('outer_cleanup_total',None,observed)
        def receipt(self):return guard_timing.receipt()
    return parent_api._guarded_parent_cleanup(original_adapter,process,job,None,closer,remember,
        shield_module=shield_module,attempt=attempt,collector=TimingAdapter())


def _require_outer_cleanup_guard_complete(value):
    require(type(value) is dict and value['cleanup_returned'] is True and value['cleanup_partial'] is None
        and value['secondary_failure_facts']==[] and value['attempt_consumed'] is True,
        'Original outer cleanup returned, no partial or secondary')
    require(type(value['wrapper_invocations']) is type(value['original_invocations']) is int
        and value['wrapper_invocations']==value['original_invocations']==1,'One outer original/shield invocation')
    c=value['cleanup'];l=c['ledger_shield']
    require(c['ledger_failure_facts']==[] and l['ledger_callback_failure_facts']==[]
        and l['first_observed_cleanup_failure'] is None and l['ledger_callback_attempts']==l['ledger_callback_returned']==0,
        'No hidden outer operation/ledger fault')
    t=value['diagnostic_spans'];s=t['stage_stats']['outer_cleanup_total']
    require(t['diagnostic_healthy'] is True and s['attempts']==s['returned']==s['completed']==1
        and s['unknown']==0,'One known outer cleanup interval; unknown refuses completion')
    return dict(status='OUTER_CLEANUP_WIRING_FACTS_CONSISTENT',actual_authority=False)


def _refresh_outer_failure_fields(value,ledger,guard):
    facts=ledger.receipt()
    cleanup=None if guard is None else guard.get('cleanup')
    shield=None if type(cleanup) is not dict else cleanup.get('ledger_shield')
    scope=value.get('outer_resource_scope')
    fallback=None if type(scope) is not dict else scope.get('first_operation_failure')
    recording=[] if type(scope) is not dict else scope.get('recording_secondary_failure_facts',[])
    value.update(first_operation_failure=facts['first_operation_failure'] or fallback,
        parent_failure_ledger=facts,
        ledger_secondary_failure_facts=facts['ledger_secondary_failure_facts']+
            ([] if type(shield) is not dict else shield['ledger_callback_failure_facts'])+recording)
    return value



def _outer_scope_failure_fact(stage,error):
    try:message=str(error)[:2048]
    except BaseException:message='<exception message unavailable>'
    try:label=type(error).__name__[:160]
    except BaseException:label='UNKNOWN_EXCEPTION'
    return dict(stage=stage,type=label,message=message)


def _record_outer_scope_failure(state,remember,stage,error):
    if state['first_error'] is None:
        state['first_error']=error;state['first_operation_failure']=_outer_scope_failure_fact(stage,error)
    state['operation_failure_facts'].append(_outer_scope_failure_fact(stage,error))
    try:remember(stage,error)
    except BaseException as secondary:
        state['recording_secondary_failure_facts'].append(_outer_scope_failure_fact('outer_failure_recording',secondary))


def _outer_resource_scope(clock_factory,execute,cleanup,remember,*,validate_first):
    # Explicit callbacks are the real run's resource body and original cleanup.
    state=dict(clock=None,first=None,clock_returned=False,first_returned=False,first_validated=False,
        first_error=None,first_operation_failure=None,operation_failure_facts=[],recording_secondary_failure_facts=[],
        clock_attempts=0,sample_attempts=0,execution_attempts=0,execution_returned=False,execution_facts=None,
        cleanup_attempts=0,cleanup_returned=False,cleanup_facts=None,terminal_attempts=0,
        terminal_sample=None,terminal_validated=False,job_attempts=0,job_returned=False,
        popen_attempts=0,popen_returned=False)
    try:
        state['clock_attempts']+=1;state['clock']=clock_factory();state['clock_returned']=True
        state['sample_attempts']+=1;state['first']=state['clock'].sample();state['first_returned']=True
        validate_first(state['first']);state['first_validated']=True
        state['execution_attempts']+=1;state['execution_facts']=execute(state);state['execution_returned']=True
    except BaseException as error:_record_outer_scope_failure(state,remember,'outer_execution',error)
    finally:
        state['cleanup_attempts']+=1
        try:state['cleanup_facts']=cleanup(state);state['cleanup_returned']=True
        except BaseException as error:
            if not state.get('cleanup_partial_capture_attempted',False):
                try:state['cleanup_facts']=getattr(error,'parent_cleanup_guard_partial',None)
                except BaseException as secondary:
                    state['recording_secondary_failure_facts'].append(_outer_scope_failure_fact('outer_cleanup_partial_capture',secondary))
            _record_outer_scope_failure(state,remember,'outer_original_cleanup',error)
    return state


def _capture_outer_terminal_sample(state,remember,*,validate_sample,floor=None):
    # An absent/unvalidated first clock has no authorized terminal resampling.
    if state['clock'] is None or not state['first_validated']:return None
    try:
        require(state['terminal_attempts']==0,'One original outer terminal sample')
        state['terminal_attempts']+=1
        value=state['clock'].sample();state['terminal_sample']=value
        validate_sample(value)
        first=state['first']
        minimum=first['tick'] if floor is None else floor
        require(all(value[key]==first[key] for key in ('backend','host_id','boot_id','frequency_hz'))
            and type(minimum) is int and minimum>=first['tick'] and value['tick']>=minimum,
            'Original terminal outer clock domain and nonregression floor')
        state['terminal_validated']=True
    except BaseException as error:_record_outer_scope_failure(state,remember,'outer_terminal_clock',error)
    return state['terminal_sample']


def _outer_resource_scope_receipt(state,*,parent_api):
    keys=('clock_returned','first_returned','first_validated','first','first_operation_failure',
        'operation_failure_facts','recording_secondary_failure_facts','clock_attempts','sample_attempts',
        'execution_attempts','execution_returned','execution_facts','cleanup_attempts','cleanup_returned',
        'cleanup_facts','terminal_attempts','terminal_sample','terminal_validated',
        'job_attempts','job_returned','popen_attempts','popen_returned')
    value={key:state[key] for key in keys}
    value.update(job_created_count=1 if state['job_returned'] else 0 if state['job_attempts']==0 else None,
        original_popen_created_count=1 if state['popen_returned'] else 0 if state['popen_attempts']==0 else None,
        physical_release_certified=False,actual_authority=False)
    return parent_api._parent_json_facts(value)


def run():
    require(NATIVE_ACTIVATION_ENABLED,'E225 source-prepared reader adapters; native producer and activation are staging-disabled')
    _read_current_reader_metadata(load('protocol_v1.json'), reader_role='outer_run')
    support = helpers()[1]
    protocol = check_sources()
    support.require(protocol.get('native_execution_authorized') is True
        and protocol.get('execution_scope') == 'MODEL_INIT_ZERO_FORWARD',
        'Only a separately issued current zero-forward native scope can authorize an attempt')
    from assets import development_sampling_export_size_v2 as export
    protocol_binding = binding(OUT/'protocol_v1.json')
    before = check_history()
    publish('native_parent_attempt_consumed_v1.json', dict(attempt=1, automatic_retries=0))
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_popen_close_v1 as closer
    support.require(runtime.recheck_runtime(protocol['runtime_snapshot']),
                    'Original complete runtime before outer native Job/Popen')
    from assets import development_sampling_native_model_init_parent_v14 as parent_api
    from assets import development_sampling_cleanup_ledger_shield_v1 as shield_module
    from assets import development_sampling_guard_timing_v1 as timing_module
    cleanup_attempt=shield_module.CleanupAttempt()
    guard_timing=timing_module.GuardTiming(time.perf_counter_ns)
    clock=first=frequency=last_tick=deadline=None
    job = process = cleanup = None
    peak_rss = 0
    errors, error_objects = [], []
    trace = []
    def remember(stage, error):
        if not any(error is item for item in error_objects):
            error_objects.append(error); errors.append(support.failure(stage,error))
    ledger=parent_api.ParentFailureLedger(remember)
    outer_guard=None
    def _check_unobserved(stage=None):
        nonlocal last_tick, peak_rss
        sample = clock.sample()
        support.require(all(sample[key]==first[key] for key in ('backend','host_id','boot_id','frequency_hz'))
            and last_tick <= sample['tick'] < deadline, 'Original independent outer watchdog deadline')
        last_tick = sample['tick']
        if stage is not None:
            support.require(len(trace)<32, 'Bounded outer clock trace')
            trace.append(dict(stage=stage, sample=sample, receipt=clock.last_receipt))
        if job is not None:
            members = job.members(); rss=sum(row['rss_bytes'] for row in members.values())
            peak_rss=max(peak_rss,rss)
            support.require(rss<=protocol['outer_watchdog']['host_rss_bytes'], 'Outer owned tree RSS limit')
        support.require(export.export_bytes(OUT)+support.SEAL_RESERVE<=support.CAPS['raw_export_bytes'], 'Outer aggregate export cap')
    def _check(stage=None):
        return _observe_outer_watchdog_check(lambda:_check_unobserved(stage),guard_timing,parent_api=parent_api)
    check=_check
    profile = protocol['runtime_profile']
    command = [profile['base_executable'],'-I','-S','-B',str(ROOT/'assets/development_sampling_native_model_init_parent_v14.py'), '--native-model-init-parent']
    env = {key:os.environ[key] for key in ('SYSTEMROOT','WINDIR','TEMP','TMP') if key in os.environ}
    env.update(E200_NATIVE_MODEL_INIT_ONLY='1',CUDA_VISIBLE_DEVICES='')
    env.update(protocol['closed_shell_environment'])
    def execute_resources(state):
        nonlocal clock,first,frequency,last_tick,deadline,job,process
        clock=state['clock'];first=state['first'];frequency=first['frequency_hz']
        last_tick=first['tick'];deadline=first['tick']+protocol['outer_watchdog']['wall_seconds']*frequency
        trace.append(dict(stage='outer_watchdog_start',sample=first,receipt=clock.last_receipt))
        module = qpc.load_bound_module(dict(path='utils/rollout_process_supervisor.py', bytes=34068,
            sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a'))
        class CheckedOuterJob(module._WindowsJob):
            def close(self):
                original=int(self.handle)
                if not self.kernel.CloseHandle(self.w.HANDLE(original)):
                    raise self.ctypes.WinError(self.ctypes.get_last_error())
                self.handle=None
                return dict(original_handle=original,closed=True,close_handle_checked=True)
        state['job_attempts']+=1
        job=CheckedOuterJob();state['job_returned']=True
        with (OUT/'parent_stdout_v1.txt').open('xb',buffering=0) as stdout, (OUT/'parent_stderr_v1.txt').open('xb',buffering=0) as stderr:
            check()
            state['popen_attempts']+=1
            process=subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.DEVNULL,
                stdout=stdout,stderr=stderr,shell=False,creationflags=profile['worker_creation_flags'])
            state['popen_returned']=True
            job.attach_and_resume(process); check('outer_original_parent_resumed')
            while process.poll() is None:
                check(); time.sleep(protocol['outer_watchdog']['poll_seconds'])
            check('outer_original_parent_exited')
            support.require(process.returncode==0,'Original parent failed: '+str(process.returncode))
    def cleanup_resources(state):
        nonlocal clock,first,cleanup,outer_guard
        clock=state['clock'];first=state['first']
        try:
            outer_guard=_guarded_outer_cleanup(support.cleanup_original,process,job,closer.close_original_popen_handle,
                ledger.cleanup_remember,parent_api=parent_api,shield_module=shield_module,
                attempt=cleanup_attempt,guard_timing=guard_timing)
            cleanup=outer_guard['cleanup']
        except BaseException as error:
            try:outer_guard=getattr(error,'parent_cleanup_guard_partial',None)
            except BaseException as secondary:
                outer_guard=None
                state['recording_secondary_failure_facts'].append(_outer_scope_failure_fact('outer_cleanup_partial_capture',secondary))
            state['cleanup_facts']=outer_guard;state['cleanup_partial_capture_attempted']=True
            if type(outer_guard) is dict:cleanup=outer_guard.get('cleanup')
            raise
        return outer_guard
    resource_state=_outer_resource_scope(lambda:qpc.clock_module().NativeQPC(),execute_resources,cleanup_resources,
        ledger.record,validate_first=qpc.validate_sample)
    terminal = parent_binding = parent = history_after = None
    terminal=_capture_outer_terminal_sample(resource_state,ledger.record,validate_sample=qpc.validate_sample,floor=last_tick)
    try:
        check_sources()
        history_after = check_history()
    except BaseException as error:
        ledger.record('outer_terminal_source_history',error)
    try:
        parent_binding = binding(OUT/'parent_receipt_v1.json') if (OUT/'parent_receipt_v1.json').exists() else None
        parent = load('parent_receipt_v1.json') if parent_binding is not None else None
    except BaseException as error:
        ledger.record('outer_parent_receipt_read',error)
    completion_review = None
    try:
        support.require(parent is not None, 'Original model initialization parent completion is required')
        completion_review = verify_parent_completion(parent)
    except BaseException as error:
        ledger.record('parent_terminal', error)
    try:
        _require_outer_cleanup_guard_complete(outer_guard)
        checked_cleanup(cleanup)
    except BaseException as error:
        ledger.record('outer_cleanup_terminal', error)
    worker,worker_binding={},None
    try:
        worker_binding=binding(OUT/'worker_done_v1.json')
        worker=load('worker_done_v1.json')
        support.require(type(worker) is dict,'Typed original worker terminal facts')
        support.require(binding(OUT/'worker_done_v1.json')==worker_binding,'Stable original worker terminal raw bytes')
    except BaseException as error:
        ledger.record('outer_worker_terminal_read',error)
        worker={}
    monitor_fact=worker.get('monitor')
    progress=None
    try: progress=capture_phase_progress(protocol)
    except BaseException as error: ledger.record('outer_saved_phase_observation',error)
    guard_timing_receipt=None
    try:
        guard_timing_receipt=guard_timing.receipt()
        parent_api._validate_guard_timing_receipt(guard_timing_receipt,required_stage='outer_watchdog_check_total')
    except BaseException as error:ledger.record('outer_guard_timing_capture',error)
    ledger_facts=ledger.receipt()
    shield_ledger=[] if type(cleanup) is not dict else cleanup['ledger_shield']['ledger_callback_failure_facts']
    scope_receipt=_outer_resource_scope_receipt(resource_state,parent_api=parent_api)
    eligible=(not errors and resource_state['first_error'] is None
        and resource_state['recording_secondary_failure_facts']==[] and ledger_facts['has_operation_failure'] is False
        and ledger_facts['ledger_secondary_failure_facts']==[] and shield_ledger==[])
    value=dict(status='PASS_NATIVE_MODEL_INIT_AND_CLEANUP' if eligible else 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT',
        first_operation_failure=ledger_facts['first_operation_failure'] or scope_receipt['first_operation_failure'],
        parent_failure_ledger=ledger_facts,outer_resource_scope=scope_receipt,
        ledger_secondary_failure_facts=ledger_facts['ledger_secondary_failure_facts']+shield_ledger,
        outer_cleanup_guard=outer_guard,guard_timing=guard_timing_receipt,
        candidate_only=True,activation_pending=True,source_prepared_only=True,full_model_protocol_issued=False,
        native_parent_attempts=resource_state['popen_attempts'], native_worker_attempts=1 if (OUT/'worker_attempt_consumed_v1.json').exists() else 0,
        outer_watchdog_job_attempts=resource_state['job_attempts'], inner_native_job_attempts=1 if type(parent) is dict and parent.get('descriptor') else 0,
        outer_clock_traces=trace, outer_terminal_sample=terminal,
        outer_elapsed_seconds=(terminal['tick']-first['tick'])/frequency if resource_state['terminal_validated'] else None,
        outer_peak_tree_rss_bytes=peak_rss, outer_watchdog_caps=protocol['outer_watchdog'], outer_cleanup=cleanup,
        parent_receipt_binding=parent_binding, errors=errors, history_before=before, history_after=history_after,
        original_model_init_completion_review=completion_review, worker_done_binding=worker_binding,
        worker_observations=worker, forward_calls=monitor_fact.get('before_forward_calls') if type(monitor_fact) is dict else None,
        saved_phase_observations=progress,
        optimizer_updates=0, scientific_outputs_decoded=False, scientific_completion=False,
        full_job_authority=False, real_reference_issuer_connected=False,
        automatic_retries=0, budget_extension=False, default_execution_chain_changed=False,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', full_gradient_scientific_completions='0/2', training_admission='NO_GO')
    try:
        publish('actual_outcome_v1.json',parent_api._parent_json_facts(value))
    except BaseException as error:
        ledger.record('outer_outcome_publication',error)
        value['status']='FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        _refresh_outer_failure_fields(value,ledger,outer_guard)
        try:
            publish('actual_outcome_publication_failure_v1.json',parent_api._parent_json_facts(value))
        except BaseException as error:
            ledger.record('outer_failure_evidence_publication',error)
            _refresh_outer_failure_fields(value,ledger,outer_guard)
            print(support.canonical(parent_api._parent_json_facts(value)),file=sys.stderr,flush=True)
    return {key:value[key] for key in ('status','outer_elapsed_seconds','errors','native_parent_attempts','native_worker_attempts','history_after')}




def archive():
    require(NATIVE_ACTIVATION_ENABLED,'E225 source-prepared reader adapters; native producer and activation are staging-disabled')
    support=helpers()[1];protocol=check_sources();history=check_history()
    actual=load('actual_outcome_v1.json');review=load('actual_independent_review_v1.json')
    docs_review=load('outcome_documentation_review_v1.json');workbench=load('workbench_check_v1.json')
    support.require(review['status']=='PASS' and not review['blocking_findings']
        and review['actual_outcome_binding']==binding(OUT/'actual_outcome_v1.json')
        and review['protocol_binding']==binding(OUT/'protocol_v1.json'),'Completed independent actual review')
    support.require(docs_review['status']=='PASS' and not docs_review['blocking_findings']
        and docs_review['actual_outcome_binding']==binding(OUT/'actual_outcome_v1.json')
        and docs_review['workbench_check_binding']==binding(OUT/'workbench_check_v1.json'),
        'Independent current documentation review')
    docs=workbench['documentation_bindings']
    support.require(len(docs)==8 and sorted(r['path'] for r in docs)==sorted(DOCS+[
        'paper-workbench/records/2026-10-12-observed-model-init.md']),'Seven indices and R057 exact docs')
    for row in docs: support.require(binding(resolve(row['path']))==row,'Current documentation raw bytes')
    formal=binding(ROOT/'article/thesis_draft.md')
    support.require(formal==load('preservation_baseline_v1.json')['formal_thesis_body'],'Formal manuscript unchanged')
    artifacts=[binding(p) for p in sorted(OUT.iterdir()) if p.is_file()]
    succeeded=actual['status']=='PASS_NATIVE_MODEL_INIT_AND_CLEANUP'
    worker=actual['worker_observations'];backend=worker.get('backend') if type(worker) is dict else None
    native=worker.get('native_entry') if type(worker) is dict else None
    final=dict(status='COMPLETE_NATIVE_MODEL_INIT_AND_DOCUMENTATION_ARCHIVE' if succeeded else
        'COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE',archive_complete=True,
        actual_attempt_succeeded=succeeded,actual_failure_preserved=not succeeded,actual_status=actual['status'],
        native_outcome_binding=binding(OUT/'actual_outcome_v1.json'),protocol_binding=binding(OUT/'protocol_v1.json'),
        source_snapshot=protocol['sources'],source_peer_review_binding=binding(OUT/'source_peer_review_v1.json'),
        actual_independent_review_binding=binding(OUT/'actual_independent_review_v1.json'),
        outcome_documentation_review_binding=binding(OUT/'outcome_documentation_review_v1.json'),
        workbench_check_binding=binding(OUT/'workbench_check_v1.json'),artifact_bindings=artifacts,
        documentation_bindings=docs,protected_history_after=history,formal_thesis_body=formal,
        native_parent_attempts=1,native_worker_attempts=actual['native_worker_attempts'],
        actual_model_initialized=backend.get('actual_model_initialized') if type(backend) is dict else None,
        forward_calls=actual['forward_calls'],optimizer_updates=0,
        terminal_source_runtime_raw_rechecked=native.get('terminal_raw_rechecked') if type(native) is dict else None,
        independent_old_phase_timings_removed=True,identity_candidate_v2_adopted=False,
        export_candidate_v2_adopted=True,phase_contract=protocol['phase_contract'],
        diagnostic_fastpath_connected=True,default_execution_changed=False,prior_failure_archives_preserved=True,
        automatic_retries=0,budget_extension=False,quality='NOT_EVALUATED',formal_margin='NOT_SET',
        scientific_completion=False,full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    bound=publish('final_receipt_v1.json',final)
    return dict(status=final['status'],final_receipt_binding=bound,actual_attempt_succeeded=succeeded)


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):
        print(json.dumps(dict(status='DESCRIBE_ONLY_NATIVE_MODEL_INIT',actual_gpu_launches=0,
            model_calls=0,process_launches=0,execution_ready=False,candidate_only=True,
            activation_pending=True,source_prepared_only=True,full_model_protocol_issued=False,
            native_activation_enabled=NATIVE_ACTIVATION_ENABLED,native_protocol_producer_ready=False))); return 0
    actions={'--prepare':prepare,'--controls':controls,'--run':run,'--archive':archive}
    if len(args)!=1 or args[0] not in actions:
        return 2
    result=actions[args[0]]()
    shown={key:result[key] for key in ('status','tests','fresh_tests','retained_tests','failures','errors','skipped','history_after')} if args==['--controls'] else result
    print(json.dumps(shown,sort_keys=True))
    return 2 if result['status'].startswith('FAIL') else 0


if __name__=='__main__':
    raise SystemExit(main())
