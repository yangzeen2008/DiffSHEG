"""Explicit E220 empty-Job cleanup component; describe/import have no I/O.

The selected old cleanup runs once with a synthetic debug/clock/ledger fault
oracle. Only its empty Job may be real. No Popen, worker, model or GPU is made.
Dependency declarations and a returned dictionary are not native authority.
"""
import ast
import copy
import hashlib
import math
import os
from pathlib import Path
import re
import sys
import time
import types
import uuid

from assets import development_sampling_cleanup_ledger_shield_v1 as shield

SCHEMA = 'development_sampling_native_cleanup_component_v1'
PARENT_BINDING = dict(path='assets/development_sampling_native_model_init_parent_v10.py',
    bytes=39029, sha256='662b3b78924df99c37a9c620b495ee2dcb0954dcff70227df4aefc7ff32e0abd')
SECONDS = 15
CLOCK_FAULT = 'E220_EXPECTED_SYNTHETIC_CLEANUP_CLOCK_FAILURE'
LEDGER_FAULT = 'E220_EXPECTED_SYNTHETIC_LEDGER_CALLBACK_FAILURE'


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _fact(stage, error):
    try:
        message = str(error)[:1024]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(stage=stage, type=type(error).__name__, message=message)


def _json_facts(value, depth=0):
    """Keep scalar observations; unsupported partial leaves stay explicit unknown."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if depth < 16 and type(value) in (list, tuple) and len(value) <= 4096:
        return [_json_facts(item, depth + 1) for item in value]
    if depth < 16 and type(value) is dict and len(value) <= 4096 and all(type(k) is str for k in value):
        return {k: _json_facts(item, depth + 1) for k, item in value.items()}
    return dict(fact_unknown=True, unsupported_fact_type=type(value).__name__)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', component_wired=True,
        component_scope='EXPLICIT_EMPTY_JOB_ONLY_NOT_CANONICAL_MODEL_CHAIN',
        parent_binding=dict(PARENT_BINDING), native_calls=0, process_launches=0,
        model_calls=0, gpu_calls=0, checkpoint_payload_read=False,
        production_wired=False, default_execution_changed=False,
        full_context_validation_replayed=False, live_entry_terminal_gate_replayed=False,
        actual_authority=False, physical_resource_release_certified=False,
        fixed_component_seconds=SECONDS, cooperative_budget_not_OS_watchdog=True)


def _bound_cleanup(parent_raw, qpc, native_inline, time_api):
    _require(type(parent_raw) is bytes and len(parent_raw) == PARENT_BINDING['bytes']
        and hashlib.sha256(parent_raw).hexdigest() == PARENT_BINDING['sha256'],
        'Exact immutable parent raw source')
    tree = ast.parse(parent_raw)
    chosen = [node for node in tree.body if isinstance(node, ast.FunctionDef)
        and node.name in ('_require', '_cleanup_original')]
    _require([node.name for node in chosen] == ['_require', '_cleanup_original'],
        'Only the two exact original cleanup definitions')
    def imported(name, globals=None, locals=None, fromlist=(), level=0):
        mapping = dict(development_sampling_qpc_contract_v1=qpc,
            development_sampling_native_custody_v3=native_inline)
        _require(name == 'assets' and level == 0 and len(fromlist) == 1
            and fromlist[0] in mapping, 'Closed selected-function inline imports')
        return types.SimpleNamespace(**{fromlist[0]: mapping[fromlist[0]]})
    builtins = dict(BaseException=BaseException, ValueError=ValueError, dict=dict,
        getattr=getattr, max=max, min=min, str=str, type=type, __import__=imported)
    scope = dict(__builtins__=builtins, time=time_api, copy=copy)
    selected = ast.Module(body=chosen, type_ignores=[])
    exec(compile(selected, PARENT_BINDING['path'], 'exec', dont_inherit=True), scope)
    anchors = [dict(name=node.name, line_start=node.lineno, line_end=node.end_lineno,
        ast_sha256=hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest())
        for node in chosen]
    return scope['_cleanup_original'], anchors


def _concrete_modules(native, qpc):
    root = Path(__file__).absolute().parent
    for module, name, functions in ((native, 'development_sampling_native_custody_v3',
            ('create_native_job', '_job', '_member_ids', '_native_birth', '_windows', '_clock_receipt')),
            (qpc, 'development_sampling_qpc_contract_v1',
            ('clock_module', 'validate_sample', 'validate_descriptor', 'require_domain'))):
        if type(module) is not types.ModuleType or module.__name__ != 'assets.' + name \
                or sys.modules.get(module.__name__) is not module:
            return False
        expected = root / (name + '.py')
        if Path(module.__file__).absolute() != expected:
            return False
        for label in functions:
            function = getattr(module, label, None)
            if type(function) is not types.FunctionType or function.__globals__ is not module.__dict__:
                return False
            if Path(function.__code__.co_filename).absolute() != expected:
                return False
    return True


def run_component(*, native, qpc, spans, parent_raw, mode,
                  component_seconds=SECONDS, owner_nonce=None,
                  diagnostic_timer=time.perf_counter_ns, time_api=time):
    """One closed component attempt; unexpected failures re-raise their object.

    The earliest unexpected error receives native_cleanup_component_partial.
    Expected cleanup-clock and ledger faults stay separate in returned facts.
    CPU callers must explicitly use SYNTHETIC_CPU; that scope cannot pass the
    default native validator. The root driver must bind real module imports and
    their raw source custody; the module/type seam below is not a sandbox.
    """
    _require(type(mode) is str and mode in ('SYNTHETIC_CPU', 'NATIVE_EMPTY_JOB'), 'Closed explicit mode')
    _require(type(component_seconds) is int and component_seconds == SECONDS, 'Fixed fifteen seconds; no renewal')
    _require(owner_nonce is None or type(owner_nonce) is str and re.fullmatch('[0-9a-f]{32}', owner_nonce),
        'Fresh generated or exact original nonce; library rejects reissue')
    _require(callable(diagnostic_timer), 'Explicit diagnostic timer')
    queries = []
    def member_ids(api, handle):
        _require(len(queries) < 128, 'Bounded component query facts before next native query')
        value = native._member_ids(api, handle)
        _require(type(value) is list and all(type(pid) is int and pid > 0 for pid in value),
            'Typed complete original native PID list')
        queries.append(dict(member_ids=copy.deepcopy(value), returned=True))
        return value
    inline = types.SimpleNamespace(_job=native._job, _member_ids=member_ids)
    original, anchors = _bound_cleanup(parent_raw, qpc, inline, time_api)
    attempt = shield.CleanupAttempt()
    expected_clock = RuntimeError(CLOCK_FAULT)
    expected_ledger = OSError(LEDGER_FAULT)
    debug_calls = []
    class FaultClock:
        calls = 0
        def sample(self):
            self.calls += 1
            raise expected_clock
    class DebugOracle:
        job_stop = None
        cleanup_drained = False
        def begin_cleanup(self, descriptor, *, wait_deadline):
            raise RuntimeError('Synthetic failed clock cannot yield a cleanup descriptor')
        def drain_cleanup(self):
            debug_calls.append('drain_cleanup')
            self.cleanup_drained = True
            return dict(synthetic_only=True, native_debug_drained=None)
        def observe_original_exit(self, *, cleanup):
            _require(cleanup is True, 'Synthetic cleanup oracle only')
            debug_calls.append('observe_original_exit')
            return dict(synthetic_only=True, native_original_process_exit=None)
        def close_owned_queries_after_failed_drain(self):
            debug_calls.append('close_owned_queries_after_failed_drain')
            return dict(synthetic_only=True, native_owned_queries_closed=None)
    fault_clock, debug = FaultClock(), DebugOracle()
    job = clock = descriptor = cleanup = cleanup_partial = collector = None
    first = first_receipt = post = post_receipt = birth = owner_create_time = handle = pre_empty = None
    start = deadline = finish = None
    created = create_attempted = cleanup_calls = original_calls = 0
    failures, error_objects = [], []
    first_failure = None
    concrete = False
    stage = 'component_setup'
    def failed(label, error):
        nonlocal first_failure
        fact = _fact(label, error)
        if first_failure is None:
            first_failure = fact
        if not any(error is earlier for earlier in error_objects):
            error_objects.append(error); failures.append(fact)
    def budget():
        _require(time_api.monotonic() < deadline, 'Original fifteen-second cooperative component deadline')
    def original_once(*args, **kwargs):
        nonlocal original_calls
        _require(original_calls == 0, 'Original canonical cleanup exactly once')
        original_calls += 1
        return original(*args, **kwargs)
    def remember(label, error):
        nonlocal first_failure
        if first_failure is None:
            first_failure = _fact(label, error)
        if label != 'original_cleanup_clock' or error is not expected_clock:
            failed(label, error)
        raise expected_ledger
    def cleanup_once():
        nonlocal cleanup_calls, cleanup
        _require(cleanup_calls == 0, 'One wrapper invocation and one exact token')
        cleanup_calls += 1
        cleanup = shield.cleanup_with_guarded_ledger(original_once, None, job, None, None,
            remember, debug_pump=debug, clock=fault_clock, descriptor=descriptor, attempt=attempt)
        return cleanup
    try:
        start = time_api.monotonic(); deadline = start + SECONDS
        collector = spans.SpanCollector(diagnostic_timer)
        concrete = _concrete_modules(native, qpc)
        _require(mode != 'NATIVE_EMPTY_JOB' or os.name == 'nt' and concrete and time_api is time,
            'Native scope requires canonical concrete modules and original monotonic time')
        _require(mode != 'SYNTHETIC_CPU' or not concrete, 'CPU scope requires explicit synthetic dependencies')
        stage = 'component_first_qpc'; budget()
        clock_module = qpc.clock_module(); clock = clock_module.NativeQPC()
        first = clock.sample(); qpc.validate_sample(first)
        first_receipt = native._clock_receipt(clock, first)
        stage = 'component_current_native_birth'; budget()
        api = native._windows(); pid = os.getpid()
        current = api[2].GetCurrentProcess()
        birth = native._native_birth(api, current, pid)
        _require(type(birth) is int and birth > 0, 'Current native process birth')
        owner_create_time = float(birth / 10000000 - 11644473600)
        _require(math.isfinite(owner_create_time) and owner_create_time > 0, 'Current native birth as library descriptor float')
        stage = 'component_original_descriptor'; budget()
        nonce = uuid.uuid4().hex if owner_nonce is None else owner_nonce
        descriptor = clock_module.make_descriptor(first, owner_nonce=nonce, owner_pid=pid,
            owner_create_time=owner_create_time, wall_seconds=900)
        qpc.validate_descriptor(descriptor)
        stage = 'component_empty_job_create'; budget()
        create_attempted = 1
        job = native.create_native_job(descriptor); created = 1
        handle = job.handle
        _require(type(handle) is int and handle > 0, 'Exact returned original Job handle')
        record = native._job(job)
        _require(record['process'] is None and record['attached'] is False and record['duplicate'] is None,
            'Fresh unassigned Job; no Popen, duplicate or attachment')
        stage = 'component_complete_empty_prequery'; budget()
        pre_empty = member_ids(record['api'], handle)
        _require(type(pre_empty) is list and pre_empty == [], 'Complete original Job PID list is empty')
        budget()
    except BaseException as error:
        failed(stage, error)
    finally:
        try:
            if collector is None:
                cleanup_once()
            else:
                collector.observe('parent_cleanup_total', None, cleanup_once,
                    lambda value: _require(type(value) is dict, 'Returned original cleanup facts'), critical=True)
        except BaseException as error:
            cleanup_partial = getattr(error, 'cleanup_ledger_shield_partial', None)
            if first_failure is None and fault_clock.calls:
                first_failure = _fact('original_cleanup_clock', expected_clock)
            failed('component_original_cleanup', error)
        # A broken diagnostic adapter before operation entry cannot prevent cleanup.
        # This is not a retry: the wrapper/token and original function have not run.
        if cleanup_calls == 0:
            try:
                cleanup_once()
            except BaseException as error:
                cleanup_partial = getattr(error, 'cleanup_ledger_shield_partial', None)
                failed('component_cleanup_after_preoperation_adapter_failure', error)
    if first_failure is None and fault_clock.calls:
        first_failure = _fact('original_cleanup_clock', expected_clock)
    if clock is not None and descriptor is not None:
        try:
            post = clock.sample(); qpc.require_domain(descriptor, post)
            _require(post['tick'] >= first['tick'], 'Original component clock does not regress')
            post_receipt = native._clock_receipt(clock, post)
            _require(post['tick'] < first['tick'] + SECONDS * first['frequency_hz'],
                'Original component fifteen-second QPC limit includes cleanup; never renewed')
        except BaseException as error:
            failed('component_post_cleanup_clock', error)
    timing = None
    try:
        if collector is not None:
            timing = collector.receipt()
    except BaseException as error:
        failed('component_timing_capture', error)
    try:
        finish = time_api.monotonic()
        _require(deadline is not None and finish < deadline, 'Original component deadline includes postfacts')
    except BaseException as error:
        failed('component_post_cleanup_budget', error)
    ledger = None if cleanup is None else cleanup.get('ledger_shield')
    close = None if cleanup is None else cleanup.get('job_close')
    checked = (created == 1 and pre_empty == [] and type(cleanup) is dict and cleanup.get('job_empty') is True
        and type(close) is dict and close.get('closed') is True and close.get('close_handle_checked') is True
        and type(close.get('original_handle')) is int and close['original_handle'] == handle)
    receipt = dict(schema=SCHEMA, status='EXPECTED_FAULT_DIAGNOSTIC' if not failures else 'FAIL_COMPONENT_DIAGNOSTIC',
        mode=mode, fixture_only=mode == 'SYNTHETIC_CPU', dependency_modules_concrete=concrete,
        dependency_raw_custody_join_required=True, mode_is_not_authority=True,
        parent_binding=dict(PARENT_BINDING), selected_original_anchors=anchors,
        component_wired=True, component_scope='EXPLICIT_EMPTY_JOB_ONLY_NOT_CANONICAL_MODEL_CHAIN',
        component_seconds=SECONDS, cooperative_budget_not_OS_watchdog=True,
        component_start_monotonic=start, component_deadline_monotonic=deadline, component_finish_monotonic=finish,
        owner_native_create_time_100ns=birth, owner_create_time=owner_create_time,
        descriptor=descriptor, first_qpc_sample=first, first_qpc_receipt=first_receipt,
        post_qpc_sample=post, post_qpc_receipt=post_receipt,
        job_creation_attempts=create_attempted, job_returned_count=created,
        job_created_count=None if create_attempted and not created else created,
        job_creation_partial_unknown=bool(create_attempted and not created), original_job_handle=handle,
        pre_job_member_ids=pre_empty, original_job_member_queries=queries,
        job_attachments=0, job_duplicates=0, process_launches=0, no_popen=True,
        cleanup_wrapper_invocations=cleanup_calls, original_cleanup_invocations=original_calls,
        cleanup_attempt_consumed=attempt.consumed, cleanup=cleanup, cleanup_partial=cleanup_partial,
        injected_cleanup_clock_calls=fault_clock.calls, synthetic_debug_calls=debug_calls,
        debug_native=False, debug_original_process_exit=None, popen_release=None, worker_release=None,
        first_operation_failure=first_failure, unexpected_failure_facts=failures,
        ledger_secondary_failure_facts=[] if ledger is None else ledger['ledger_callback_failure_facts'],
        diagnostic_spans=timing, native_API_call_total=None, QPC_six_slots_are_not_total_native_API_calls=True,
        checked_empty_job_closed=bool(checked),
        empty_job_outcome='CHECKED_EMPTY_JOB_CLOSED' if checked else 'UNKNOWN_OR_INCOMPLETE',
        physical_resource_release_certified=False, full_chain_cleanup_certified=False,
        actual_authority=False, production_wired=False, default_execution_changed=False,
        model_calls=0, gpu_calls=0, checkpoint_payload_read=False, scientific_completion=False,
        optimizer_updates=0, automatic_retries=0, quality='NOT_EVALUATED', training_admission='NO_GO')
    receipt = _json_facts(receipt)
    if not error_objects:
        if type(timing) is not dict or timing.get('diagnostic_complete') is not True:
            receipt['status'] = 'EXPECTED_FAULT_RETURNED_BUT_DIAGNOSTIC_INCOMPLETE'
        else:
            try:
                require_complete_diagnostic(receipt, expected_mode=mode)
            except BaseException as error:
                failed('component_returned_fact_validation', error)
                receipt['status'] = 'FAIL_COMPONENT_DIAGNOSTIC'
                receipt['unexpected_failure_facts'] = _json_facts(failures)
                receipt['first_operation_failure'] = _json_facts(first_failure)
    if error_objects:
        primary = error_objects[0]
        try:
            primary.native_cleanup_component_partial = receipt
        except BaseException:
            pass
        raise primary
    return receipt


def require_complete_diagnostic(value, *, expected_mode='NATIVE_EMPTY_JOB'):
    """Only a complete expected-fault component; never full-chain/native authority."""
    _require(type(expected_mode) is str and expected_mode in ('NATIVE_EMPTY_JOB', 'SYNTHETIC_CPU'), 'Exact expected scope')
    _require(type(value) is dict and value['schema'] == SCHEMA and value['mode'] == expected_mode
        and value['status'] == 'EXPECTED_FAULT_DIAGNOSTIC' and value['unexpected_failure_facts'] == [], 'Complete expected fault diagnostic')
    _require(value['fixture_only'] is (expected_mode == 'SYNTHETIC_CPU')
        and value['dependency_modules_concrete'] is (expected_mode == 'NATIVE_EMPTY_JOB'), 'Synthetic dependencies cannot pass native scope')
    for name in ('component_seconds', 'job_creation_attempts', 'job_returned_count', 'job_created_count',
            'job_attachments', 'job_duplicates', 'process_launches', 'cleanup_wrapper_invocations',
            'original_cleanup_invocations', 'injected_cleanup_clock_calls'):
        _require(type(value[name]) is int, 'Exact integer count, never bool: ' + name)
    _require(type(value['original_job_handle']) is int and value['original_job_handle'] > 0,
        'Exact positive original Job handle')
    _require(value['parent_binding'] == PARENT_BINDING and value['component_seconds'] == SECONDS
        and value['job_creation_attempts'] == value['job_returned_count'] == value['job_created_count'] == 1
        and value['job_creation_partial_unknown'] is False and value['pre_job_member_ids'] == []
        and value['job_attachments'] == value['job_duplicates'] == value['process_launches'] == 0
        and value['no_popen'] is True, 'One fresh empty Job with no process work')
    _require(value['cleanup_wrapper_invocations'] == value['original_cleanup_invocations'] == 1
        and value['cleanup_attempt_consumed'] is True and value['injected_cleanup_clock_calls'] == 1,
        'One original invocation and one explicit cleanup attempt')
    c = value['cleanup']; l = c['ledger_shield']; close = c['job_close']
    _require(type(c['cleanup_wait_horizon_seconds']) is int
        and type(l['ledger_callback_attempts']) is type(l['ledger_callback_returned']) is int,
        'Exact original horizon and ledger counters')
    _require(c['failure_facts'] == [dict(stage='original_cleanup_clock', type='RuntimeError', message=CLOCK_FAULT)]
        and c['cleanup_descriptor'] is None and c['stop_attempted'] is True and c['wait_attempted'] is False
        and c['popen_close'] is None and c['fallback_process_kill_attempts'] == 0,
        'Expected synthetic clock fault preserved; no Popen facts fabricated')
    _require(l['original_invocation_attempted'] is True and l['original_cleanup_returned'] is True
        and l['first_observed_cleanup_failure'] == c['failure_facts'][0]
        and l['ledger_callback_attempts'] == 1 and l['ledger_callback_returned'] == 0
        and l['ledger_callback_failure_facts'] == [dict(stage='cleanup_failure_ledger:original_cleanup_clock', type='OSError', message=LEDGER_FAULT)]
        and c['ledger_shield_status'] == 'RETURNED_WITH_LEDGER_FAILURES', 'Expected ledger fault is secondary and complete')
    _require(value['first_operation_failure'] == c['failure_facts'][0]
        and value['ledger_secondary_failure_facts'] == l['ledger_callback_failure_facts'], 'Original operation first cause is not replaced')
    _require(c['cleanup_wait_horizon_seconds'] == 2 and c['cleanup_wait_deadline'] == c['cleanup_wait_start'] + 2
        and value['checked_empty_job_closed'] is True and c['job_empty'] is True
        and close['schema'] == 'development_sampling_native_job_close_v3'
        and type(close['original_handle']) is int
        and close['closed'] is True and close['close_handle_checked'] is True
        and close['original_handle'] == value['original_job_handle'], 'Original two-second cleanup and checked empty Job close')
    _require(len(value['original_job_member_queries']) == 2
        and all(row == dict(member_ids=[], returned=True) for row in value['original_job_member_queries'])
        and value['synthetic_debug_calls'] == ['drain_cleanup', 'observe_original_exit'], 'Complete empty queries and explicitly synthetic debug ordering')
    t = value['diagnostic_spans']
    _require(type(t) is dict and t['diagnostic_complete'] is True and t['diagnostic_failures'] == []
        and t['diagnostic_failure_count'] == t['dropped_critical_rows'] == t['recording_failure_count'] == 0,
        'Complete diagnostic endpoints; no secondary timing failure')
    _require(value['component_finish_monotonic'] < value['component_deadline_monotonic']
        == value['component_start_monotonic'] + SECONDS and value['post_qpc_sample'] is not None
        and value['post_qpc_receipt'] is not None, 'Original component deadline and postfacts returned')
    _require(all(type(value[k]) is float and math.isfinite(value[k]) for k in
        ('component_start_monotonic', 'component_deadline_monotonic', 'component_finish_monotonic')),
        'Finite original monotonic observations')
    _require(value['debug_native'] is False and value['debug_original_process_exit'] is None
        and value['popen_release'] is value['worker_release'] is None
        and value['physical_resource_release_certified'] is value['full_chain_cleanup_certified'] is value['actual_authority'] is False,
        'Empty Job diagnostic never certifies original worker/Handle/debug or full-chain cleanup')
    return dict(status='EXPECTED_FAULT_DIAGNOSTIC_FACTS_CONSISTENT', expected_mode=expected_mode,
        checked_empty_job_closed=True, full_chain_cleanup_certified=False, actual_authority=False)


if __name__ == '__main__':
    import json
    print(json.dumps(describe(), sort_keys=True))
