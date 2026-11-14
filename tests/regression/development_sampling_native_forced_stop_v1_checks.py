"""Ten E199 CPU controls for original forced-stop evidence, never authority.

Invented dictionaries below only exercise the saved-metadata classifier.
They never issue/consume a native session, register a capability, launch a
worker, invoke a native reader, or construct a Monitor/Journal. Older suites
and actual artifacts are not executed or decoded by these controls.
"""
import ast
import builtins
import contextlib
import copy
import hashlib
import importlib.abc
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
import types
import unittest
import uuid
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
PARENT = 'assets/development_sampling_native_forced_stop_parent_v1.py'
WORKER = 'assets/development_sampling_native_forced_stop_worker_v1.py'
BOOTSTRAP = 'assets/development_sampling_native_forced_stop_bootstrap_v1.py'
DRIVER = 'assets/probe_development_sampling_native_forced_stop_v1.py'
ORIGINAL_IMPORT = builtins.__import__


@contextlib.contextmanager
def no_execution_io():
    """Actor stdlib dependencies were loaded before this measured boundary."""
    calls = []
    def denied(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError('CPU metadata check entered native/file/process work')
    def imports(name, *args, **kwargs):
        if name.split('.')[0] in {'ctypes', '_winapi', 'psutil', 'torch', 'numpy',
                                 'models', 'datasets', 'utils', 'trainers'}:
            raise AssertionError('Native or research dependency imported: ' + name)
        return ORIGINAL_IMPORT(name, *args, **kwargs)
    targets = ((builtins, 'open'), (Path, 'open'), (Path, 'stat'), (Path, 'lstat'),
               (Path, 'mkdir'), (os, 'open'), (os, 'stat'), (os, 'lstat'),
               (os, 'write'), (os, 'fsync'), (os, 'fstat'), (os, 'rename'),
               (os, 'replace'), (subprocess, 'Popen'), (subprocess, 'run'),
               (time, 'sleep'), (time, 'monotonic'))
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(builtins, '__import__', side_effect=imports))
        for owner, name in targets:
            stack.enter_context(mock.patch.object(owner, name, side_effect=denied))
        yield calls


def actor_namespace(path):
    source = (ROOT / path).read_bytes()
    namespace = {'__name__': 'e199_cpu_metadata_source', '__file__': str(ROOT / path)}
    with no_execution_io() as calls:
        exec(compile(source, str(ROOT / path), 'exec'), namespace)
        if calls:
            raise AssertionError('Default source entered native/file/process work')
    return namespace


def parsed(path):
    return ast.parse((ROOT / path).read_bytes(), filename=path)


def function(path, name):
    return next(n for n in parsed(path).body if isinstance(n, ast.FunctionDef) and n.name == name)


def dump(node):
    return ast.dump(node, include_attributes=False)


def sample(tick):
    return dict(backend='WINDOWS_QPC_RAW_V1', host_id='b' * 64,
                boot_id='11111111-2222-3333-4444-555555555555', frequency_hz=100, tick=tick)


def replaced(original, path, value):
    candidate = copy.deepcopy(original)
    target = candidate
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return candidate


def forced_metadata():
    """Small invented metadata; no file, registry, process or native authority."""
    binding = dict(schema='development_sampling_original_worker_close_binding_v3',
        pid=1337, native_create_time_100ns=134000000000000001,
        popen_object_id=11, handle_object_id=12, handle_value=13)
    job_handle = 14
    descriptor = dict(sample(10), schema='development_sampling_owned_qpc_clock_v1',
        owner_nonce='a' * 32, owner_pid=1336, owner_create_time=1755526400.0,
        owner_start_tick=10, owner_deadline_tick=90010, wall_seconds=900)
    descriptor.pop('tick')
    sources = [dict(path='synthetic_CPU_metadata_only.py', bytes=1, sha256='c' * 64)]
    context = dict(schema='e199_original_native_forced_stop_context_v1',
        descriptor=descriptor, source_bindings=sources, query_handle=4,
        owner=dict(pid=1336, create_time=1755526400.0, native_create_time_100ns=134000000000000000),
        worker=dict(pid=binding['pid'], parent_pid=1336, create_time=1755526400.0,
                    native_create_time_100ns=binding['native_create_time_100ns']))
    payload = dict(schema='e199_native_forced_stop_request_v1', owner_nonce=descriptor['owner_nonce'],
        owner_pid=descriptor['owner_pid'],
        owner_native_create_time_100ns=context['owner']['native_create_time_100ns'], stop=True)
    raw = (json.dumps(payload, sort_keys=True, separators=(',', ':')) + '\n').encode()
    publication = dict(accepted=True, publication_attempts=1, automatic_retries=0,
        directory_fsync_observed=False, payload=payload, before_sample=sample(100),
        after_sample=sample(110), cooperative_deadline_tick=600,
        final_capture=dict(value=payload,
            binding=dict(path='logs/e199_native_forced_stop_20261011/STOP.json',
                         bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
            identity=dict(device=1, inode=2, size=len(raw), mtime_ns=3, ctime_ns=4)))
    def native_call(api, arguments, return_value=1, values=None):
        return dict(api=api, arguments=arguments, status='RETURNED',
                    return_value=return_value, last_error=0, values=values or {})
    calls = [native_call('GetHandleInformation', dict(handle=binding['handle_value']), values=dict(flags=0)),
        native_call('GetHandleInformation', dict(handle=job_handle), values=dict(flags=0)),
        native_call('GetProcessId', dict(handle=binding['handle_value']), return_value=binding['pid']),
        native_call('GetProcessTimes', dict(handle=binding['handle_value']),
                    values=dict(native_create_time_100ns=binding['native_create_time_100ns'])),
        native_call('GetExitCodeProcess', dict(handle=binding['handle_value']), values=dict(exit_code=259)),
        native_call('IsProcessInJob', dict(process_handle=binding['handle_value'], job_handle=job_handle),
                    values=dict(in_job=True)),
        native_call('QueryInformationJobObject', dict(job_handle=job_handle, information_class=3),
                    values=dict(assigned=1, count=1)),
        native_call('GetExitCodeProcess', dict(handle=binding['handle_value']), values=dict(exit_code=259))]
    active = dict(active=True, exit_code=259, pid=binding['pid'],
        native_create_time_100ns=binding['native_create_time_100ns'], in_job=True,
        member_ids=[binding['pid']], original_binding=binding, calls=calls)
    stages = ['GetHandleInformation.before', 'GetProcessId.before', 'GetProcessTimes.before',
        'WaitForSingleObject.before', 'GetExitCodeProcess.before', 'CPython.Handle.Close',
        'Handle.closed.after', 'GetHandleInformation.after']
    values = [dict(flags=0), {}, dict(create_time_100ns=binding['native_create_time_100ns'],
                                    exit_time_100ns=binding['native_create_time_100ns'] + 100),
              {}, dict(exit_code=2), {}, {}, dict(flags=0)]
    returns = [1, binding['pid'], 1, 0, 1, None, True, 0]
    close_calls = [dict(stage=stage, status='RETURNED', exception=None,
        return_value=returns[index], last_error=(6 if index == 7 else None if index in (5, 6) else 0),
        values=values[index])
        for index, stage in enumerate(stages)]
    cleanup = dict(job_empty=True, failure_facts=[], ledger_failure_facts=[],
        cleanup_wait_horizon_seconds=2, cleanup_wait_start=101.0, cleanup_wait_deadline=103.0,
        job_close=dict(original_handle=job_handle, closed=True, close_handle_checked=True),
        popen_close=dict(schema='development_sampling_original_popen_handle_close_observation_v1',
            status='ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED', physical_handle_closed=True,
            python_handle_closed_before=False, python_handle_closed_after=True,
            close_attempted=True, primary_failure=None, actual_authority=False,
            automatic_retries=0, arrays_decoded=False, gpu_capability_issued=False,
            model_authority=False, model_calls=0, native_entry_authority=False,
            reference_authority=False,
            secondary_failures=[], calls=close_calls,
            original_process=dict(pid=binding['pid'], native_create_time_100ns=binding['native_create_time_100ns'],
                popen_object_id=binding['popen_object_id'], handle_object_id=binding['handle_object_id'],
                handle_value=binding['handle_value'], returncode=2)))
    return dict(status='PASS_NATIVE_FORCED_STOP_DIAGNOSTIC_PARENT',
        execution_outcome='FORCIBLY_STOPPED_AFTER_OWNED_STOP_TIMEOUT', scientific_completion=False,
        errors=[], primary_timeout=dict(type='OwnedStopTimeout', message='OWNED_STOP_TIMEOUT'),
        primary_timeout_object_id=21,
        expected_failure=dict(stage='owned_stop_timeout', type='OwnedStopTimeout', message='OWNED_STOP_TIMEOUT',
                              original_error_object_id=21, same_primary_timeout=True),
        worker_done='UNOBSERVED', worker_query_finally='UNOBSERVED', worker_query_close='UNOBSERVED',
        fallback_process_kill_attempts=0, descriptor=descriptor, context=context,
        original_close_binding=binding, source_bindings=sources, stop_publication=publication,
        worker_ready_capture=dict(value=dict(context=context, ready=True,
            worker_behavior='IGNORE_STOP_AFTER_READY', noncooperative_behavior_declared=True,
            blocking_call_entry_observed=False, ready_sample=sample(50),
            process_observation=copy.deepcopy(active),
            original_query_observation=dict(handle=4, flags=0, non_inheritable=True,
                                            in_job=True, member_ids=[binding['pid']]))),
        original_diagnostic_deadline_tick=6010,
        timeout_observation=dict(reason='OWNED_STOP_TIMEOUT', sample=sample(600), process_observation=copy.deepcopy(active)),
        termination_observation=dict(attempts=1, original_worker_binding=binding,
            original_job_handle=job_handle, errors=[], before_sample=sample(610), after_sample=sample(620),
            shared_cleanup_wait_start=101.0, shared_cleanup_wait_deadline=103.0,
            prekill_observation=copy.deepcopy(active),
            api_call=native_call('TerminateJobObject', dict(job_handle=job_handle, exit_code=2))),
        postkill_exit_observation=dict(original_worker_binding=binding, wait_completed=True,
            popen_returncode=2, job_member_ids=[],
            sample=sample(630), wait_start=101.1, wait_finish=101.2,
            wait_timeout_seconds=103.0 - 101.1, shared_cleanup_wait_deadline=103.0,
            api_call=dict(api='GetExitCodeProcess', arguments=dict(handle=binding['handle_value']),
                status='RETURNED', return_value=1, last_error=0, exit_code=2)),
        cleanup=cleanup, actual_gpu_launches=0, model_calls=0, optimizer_updates=0,
        scientific_arrays_decoded=False, cuda_observed=False)


class ForcedStopControls(unittest.TestCase):
    def reject_changes(self, changes):
        validate = actor_namespace(PARENT)['validate_forced_stop_completion']
        original = forced_metadata()
        with no_execution_io() as calls:
            for path, replacement in changes:
                with self.subTest(path=path, replacement=replacement):
                    with self.assertRaises(ValueError):
                        validate(replaced(original, path, replacement))
            self.assertEqual(calls, [])

    def test_saved_metadata_classification_never_grants_authority_or_changes_its_input(self):
        validate = actor_namespace(PARENT)['validate_forced_stop_completion']
        original = forced_metadata()
        before = copy.deepcopy(original)
        with no_execution_io() as calls:
            result = validate(original)
            self.assertEqual(result, dict(status='EXPECTED_FORCED_STOP_METADATA_VERIFIED',
                native_forced_stop_verified=True, actual_authority=False, scientific_completion=False))
            self.assertEqual(original, before)
            for incomplete in ({}, True, object()):
                with self.assertRaises(ValueError):
                    validate(incomplete)
            self.assertEqual(calls, [])

    def test_force_deadline_is_original_prepublication_five_seconds_clipped_and_typed(self):
        deadline = actor_namespace(PARENT)['cooperative_deadline']
        pre = sample(100)
        with no_execution_io() as calls:
            self.assertEqual(deadline(pre, 10000), 600)
            self.assertEqual(deadline(pre, 350), 350)
            self.assertEqual(pre, sample(100))
            for invalid, original in ((dict(pre, tick=True), 10000),
                (dict(pre, frequency_hz=True), 10000),
                (dict(pre, backend='foreign-QPC-backend'), 10000),
                (dict(pre, host_id=True), 10000),
                (dict(pre, boot_id=''), 10000), (dict(pre, extra=1), 10000),
                (pre, True), (pre, 100)):
                with self.subTest(prepublication_sample=invalid, original_deadline=original):
                    with self.assertRaises(ValueError):
                        deadline(invalid, original)
            self.assertEqual(calls, [])

    def test_timeout_requires_original_cause_live_observation_after_grace_and_same_domain(self):
        self.reject_changes([
            (('primary_timeout', 'message'), 'other_timeout'),
            (('expected_failure', 'same_primary_timeout'), False),
            (('expected_failure', 'original_error_object_id'), 22),
            (('timeout_observation', 'reason'), 'WALL_LIMIT'),
            (('timeout_observation', 'sample', 'tick'), 599),
            (('termination_observation', 'before_sample', 'tick'), 590),
            (('termination_observation', 'after_sample', 'host_id'), 'foreign-host')])

    def test_original_held_worker_birth_and_single_member_job_are_required_before_kill(self):
        self.reject_changes([
            (('original_close_binding', 'pid'), 1338),
            (('original_close_binding', 'native_create_time_100ns'), True),
            (('timeout_observation', 'process_observation'), None),
            (('termination_observation', 'prekill_observation', 'active'), False),
            (('termination_observation', 'prekill_observation', 'member_ids'), [1337, 1338]),
            (('termination_observation', 'prekill_observation', 'calls'), []),
            (('termination_observation', 'prekill_observation', 'calls', 0, 'values', 'flags'), 1)])

    def test_termination_needs_one_checked_api_call_on_original_job_and_exit_code_two(self):
        self.reject_changes([
            (('termination_observation', 'attempts'), 2),
            (('termination_observation', 'api_call', 'arguments', 'job_handle'), 999),
            (('termination_observation', 'api_call', 'arguments', 'exit_code'), 0),
            (('termination_observation', 'api_call', 'status'), 'ENTERED'),
            (('termination_observation', 'api_call', 'return_value'), 0),
            (('termination_observation', 'api_call', 'return_value'), True),
            (('termination_observation', 'api_call', 'last_error'), 5)])

    def test_postkill_requires_original_native_exit_two_wait_completion_and_empty_job(self):
        self.reject_changes([
            (('postkill_exit_observation',), None),
            (('postkill_exit_observation', 'wait_completed'), False),
            (('postkill_exit_observation', 'popen_returncode'), 0),
            (('postkill_exit_observation', 'api_call', 'exit_code'), 259),
            (('postkill_exit_observation', 'api_call', 'arguments', 'handle'), 999),
            (('postkill_exit_observation', 'job_member_ids'), [1337])])

    def test_unobserved_worker_finally_and_query_cleanup_cannot_be_fabricated_or_scientific(self):
        self.reject_changes([
            (('worker_done',), dict(status='PASS')),
            (('worker_query_finally',), dict(returned=True)),
            (('worker_query_close',), dict(closed=True, invalid_handle_error=6)),
            (('worker_ready_capture', 'value', 'blocking_call_entry_observed'), True),
            (('stop_publication', 'final_capture', 'binding', 'sha256'), 'g' * 64),
            (('scientific_completion',), True), (('model_calls',), 1),
            (('fallback_process_kill_attempts',), 1)])

    def test_cleanup_rejects_secondary_failure_missing_ledger_and_renewed_shared_deadline(self):
        failure = dict(type='ValueError', message='synthetic cleanup failure')
        missing = forced_metadata()['cleanup']['popen_close']['calls'][:-1]
        self.reject_changes([
            (('errors',), [failure]),
            (('cleanup', 'failure_facts'), [failure]),
            (('cleanup', 'ledger_failure_facts'), [failure]),
            (('cleanup', 'popen_close', 'secondary_failures'), [failure]),
            (('cleanup', 'popen_close', 'physical_handle_closed'), False),
            (('cleanup', 'popen_close', 'calls'), missing),
            (('cleanup', 'popen_close', 'calls', 7, 'last_error'), 0),
            (('cleanup', 'popen_close', 'calls', 6, 'return_value'), False),
            (('cleanup', 'cleanup_wait_deadline'), 104.0),
            (('cleanup', 'cleanup_wait_deadline'), math.inf),
            (('postkill_exit_observation', 'shared_cleanup_wait_deadline'), 104.0),
            (('postkill_exit_observation', 'wait_timeout_seconds'), 2.0),
            (('cleanup', 'job_close', 'close_handle_checked'), False)])

    def test_definitions_and_describe_reject_implicit_run_before_any_native_io_or_block(self):
        for path in (BOOTSTRAP, PARENT, WORKER, DRIVER):
            with self.subTest(path=path):
                actor_namespace(path)
        for path in (PARENT, WORKER, DRIVER):
            source = (ROOT / path).read_bytes()
            for args, expected in (([], 0), (['--describe'], 0), (['--implicit-run'], 2)):
                namespace = {'__name__': '__main__', '__file__': str(ROOT / path)}
                output = io.StringIO()
                with self.subTest(path=path, args=args), no_execution_io() as calls, \
                        mock.patch.object(sys, 'argv', [str(ROOT / path), *args]), \
                        contextlib.redirect_stdout(output):
                    try:
                        exec(compile(source, str(ROOT / path), 'exec'), namespace)
                    except SystemExit as stopped:
                        self.assertEqual(stopped.code, expected)
                    else:
                        self.assertEqual(expected, 0)
                    self.assertEqual(calls, [])
                if expected == 0:
                    result = json.loads(output.getvalue())
                    self.assertIs(type(result['model_calls']), int)
                    self.assertEqual(result['model_calls'], 0)
                    for field in ('native_calls', 'process_launches', 'actual_gpu_launches'):
                        if field in result:
                            self.assertIs(type(result[field]), int)
                            self.assertEqual(result[field], 0)
                    for field in ('execution_ready', 'actual_authority', 'gpu_capability_issued',
                                  'scientific_completion'):
                        if field in result:
                            self.assertIs(result[field], False)

    def test_original_job_kill_single_cleanup_anchor_and_preblock_worker_are_wired(self):
        """Static mechanism check; no worker, native function or fixture runs."""
        parent = parsed(PARENT)
        worker = parsed(WORKER)
        bootstrap = parsed(BOOTSTRAP)
        cleanup = function(PARENT, '_cleanup_original')
        self.assertEqual([dump(n) for n in cleanup.body[1:3]],
            [dump(n) for n in ast.parse('start = time.monotonic()\ndeadline = start + 2').body])
        deadline_assignments = [n for n in ast.walk(cleanup) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'deadline' for t in n.targets)]
        self.assertEqual([dump(n) for n in deadline_assignments], [dump(cleanup.body[2])])
        facades = [n for n in ast.walk(cleanup) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name) and n.func.id == '_ForcedJob']
        self.assertEqual(len(facades), 1)
        self.assertEqual([dump(n) for n in facades[0].args[-2:]],
                         [dump(ast.parse(s, mode='eval').body) for s in ('start', 'deadline')])
        self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name) and n.func.value.id == 'support'
            and n.func.attr == 'cleanup_original' for n in ast.walk(parent)))

        facade = next(n for n in parent.body if isinstance(n, ast.ClassDef) and n.name == '_ForcedJob')
        hard_stop = next(n for n in facade.body if isinstance(n, ast.FunctionDef) and n.name == 'hard_stop')
        terminate = next(n for n in hard_stop.body if isinstance(n, ast.FunctionDef) and n.name == 'terminate')
        self.assertEqual([dump(n) for n in terminate.body], [dump(n) for n in ast.parse(
            "c.set_last_error(0)\n"
            "returned = self.record['native'].kernel.TerminateJobObject(w.HANDLE(self.job_handle), 2)\n"
            "call.update(status='RETURNED', return_value=int(returned), last_error=int(c.get_last_error()))\n"
            "self.native._checked(returned, c)").body])
        native_kills = [n for n in ast.walk(parent) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute) and n.func.attr == 'TerminateJobObject']
        self.assertEqual(len(native_kills), 1)
        spent = next(n for n in hard_stop.body if dump(n) == dump(ast.parse(
            "self.observation['attempts'] = 1").body[0]))
        invoke = next(n for n in hard_stop.body if dump(n) == dump(ast.parse(
            "attempt('original_checked_TerminateJobObject', terminate)").body[0]))
        self.assertLess(hard_stop.body.index(spent), hard_stop.body.index(invoke))
        exited = next(n for n in hard_stop.body if isinstance(n, ast.FunctionDef) and n.name == 'exited')
        self.assertEqual([dump(n) for n in exited.body[:4]], [dump(n) for n in ast.parse(
            'wait_start = time.monotonic()\n'
            'remaining = max(0.0, self.cleanup_deadline - time.monotonic())\n'
            'code = self.process.wait(timeout=remaining)\n'
            'wait_finish = time.monotonic()').body])

        parent_run = function(PARENT, 'run')
        execution = next(n for n in parent_run.body if isinstance(n, ast.Try))
        cleanup_calls = [n for n in ast.walk(parent_run) if isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Name) and n.func.id == '_cleanup_original']
        self.assertEqual(len(cleanup_calls), 1)
        self.assertTrue(any(n is cleanup_calls[0] for branch in execution.finalbody for n in ast.walk(branch)))
        timeout_raises = [n for n in ast.walk(execution) if isinstance(n, ast.Raise)
                          and isinstance(n.exc, ast.Name) and n.exc.id == 'primary_timeout']
        self.assertEqual(len(timeout_raises), 1)
        expected_branch = execution.handlers[0].body[0]
        self.assertIsInstance(expected_branch, ast.If)
        self.assertEqual(dump(expected_branch.test), dump(ast.parse(
            'error is primary_timeout and type(error) is OwnedStopTimeout and timeout_observation is not None',
            mode='eval').body))
        before = next(n for n in ast.walk(execution) if dump(n) == dump(ast.parse(
            "before = sample('original_owned_stop_publish_before')").body[0]))
        deadline = next(n for n in ast.walk(execution) if dump(n) == dump(ast.parse(
            'response_deadline = cooperative_deadline(before, original_deadline)').body[0]))
        publish_stop = [n for n in ast.walk(execution) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == 'publish_atomic'
            and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == 'STOP.json']
        self.assertEqual(len(publish_stop), 1)
        self.assertLess(before.lineno, deadline.lineno)
        self.assertLess(deadline.lineno, publish_stop[0].lineno)

        atomic = next(n for n in bootstrap.body if isinstance(n, ast.FunctionDef) and n.name == 'publish_atomic')
        opens = [n for n in ast.walk(atomic) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == 'open']
        fsyncs = [n for n in ast.walk(atomic) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == 'fsync']
        renames = [n for n in ast.walk(atomic) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == 'rename']
        self.assertEqual([dump(n) for n in opens], [dump(ast.parse(
            "pending.open('xb', buffering=0)", mode='eval').body)])
        self.assertEqual([dump(n) for n in fsyncs], [dump(ast.parse(
            'os.fsync(stream.fileno())', mode='eval').body)])
        self.assertEqual([dump(n) for n in renames], [dump(ast.parse(
            'os.rename(pending, final)', mode='eval').body)])
        self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                             and n.func.attr == 'replace' for n in ast.walk(atomic)))
        self.assertLess(opens[0].lineno, fsyncs[0].lineno)
        self.assertLess(fsyncs[0].lineno, renames[0].lineno)

        worker_run = function(WORKER, 'run')
        worker_execution = next(n for n in worker_run.body if isinstance(n, ast.Try))
        self.assertEqual(worker_execution.finalbody, [])
        self.assertEqual([dump(n) for n in worker_execution.body[-3:]], [dump(n) for n in ast.parse(
            "boot.publish_atomic('worker_ready_v1.json', ready)\n"
            "time.sleep(60)\n"
            "raise RuntimeError('Noncooperative worker survived the expected original Job kill')").body])
        self.assertFalse(any(isinstance(n, ast.ImportFrom) and any(
            word in (n.module or '') or any(word in alias.name for alias in n.names)
            for word in ('live_native_session', 'live_monitor', 'live_journal'))
            for n in ast.walk(worker)))
        self.assertFalse(any(isinstance(n, ast.Constant) and n.value in ('STOP.json', 'worker_done_v1.json')
                             for n in ast.walk(worker_run)))
        ready = next(n for n in ast.walk(worker_execution) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'ready' for t in n.targets))
        self.assertEqual([dump(k.value) for k in ready.value.keywords
                          if k.arg == 'blocking_call_entry_observed'], [dump(ast.Constant(value=False))])
        self.assertEqual(dump(function(PARENT, 'bootstrap')), dump(function(WORKER, 'bootstrap')))

