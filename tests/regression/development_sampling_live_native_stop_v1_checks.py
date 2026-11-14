"""Ten new CPU controls for E198 owned STOP; no previous suite is repeated.

Private weak-registry examples below are synthetic, process-local metadata
fixtures. All native dependencies are None or denial stubs. They never call
an issuer, consume a native entry, instantiate Monitor/Journal, or save an
actual receipt. Actor controls inspect AST or run pure functions only.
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
import os
from pathlib import Path
import subprocess
import stat
import sys
import types
import unittest
import uuid
from unittest import mock

from assets import development_sampling_live_native_session_v4 as sessions

ROOT = Path(__file__).absolute().parents[2]
PARENT = 'assets/development_sampling_live_native_stop_parent_v1.py'
WORKER = 'assets/development_sampling_live_native_stop_worker_v1.py'
DRIVER = 'assets/probe_development_sampling_live_native_stop_v1.py'
BOOTSTRAP = 'assets/development_sampling_live_native_stop_bootstrap_v1.py'
ORIGINAL_IMPORT = builtins.__import__
# Preload actor stdlib dependencies before installing action canaries. Cold
# stdlib imports are outside the measured actor-action boundary; no issuer,
# native reader, model, or research entry is called by these imports.
OWNER = dict(owner_nonce='a' * 32, owner_pid=1337,
             owner_native_create_time_100ns=134000000000000001)


def metadata():
    return dict(schema=sessions.STOP_SCHEMA, **OWNER, stop=True)


def sample(tick):
    return dict(backend='WINDOWS_QPC_RAW_V1', host_id='b' * 64,
                boot_id='synthetic-boot-metadata', frequency_hz=100, tick=tick)


@contextlib.contextmanager
def no_execution_io():
    calls = []
    def denied(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError('CPU metadata control entered native/file/process work')
    def imports(name, *args, **kwargs):
        if name.split('.')[0] in {'torch', 'numpy', 'models', 'datasets', 'utils',
                                 'trainers', 'psutil', 'ctypes', '_winapi'}:
            raise AssertionError('Execution dependency imported: ' + name)
        return ORIGINAL_IMPORT(name, *args, **kwargs)
    targets = ((builtins, 'open'), (Path, 'open'), (Path, 'stat'), (Path, 'lstat'),
               (Path, 'mkdir'), (os, 'open'), (os, 'stat'), (os, 'lstat'),
               (os, 'write'), (os, 'fsync'), (os, 'fstat'), (os, 'rename'), (os, 'replace'),
               (subprocess, 'Popen'), (subprocess, 'run'),
               (sessions, '_native'), (sessions, '_qpc'), (sessions, '_runtime'))
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(builtins, '__import__', side_effect=imports))
        for owner, name in targets:
            stack.enter_context(mock.patch.object(owner, name, side_effect=denied))
        yield calls


@contextlib.contextmanager
def synthetic_record(role='WORKER', consumed=True):
    """No native issuer is used; remove both private rows even on failure."""
    token = object.__new__(sessions.LiveNativeSession)
    observer = object.__new__(sessions.NativeResourceObserver)
    context = dict(descriptor=dict(owner_nonce=OWNER['owner_nonce']),
        owner=dict(pid=OWNER['owner_pid'],
                   native_create_time_100ns=OWNER['owner_native_create_time_100ns']))
    record = sessions._record(role, context, None, None, None, sample(10), None, None)
    record.update(consumed=consumed, observer=observer)
    sessions._sessions[token] = record
    sessions._observers[observer] = token
    try:
        yield token, observer, record
    finally:
        sessions._observers.pop(observer, None)
        sessions._sessions.pop(token, None)


def parsed(path):
    return ast.parse((ROOT / path).read_bytes(), filename=path)


def function(path, name):
    return next(n for n in parsed(path).body if isinstance(n, ast.FunctionDef) and n.name == name)


def dump(node):
    return ast.dump(node, include_attributes=False)


def actor_namespace(path):
    source = (ROOT / path).read_bytes()
    namespace = {'__name__': 'e198_cpu_metadata_source', '__file__': str(ROOT / path)}
    with no_execution_io() as calls:
        exec(compile(source, str(ROOT / path), 'exec'), namespace)
        if calls:
            raise AssertionError('Default actor source performed execution work')
    return namespace


def stopped_worker_metadata():
    """Invented closed metadata for a pure classifier, never an actual ACK."""
    descriptor = dict(sample(10), owner_nonce=OWNER['owner_nonce'],
        owner_start_tick=10, owner_deadline_tick=90010)
    descriptor.pop('tick')
    raw = (json.dumps(metadata(), sort_keys=True, separators=(',', ':')) + '\n').encode()
    path = sessions.NAMESPACE + '/' + sessions.STOP_NAME
    stop = dict(role='WORKER', path=path,
        binding=dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
        identity=dict(dev=1, inode=2, size=len(raw), mtime_ns=3, ctime_ns=4),
        validated_metadata=metadata(), before_sample=sample(20), observed_sample=sample(30))
    query = dict(role='WORKER', original_handle=4, closed=True, close_attempted=True,
        before_query_checked=True, close_handle_checked=True, duplicate_handle_closed=True,
        invalid_handle_observed=True, flags_before=0, invalid_handle_error=6,
        secondary_failures=[])
    session = dict(role='WORKER', consumed=True, closed=True, close_attempted=True,
        stop_observed=True, stop_observation=stop, close_receipt=query, failure=None,
        context=dict(descriptor=descriptor, duplicate_job_handle=4,
            owner=dict(pid=OWNER['owner_pid'],
                       native_create_time_100ns=OWNER['owner_native_create_time_100ns'])))
    return dict(status='PASS_NATIVE_OWNED_STOP_DIAGNOSTIC_WORKER',
        execution_outcome='STOPPED_BY_OWNED_REQUEST', scientific_completion=False,
        stop_phase='STOP_OBSERVED', errors=[], descriptor=descriptor,
        observed_stop=dict(reason='OWNED_STOP', same_monitor_primary_failure=True,
                          failure=dict(type='ResourceStop', message='OWNED_STOP')),
        blocked_action=dict(attempts=1, callback_entries=0, same_primary_failure=True),
        monitor=dict(fixture_only=False, primary_failure=dict(type='ResourceStop', message='OWNED_STOP'),
                     entered_field_calls=0, secondary_failures=[],
                     last_stop_observation=True),
        session=session, query_close=query, stop_observation=stop,
        before_forward_calls=0, actual_gpu_launches=0, model_calls=0, optimizer_updates=0,
        scientific_arrays_decoded=False, cuda_observed=False)


class StopMetadataControls(unittest.TestCase):
    def test_owned_stop_issuer_rejects_unregistered_tokens_before_any_io(self):
        unregistered = object.__new__(sessions.LiveNativeSession)
        with no_execution_io() as calls, mock.patch.object(sessions, '_live_check') as live_check:
            for token in ({'stop': True}, True, object(), unregistered):
                with self.subTest(token_type=type(token).__name__):
                    with self.assertRaises(sessions.LiveNativeSessionError):
                        sessions.owned_stop_metadata(token)
            live_check.assert_not_called()
            self.assertEqual(calls, [])

    def test_synthetic_parent_metadata_requires_consumption_and_is_single_attempt(self):
        for role, consumed in (('WORKER', True), ('PARENT', False)):
            with synthetic_record(role, consumed) as (token, _, record), no_execution_io() as calls:
                with mock.patch.object(sessions, '_live_check') as live_check:
                    with self.assertRaises(sessions.LiveNativeSessionError):
                        sessions.owned_stop_metadata(token)
                    live_check.assert_not_called()
                    self.assertFalse(record['owned_stop_metadata_attempted'])
                    self.assertEqual(calls, [])
        with synthetic_record('PARENT') as (token, _, record), no_execution_io() as calls:
            with mock.patch.object(sessions, '_live_check', return_value=sample(20)) as live_check:
                value = sessions.owned_stop_metadata(token)
                self.assertEqual(value, metadata())
                self.assertEqual(set(value), {'schema', 'owner_nonce', 'owner_pid',
                    'owner_native_create_time_100ns', 'stop'})
                with self.assertRaises(sessions.LiveNativeSessionError):
                    sessions.owned_stop_metadata(token)
                live_check.assert_called_once_with(record)
                self.assertEqual(calls, [])
        failure = ValueError('synthetic native validation refusal')
        with synthetic_record('PARENT') as (token, _, record), no_execution_io() as calls:
            with mock.patch.object(sessions, '_live_check', side_effect=failure) as live_check:
                with self.assertRaises(ValueError) as caught:
                    sessions.owned_stop_metadata(token)
                self.assertIs(caught.exception, failure)
                first = copy.deepcopy(record['failure'])
                with self.assertRaises(sessions.LiveNativeSessionError):
                    sessions.owned_stop_metadata(token)
                live_check.assert_called_once_with(record)
                self.assertEqual(record['failure'], first)
                self.assertFalse(record['valid'])
                self.assertEqual(calls, [])

    def test_five_field_stop_validator_rejects_foreign_owner_boolean_and_duplicate_metadata(self):
        before = (len(sessions._sessions), len(sessions._observers))
        with no_execution_io() as calls:
            original = metadata()
            value = sessions.validate_owned_stop_metadata(original, **OWNER)
            self.assertEqual(value, original)
            self.assertIsNot(value, original)
            bad_values = [dict(original, owner_nonce='c' * 32), dict(original, owner_pid=1338),
                dict(original, owner_pid=True),
                dict(original, owner_native_create_time_100ns=OWNER['owner_native_create_time_100ns'] + 1),
                dict(original, owner_native_create_time_100ns=True), dict(original, stop=1),
                dict(original, schema='foreign_stop_schema'), dict(original, extra=True)]
            for bad in bad_values:
                with self.subTest(fields=bad):
                    with self.assertRaises(sessions.LiveNativeSessionError):
                        sessions.validate_owned_stop_metadata(bad, **OWNER)
            duplicate = ('{"schema":' + json.dumps(sessions.STOP_SCHEMA)
                         + ',"schema":' + json.dumps(sessions.STOP_SCHEMA) + '}').encode()
            with self.assertRaises(sessions.LiveNativeSessionError):
                sessions.strict_json(duplicate)
            self.assertEqual(calls, [])
        self.assertEqual((len(sessions._sessions), len(sessions._observers)), before)

    def test_synthetic_stop_observation_binds_raw_metadata_identity_samples_and_stays_sticky(self):
        raw = (json.dumps(metadata(), sort_keys=True, separators=(',', ':')) + '\n').encode()
        original_identity = dict(dev=1, inode=2, size=len(raw), mtime_ns=3, ctime_ns=4)
        with synthetic_record() as (token, observer, record), no_execution_io() as calls:
            count = [0]
            def observe(value):
                self.assertIs(value, observer)
                count[0] += 1
                record['last_sample'] = sample(20 if count[0] == 1 else 40)
                return copy.deepcopy(record['last_sample'])
            def read(path, **kwargs):
                self.assertEqual(path, sessions.ROOT / sessions.NAMESPACE / sessions.STOP_NAME)
                self.assertIs(kwargs['record'], record)
                record['last_sample'] = sample(30)
                return raw, copy.deepcopy(original_identity), hashlib.sha256(raw).hexdigest()
            with mock.patch.object(sessions, '_observe', side_effect=observe), \
                    mock.patch.object(sessions, '_read', side_effect=read) as reader, \
                    mock.patch.object(Path, 'lstat', return_value=object()) as lstat:
                self.assertIs(observer.stop_requested(), True)
                evidence = copy.deepcopy(record['stop_observation'])
                self.assertEqual(evidence, dict(role='WORKER',
                    path=sessions.NAMESPACE + '/' + sessions.STOP_NAME,
                    binding=dict(path=sessions.NAMESPACE + '/' + sessions.STOP_NAME,
                                 bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
                    identity=original_identity, validated_metadata=metadata(),
                    before_sample=sample(20), observed_sample=sample(30)))
                self.assertIs(observer.stop_requested(), True)
                reader.assert_called_once()
                lstat.assert_called_once()
                receipt = sessions.receipt_session(token)
                self.assertEqual(receipt['stop_observation'], evidence)
                receipt['stop_observation']['identity']['inode'] = 99
                self.assertEqual(record['stop_observation'], evidence)
                self.assertEqual(calls, [])

    def test_malformed_stop_preserves_first_failure_and_blocks_any_later_read(self):
        originals = (json.dumps(dict(metadata(), owner_nonce='d' * 32)).encode(),
                     b'{"schema":"one","schema":"two"}')
        for raw in originals:
            with self.subTest(raw=raw), synthetic_record() as (_, observer, record), no_execution_io() as calls:
                with mock.patch.object(sessions, '_observe', return_value=sample(20)), \
                        mock.patch.object(sessions, '_read', return_value=(raw, {}, hashlib.sha256(raw).hexdigest())) as reader, \
                        mock.patch.object(Path, 'lstat', return_value=object()):
                    with self.assertRaises(sessions.LiveNativeSessionError):
                        observer.stop_requested()
                    first = copy.deepcopy(record['failure'])
                    self.assertIsNotNone(first)
                    self.assertFalse(record['valid'])
                    self.assertFalse(record['stop_observed'])
                    self.assertIsNone(record['stop_observation'])
                    with self.assertRaises(sessions.LiveNativeSessionError):
                        observer.stop_requested()
                    reader.assert_called_once()
                    self.assertEqual(record['failure'], first)
                    self.assertEqual(calls, [])


class StopActorControls(unittest.TestCase):
    def test_worker_publishes_before_ready_and_stop_then_checks_one_blocked_action_without_more_journal_io(self):
        run = function(WORKER, 'run')
        main = next(n for n in run.body if isinstance(n, ast.Try) and n.finalbody)
        calls = [n for n in ast.walk(main) if isinstance(n, ast.Call)]
        publication = [n for n in calls if ast.unparse(n.func) == 'journal.json']
        readiness = [n for n in calls if ast.unparse(n.func) == 'publish_ready']
        self.assertEqual(len(publication), 1)
        self.assertEqual(len(readiness), 1)
        loop = next(n for n in main.body if isinstance(n, ast.While))
        self.assertLess(publication[0].lineno, readiness[0].lineno)
        self.assertLess(readiness[0].lineno, loop.lineno)
        forbidden = {'journal.json', 'journal.publish', 'journal.array',
                     'journal.begin_window', 'journal.complete_window', 'monitor.before_forward'}
        self.assertFalse(any(ast.unparse(n.func) in forbidden for n in ast.walk(loop)
                             if isinstance(n, ast.Call)))
        caught = next(n for n in loop.body if isinstance(n, ast.Try))
        handler = caught.handlers[0]
        gate = ast.parse("type(error) is not live.ResourceStop or error.reason != 'OWNED_STOP'", mode='eval').body
        self.assertEqual(dump(handler.body[0].test), dump(gate))
        self.assertEqual(dump(handler.body[0].body[0]), dump(ast.parse('raise').body[0]))
        sentinel = next(n for n in handler.body if isinstance(n, ast.FunctionDef) and n.name == 'sentinel')
        expected = ast.parse("""blocked_action['callback_entries'] += 1
raise RuntimeError('STOP sentinel callback must not enter')
""").body
        self.assertEqual([dump(n) for n in sentinel.body], [dump(n) for n in expected])
        action = [n for n in ast.walk(handler) if isinstance(n, ast.Call)
                  and ast.unparse(n.func) == 'monitor.action']
        self.assertEqual(len(action), 1)
        self.assertEqual(dump(action[0]), dump(ast.parse(
            "monitor.action('blocked_after_original_owned_stop', sentinel)").body[0].value))
        self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                             and n.func.id == 'sentinel' for n in ast.walk(handler)))
        expected_sticky = ast.parse("blocked_action['callback_entries'] == 0 and blocked_action['same_primary_failure'] and monitor.primary_failure is error", mode='eval').body
        self.assertTrue(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                            and n.func.id == 'require' and n.args
                            and dump(n.args[0]) == dump(expected_sticky) for n in ast.walk(handler)))
        closes = [n for n in ast.walk(ast.Module(body=main.finalbody, type_ignores=[]))
                  if isinstance(n, ast.Call) and ast.unparse(n.func) == 'sessions.close_session']
        self.assertEqual(len(closes), 1)
        self.assertEqual(dump(closes[0]), dump(ast.parse('sessions.close_session(token)').body[0].value))

    def test_cooperative_deadline_uses_original_pre_stop_sample_and_never_extends_original_cap(self):
        parent = actor_namespace(PARENT)
        deadline = parent['cooperative_deadline']
        before = sample(100)
        with no_execution_io() as calls:
            self.assertEqual(deadline(before, 10000), 600)
            self.assertEqual(deadline(before, 350), 350)
            self.assertEqual(before, sample(100))
            for invalid, original in ((dict(before, tick=True), 10000),
                                      (dict(before, frequency_hz=True), 10000),
                                      (before, True), (before, 100)):
                with self.subTest(sample=invalid, original=original):
                    with self.assertRaises(ValueError):
                        deadline(invalid, original)
            self.assertEqual(calls, [])
        actual = function(PARENT, 'cooperative_deadline')
        expected = ast.parse("min(original_diag_deadline, sample['tick'] + 5 * sample['frequency_hz'])", mode='eval').body
        self.assertEqual(dump(actual.body[-1].value), dump(expected))

    def test_parent_atomic_publication_anchors_five_seconds_before_io_and_checks_terminal_exit(self):
        run = function(PARENT, 'run')
        publisher = next(n for n in run.body if isinstance(n, ast.FunctionDef) and n.name == 'publish_fixed')
        expected = ast.parse("""stop_publication = facts
facts['before_sample'] = sample('owned_stop_publish_before')
facts['cooperative_deadline_tick'] = cooperative_deadline(facts['before_sample'], min(deadline, descriptor['owner_deadline_tick']))
""").body
        anchor = next(n for n in publisher.body if isinstance(n, ast.If)
                      and any(isinstance(v, ast.Assign)
                              and "cooperative_deadline_tick" in ast.unparse(v.targets[0])
                              for v in n.body))
        self.assertEqual([dump(n) for n in anchor.body], [dump(n) for n in expected])
        calls = [n for n in ast.walk(publisher) if isinstance(n, ast.Call)]
        opening = next(n for n in calls if ast.unparse(n.func) == 'pending.open')
        self.assertEqual(dump(opening.args[0]), dump(ast.Constant('xb')))
        fsync = next(n for n in calls if ast.unparse(n.func) == 'os.fsync')
        rename = next(n for n in calls if ast.unparse(n.func) == 'os.rename')
        self.assertEqual(dump(rename), dump(ast.parse('os.rename(pending, final)').body[0].value))
        self.assertFalse(any(ast.unparse(n.func) == 'os.replace' for n in calls))
        self.assertLess(anchor.lineno, opening.lineno)
        self.assertLess(opening.lineno, fsync.lineno)
        self.assertLess(fsync.lineno, rename.lineno)
        test = ast.parse('process.poll() is None', mode='eval').body
        loop = next(n for n in ast.walk(run) if isinstance(n, ast.While) and dump(n.test) == dump(test))
        def conditions(nodes):
            return [n.args[0] for n in nodes if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == 'require' and n.args]
        during = ast.parse("current['tick'] < stop_publication['cooperative_deadline_tick']", mode='eval').body
        after = ast.parse("worker_exit_observed_sample['tick'] < stop_publication['cooperative_deadline_tick']", mode='eval').body
        self.assertIn(dump(during), [dump(n) for n in conditions(ast.walk(loop))])
        terminal = [n for n in ast.walk(run) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == 'require'
                    and n.args and dump(n.args[0]) == dump(after)]
        self.assertEqual(len(terminal), 1)
        self.assertGreater(terminal[0].lineno, loop.end_lineno)
        completion = [n for n in ast.walk(run) if isinstance(n, ast.Call)
                      and ast.unparse(n.func) == 'validate_stop_completion']
        self.assertEqual(len(completion), 1)
        self.assertEqual(dump(completion[0]), dump(ast.parse('validate_stop_completion(worker_done)').body[0].value))
        capture = next(n for n in ast.walk(run) if isinstance(n, ast.Call)
                       and dump(n) == dump(ast.parse("capture_metadata(OUT / 'worker_done_v1.json')").body[0].value))
        self.assertLess(loop.end_lineno, terminal[0].lineno)
        self.assertLess(terminal[0].lineno, capture.lineno)
        self.assertLess(capture.lineno, completion[0].lineno)

    def test_completion_classifier_requires_owned_stop_zero_entry_no_errors_and_checked_query_cleanup(self):
        parent = actor_namespace(PARENT)
        validate = parent['validate_stop_completion']
        value = stopped_worker_metadata()
        before = copy.deepcopy(value)
        with no_execution_io() as calls:
            result = validate(value)
            self.assertEqual(result, dict(status='EXPECTED_OWNED_STOP_METADATA_VERIFIED',
                expected_stop_verified=True, actual_authority=False, scientific_completion=False))
            self.assertEqual(value, before)
            variants = []
            for path, replacement in ((('errors',), [dict(type='ValueError', message='unexpected')]),
                (('before_forward_calls',), 1),
                (('observed_stop', 'reason'), 'HOST_RSS_LIMIT'),
                (('blocked_action', 'callback_entries'), 1),
                (('blocked_action', 'attempts'), True),
                (('query_close', 'closed'), False),
                (('query_close', 'invalid_handle_error'), 0),
                (('query_close', 'original_handle'), 5),
                (('session', 'consumed'), False),
                (('session', 'failure'), dict(type='ValueError', message='unexpected')),
                (('monitor', 'fixture_only'), True),
                (('monitor', 'secondary_failures'), [dict(type='ValueError', message='unexpected')]),
                (('stop_observation', 'validated_metadata', 'owner_pid'), True),
                (('stop_observation', 'identity', 'size'), 999),
                (('stop_observation', 'observed_sample', 'host_id'), 'foreign-host')):
                candidate = copy.deepcopy(value)
                target = candidate
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = replacement
                variants.append((path, candidate))
            missing = copy.deepcopy(value)
            missing.pop('query_close')
            variants.append((('missing_query_close',), missing))
            for path, candidate in variants:
                with self.subTest(path=path):
                    with self.assertRaises(ValueError):
                        validate(candidate)
            self.assertEqual(calls, [])

    def test_new_stop_sources_and_describe_never_implicitly_execute_native_or_file_actions(self):
        files = ('assets/development_sampling_live_native_session_v4.py',
                 BOOTSTRAP, PARENT, WORKER, DRIVER)
        for path in files:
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
                    except SystemExit as exit_code:
                        self.assertEqual(exit_code.code, expected)
                    else:
                        self.assertEqual(expected, 0)
                    self.assertEqual(calls, [])
                if expected == 0:
                    value = json.loads(output.getvalue())
                    self.assertEqual(value['actual_gpu_launches'], 0)
                    self.assertEqual(value['model_calls'], 0)
                    self.assertFalse(value['execution_ready'])
