"""CPU rejection and source controls for E197 v2 native resource-only adapters.

No session or observer is minted here, and no private authority registry is
modified. Synthetic closed metadata is only inspected, never presented as
native evidence. Positive entry consumption, live readers and original-handle
publication are reserved for the separately bound one-attempt native harness.
No model, framework, scientific array or GPU is imported or executed.
"""
import ast
import builtins
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import types
import unittest
from unittest import mock

from assets import development_sampling_cpu_runtime_v1 as runtime
from assets import development_sampling_job_support_v1 as storage
from assets import development_sampling_live_journal_v2 as journal
from assets import development_sampling_live_monitor_v3 as frozen_monitor
from assets import development_sampling_live_monitor_v5 as live
from assets import development_sampling_live_native_session_v2 as sessions
from assets import development_sampling_native_custody_v3 as native
from assets import development_sampling_qpc_contract_v1 as qpc

ROOT = Path(__file__).absolute().parents[2]
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
ADAPTER_FILES = ('development_sampling_live_native_session_v2.py',
                 'development_sampling_live_monitor_v5.py',
                 'development_sampling_live_journal_v2.py')
ORIGINAL_IMPORT = builtins.__import__


def reject_heavy(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'numpy', 'models', 'datasets', 'utils',
                             'trainers', 'psutil', 'ctypes', '_winapi', 'subprocess'):
        raise AssertionError('No CPU control may import execution dependencies: ' + name)
    return ORIGINAL_IMPORT(name, *args, **kwargs)


@contextlib.contextmanager
def no_execution_io():
    """Canaries forbid operations; they never supply an observation or authority."""
    calls = []
    def denied(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError('Native, callback or file work before admission')
    targets = ((builtins, 'open'), (Path, 'open'), (Path, 'stat'), (Path, 'lstat'),
               (Path, 'mkdir'), (os, 'open'), (os, 'stat'), (os, 'lstat'),
               (os, 'write'), (os, 'fsync'), (os, 'fstat'),
               (qpc, 'clock_module'), (native, '_windows'),
               (runtime, 'load_psutil'), (runtime, 'recheck_runtime'))
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(builtins, '__import__', side_effect=reject_heavy))
        for owner, name in targets:
            stack.enter_context(mock.patch.object(owner, name, side_effect=denied))
        yield calls


def parsed(path):
    return ast.parse((ROOT / path).read_bytes(), filename=path)


def function(path, name, class_name=None):
    body = parsed(path).body
    if class_name is not None:
        body = next(node.body for node in body
                    if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def dump(node):
    return ast.dump(node, include_attributes=False)


def statements(source):
    return ast.parse(source).body


def declared_envelope():
    """Invented metadata plus three frozen declarations; no disk/native facts."""
    def binding(path):
        return dict(path=path, bytes=1, sha256='1' * 64)
    base = ROOT / '__e197_v2_declared_metadata_only__' / 'python.exe'
    profile = dict(schema=runtime.SCHEMA, fixture_only=True, execution_ready=False,
        base_executable=str(base), base_version=[3, 9, 13], launch_flags=['-I', '-S', '-B'],
        worker_creation_flags=12, child_creation_flags=8,
        venv_config_binding=binding(runtime.CONFIG_PATH),
        psutil_bindings=[binding(path) for path in sorted(runtime.MODULE_FILES.values())],
        image_bindings=[binding(path) for path in sorted((str(base), str(base.parent / 'python39.dll')))])
    runtime_bindings = sorted([profile['venv_config_binding'], *profile['psutil_bindings'],
                              *profile['image_bindings']], key=lambda row: row['path'])
    snapshot = dict(schema=runtime.SNAPSHOT_SCHEMA, profile=copy.deepcopy(profile), files=[
        dict(binding=row, path=row['path'], device=1, inode=index + 1, size=1, mtime_ns=1)
        for index, row in enumerate(runtime_bindings)])
    descriptor = dict(schema=qpc.SCHEMA, backend=qpc.BACKEND, host_id='2' * 64,
        boot_id='00000000-0000-0000-0000-000000000001', frequency_hz=10000000,
        owner_nonce='3' * 32, owner_pid=1, owner_create_time=1.0,
        owner_start_tick=100, owner_deadline_tick=9000000100, wall_seconds=900)
    frozen_bindings = {row['path']: row for row in
                       (native.HELPER_BINDING, native.CLOSE_BINDING, qpc.CLOCK_BINDING)}
    sources = [copy.deepcopy(frozen_bindings[path]) if path in frozen_bindings else binding(path)
               for path in sessions.SOURCE_PATHS]
    source_snapshot = [dict(binding=row, identity=dict(dev=1, inode=index + 1,
        size=row['bytes'], mtime_ns=1, ctime_ns=1)) for index, row in enumerate(sources)]
    owner = dict(pid=1, create_time=1.0, executable=str(base), parent_pid=0,
                 native_create_time_100ns=1)
    worker = dict(pid=os.getpid() + 1, create_time=2.0, executable=str(base), parent_pid=1,
                  native_create_time_100ns=2)
    return dict(schema=sessions.ENVELOPE_SCHEMA, descriptor=descriptor, owner=owner,
        worker=worker, caps=dict(CAPS), job_name='DUPLICATED_ORIGINAL_JOB_' + descriptor['owner_nonce'],
        command=[str(base), '-I', '-S', '-B', str(ROOT / sessions.WORKER_PATH), '--native-resource-worker'],
        source_bindings=sources, source_snapshot=source_snapshot, runtime_profile=profile,
        runtime_snapshot=snapshot, namespace=sessions.NAMESPACE, duplicate_job_handle=4,
        parent_entry_ack=dict(binding=binding(sessions.NAMESPACE + '/' + sessions.ACK_NAME),
            identity=dict(dev=1, inode=1, size=1, mtime_ns=1, ctime_ns=1)),
        **sessions.RIGHTS)


class SessionControls(unittest.TestCase):
    def test_opaque_session_and_observer_cannot_be_constructed_or_subclassed(self):
        with no_execution_io() as calls:
            for cls in (sessions.LiveNativeSession, sessions.NativeResourceObserver):
                child = type('ForgedChild', (cls,), {})
                for candidate in (cls, child):
                    with self.subTest(type_name=candidate.__name__), \
                         self.assertRaises(sessions.LiveNativeSessionError):
                        candidate()
            self.assertEqual(calls, [])

    def test_unregistered_session_tokens_fail_before_native_or_file_actions(self):
        forged = object.__new__(sessions.LiveNativeSession)
        fixture = types.SimpleNamespace(fixture_only=True, native_resource_ready=True)
        tokens = (None, True, dict(native_resource_ready=True), object(), fixture, forged)
        actions = (sessions.consume_session, sessions.require_session, sessions.worker_envelope,
                   sessions.receipt_session, sessions.close_session)
        with no_execution_io() as calls:
            for action in actions:
                for token in tokens:
                    with self.subTest(action=action.__name__, token_type=type(token).__name__), \
                         self.assertRaises(sessions.LiveNativeSessionError):
                        action(token)
            self.assertEqual(calls, [])

    def test_unregistered_observer_cannot_read_clock_rss_stop_or_descriptor(self):
        observer = object.__new__(sessions.NativeResourceObserver)
        with no_execution_io() as calls:
            for action in (observer.sample, observer.host_rss, observer.stop_requested,
                           lambda: observer.descriptor):
                with self.subTest(action=str(action)), self.assertRaises(sessions.LiveNativeSessionError):
                    action()
            self.assertEqual(calls, [])

    def test_closed_transport_metadata_is_pure_and_does_not_register_a_session(self):
        envelope = declared_envelope()
        original = copy.deepcopy(envelope)
        registry_sizes = (len(sessions._sessions), len(sessions._observers))
        with no_execution_io() as calls:
            inspected = sessions.validate_envelope(envelope)
            self.assertEqual(inspected, original)
            inspected['owner']['pid'] = 7
            self.assertEqual(envelope, original)
            for action in (sessions.consume_session, sessions.require_session):
                with self.assertRaises(sessions.LiveNativeSessionError):
                    action(envelope)
            with self.assertRaises(sessions.LiveNativeSessionError):
                sessions.issue_worker_session(envelope)
            self.assertEqual(calls, [])
        self.assertEqual((len(sessions._sessions), len(sessions._observers)), registry_sizes)

    def test_envelope_rejects_authority_claims_deadline_changes_and_source_identity_ambiguity(self):
        envelope = declared_envelope()
        cases = []
        for key, value in (('model_execution_authorized', True), ('model_calls', False),
                           ('gpu_capability_issued', True), ('reference_authority', True)):
            changed = copy.deepcopy(envelope); changed[key] = value; cases.append(changed)
        changed = copy.deepcopy(envelope); changed['descriptor']['owner_deadline_tick'] += 1; cases.append(changed)
        changed = copy.deepcopy(envelope); changed['source_snapshot'][0]['identity']['inode'] = 0; cases.append(changed)
        changed = copy.deepcopy(envelope); changed['parent_entry_ack']['identity']['inode'] = True; cases.append(changed)
        changed = copy.deepcopy(envelope); changed['duplicate_job_handle'] = True; cases.append(changed)
        changed = copy.deepcopy(envelope); changed['unknown_authority'] = False; cases.append(changed)
        with no_execution_io() as calls:
            for index, changed in enumerate(cases):
                with self.subTest(case=index), self.assertRaises(ValueError):
                    sessions.validate_envelope(changed)
            self.assertEqual(calls, [])

    def test_parent_issuer_rejects_unregistered_job_before_clock_or_raw_source_work(self):
        envelope = declared_envelope()
        fake_job_class = type('NativeJob', (), {'__module__': native.__name__})
        fake_process_class = type('Popen', (), {'__module__': 'subprocess'})
        descriptor = copy.deepcopy(envelope['descriptor'])
        descriptor['owner_pid'] = os.getpid()
        with no_execution_io() as calls:
            for job in (None, True, {}, fake_job_class(), object.__new__(native.NativeJob)):
                with self.subTest(job_type=type(job).__name__), self.assertRaises(ValueError):
                    sessions.issue_parent_session(job, fake_process_class(), descriptor,
                        command=envelope['command'], source_manifest=envelope['source_bindings'],
                        source_snapshot=envelope['source_snapshot'], runtime_profile=envelope['runtime_profile'],
                        runtime_snapshot=envelope['runtime_snapshot'], namespace=envelope['namespace'])
            self.assertEqual(calls, [])


class AdapterControls(unittest.TestCase):
    def test_monitor_subclass_constructor_refuses_before_session_receipt_consumption_or_io(self):
        actual = function('assets/development_sampling_live_monitor_v5.py', '__init__', 'Monitor')
        expected = statements("require(type(self) is Monitor, 'Exact canonical native Monitor constructor required')")[0]
        self.assertEqual(dump(actual.body[0]), dump(expected))
        class SubMonitor(live.Monitor):
            pass
        token = object.__new__(sessions.LiveNativeSession)
        callbacks = []
        def forbidden(*args, **kwargs):
            callbacks.append((args, kwargs))
            raise AssertionError('Subtype rejection must precede any session operation')
        with no_execution_io() as calls, \
             mock.patch.object(sessions, 'receipt_session', side_effect=forbidden), \
             mock.patch.object(sessions, 'consume_session', side_effect=forbidden), \
             mock.patch.object(sessions, 'require_session', side_effect=forbidden), \
             self.assertRaisesRegex(live.MonitorError, 'Exact canonical native Monitor constructor required'):
            SubMonitor(token)
        self.assertEqual(callbacks, [])
        self.assertEqual(calls, [])

    def test_journal_subclass_constructor_refuses_before_monitor_callbacks_or_directory_io(self):
        actual = function('assets/development_sampling_live_journal_v2.py', '__init__', 'Journal')
        expected = statements("require(type(self) is Journal, 'Exact canonical native metadata Journal constructor required')")[0]
        self.assertEqual(dump(actual.body[0]), dump(expected))
        class SubJournal(journal.Journal):
            pass
        monitor = object.__new__(live.Monitor)
        callbacks = []
        def forbidden(*args, **kwargs):
            callbacks.append((args, kwargs))
            raise AssertionError('Subtype rejection must precede Monitor callbacks')
        with no_execution_io() as calls, \
             mock.patch.object(live, 'require_monitor', side_effect=forbidden), \
             self.assertRaisesRegex(journal.JobSupportError, 'Exact canonical native metadata Journal constructor required'):
            SubJournal(monitor)
        self.assertEqual(callbacks, [])
        self.assertEqual(calls, [])

    def test_monitor_factory_rejects_unregistered_session_before_clock_and_callbacks(self):
        forged = object.__new__(sessions.LiveNativeSession)
        with no_execution_io() as calls:
            for token in (None, True, {}, types.SimpleNamespace(fixture_only=True), forged):
                with self.subTest(token_type=type(token).__name__), self.assertRaises(sessions.LiveNativeSessionError):
                    live.build_live_monitor(token)
            self.assertEqual(calls, [])

    def test_journal_factory_rejects_fake_or_fixture_monitor_before_directory_actions(self):
        forged = object.__new__(live.Monitor)
        with no_execution_io() as calls:
            for monitor in (None, True, {}, types.SimpleNamespace(fixture_only=True), forged):
                with self.subTest(monitor_type=type(monitor).__name__), self.assertRaises(live.MonitorError):
                    journal.build_live_journal(monitor)
            self.assertEqual(calls, [])

    def test_unregistered_monitor_check_and_action_refuse_before_any_operation(self):
        monitor = object.__new__(live.Monitor)
        operations = []
        with no_execution_io() as calls:
            for action in (lambda: monitor.check('forged'),
                           lambda: monitor.action('forged', lambda: operations.append('entered'))):
                with self.assertRaises(live.MonitorError):
                    action()
            self.assertEqual(operations, [])
            self.assertEqual(calls, [])

    def test_resource_only_monitor_forbids_model_hook_forward_and_cleanup_before_callbacks(self):
        monitor = object.__new__(live.Monitor)
        touched = []
        class ModelCanary:
            def __getattribute__(self, name):
                touched.append(name)
                raise AssertionError('No model inspection in resource-only scope')
        model = ModelCanary()
        operations = (lambda: monitor.before_forward(model, ()),
            lambda: monitor.bind_registered_model_hook(model, model),
            lambda: monitor.register_model_hook(model), lambda: monitor.register_pre_hook(model),
            lambda: monitor.begin_cleanup(model, model), lambda: monitor.detach_removed_hook(model, model),
            lambda: monitor.finish_cleanup(True),
            lambda: monitor.close_registered_backend(model, model, lambda: touched.append('cleanup')))
        with no_execution_io() as calls:
            for index, action in enumerate(operations):
                with self.subTest(entry=index), self.assertRaisesRegex(live.MonitorError, 'Native resource-only'):
                    action()
            self.assertEqual(touched, [])
            self.assertEqual(calls, [])

    def test_native_journal_forbids_scientific_window_chain_and_array_entry_before_actions(self):
        target = object.__new__(journal.Journal)
        sentinel = object()
        with no_execution_io() as calls:
            for action in (lambda: target.array('normalized_outputs.npz', sentinel),
                           lambda: target.begin_window(sentinel),
                           lambda: target.complete_window(1, sentinel, sentinel, 1.0, 200),
                           lambda: target.complete_chain(sentinel, sentinel)):
                with self.assertRaisesRegex(journal.JobSupportError, 'Native resource-only'):
                    action()
            self.assertEqual(calls, [])

    def test_metadata_publication_rejects_research_name_payload_or_authority_before_monitor_actions(self):
        target = object.__new__(journal.Journal)
        callbacks = []
        target.monitor = types.SimpleNamespace(check=lambda *args: callbacks.append(args))
        with no_execution_io() as calls:
            # A valid basename and ordinary value must still reject the forged
            # Journal before frozen json encoding can call its fake Monitor.
            with self.assertRaises(journal.JobSupportError):
                target.json(journal.PUBLICATION_NAME, {})
            with self.assertRaises(journal.JobSupportError):
                target.receipt()
            for name, value in (('model_identity_before.json', {}),
                                ('window_001_started.json', {}),
                                (journal.PUBLICATION_NAME, {'execution_ready': True}),
                                (journal.PUBLICATION_NAME, {'reference_authority_issued': True})):
                with self.subTest(name=name, value=value), self.assertRaises(journal.JobSupportError):
                    target.json(name, value)
            for name, payload in ((journal.PUBLICATION_NAME, b'{}\n'),
                                  (journal.PUBLICATION_NAME, b'PK\x03\x04'),
                                  ('normalized_outputs.npz', b'{}\n'),
                                  (journal.PUBLICATION_NAME, b'x' * (storage.MAX_JSON_BYTES + 1))):
                with self.subTest(name=name, bytes=len(payload)), self.assertRaises(journal.JobSupportError):
                    target.publish(name, payload)
            self.assertEqual(callbacks, [])
            self.assertEqual(calls, [])

    def test_readers_provenance_and_publication_io_have_no_instance_or_constructor_replacement(self):
        monitor = object.__new__(live.Monitor)
        target = object.__new__(journal.Journal)
        with no_execution_io() as calls:
            for obj, names in ((monitor, ('fixture_only', 'sample_reader', 'stop_reader',
                                         'host_rss_reader', 'resource_reader')),
                               (target, ('fixture_only', 'io_writer', 'io_fsync', 'io_open', 'sleep', 'windows'))):
                for name in names:
                    with self.subTest(property=name), self.assertRaises(AttributeError):
                        setattr(obj, name, lambda: None)
            for action in (lambda: live.Monitor(None, sample_reader=lambda: None),
                           lambda: live.Monitor(None, diagnostic_wall_seconds=900),
                           lambda: journal.Journal(None, io_writer=lambda: None),
                           lambda: journal.Journal(None, directory=ROOT)):
                with self.assertRaises(TypeError):
                    action()
            self.assertEqual(calls, [])


class SourceControls(unittest.TestCase):
    def test_original_resource_checks_and_same_handle_storage_are_inherited_exactly(self):
        for name in ('check', 'action', 'reserve_export', 'remaining_seconds',
                     '_checked_sample', '_checked_stop', '_guarded', '_collect_events', '_remember'):
            with self.subTest(method=name):
                self.assertIs(getattr(live.Monitor, name), getattr(frozen_monitor.Monitor, name))
        self.assertIs(journal.Journal._same_io, storage.Journal._same_io)
        publishing = function('assets/development_sampling_live_journal_v2.py', 'publish', 'Journal')
        directory = function('assets/development_sampling_live_journal_v2.py', '_directory_check', 'Journal')
        self.assertEqual(dump(publishing.body[-1]), dump(statements('return super().publish(name, payload)')[0]))
        self.assertEqual(dump(directory.body[-1]), dump(statements('return super()._directory_check()')[0]))
        for name, original in (('io_writer', 'os.write'), ('io_fsync', 'os.fsync'),
                               ('io_open', 'os.open'), ('sleep', 'time.sleep')):
            actual = function('assets/development_sampling_live_journal_v2.py', name, 'Journal')
            self.assertEqual(dump(actual.body[-1]), dump(statements('return ' + original)[0]))

    def test_actual_constructors_gate_first_and_keep_original_deadline_without_fixture_initialization(self):
        monitor = function('assets/development_sampling_live_monitor_v5.py', '__init__', 'Monitor')
        prefix = statements('''require(type(self) is Monitor, 'Exact canonical native Monitor constructor required')
from assets import development_sampling_live_native_session_v2 as native
require(native.receipt_session(session)['role'] == 'WORKER',
        'Actual worker native session required before its entry is consumed')
observer = native.consume_session(session)
require(native.require_session(session) is observer,
        'Canonical consumed native session and stable observer required')
''')
        self.assertEqual([dump(node) for node in monitor.body[:len(prefix)]], [dump(node) for node in prefix])
        assignments = {dump(node.targets[0]): dump(node.value) for node in monitor.body
                       if isinstance(node, ast.Assign) and len(node.targets) == 1}
        deadline_target = statements('self._diagnostic_deadline_tick = None')[0].targets[0]
        self.assertEqual(assignments[dump(deadline_target)],
                         dump(ast.parse("descriptor['owner_deadline_tick']", mode='eval').body))
        target = function('assets/development_sampling_live_journal_v2.py', '__init__', 'Journal')
        expected_journal = statements('''require(type(self) is Journal, 'Exact canonical native metadata Journal constructor required')
observer = live.require_monitor(monitor)
''')
        self.assertEqual([dump(node) for node in target.body[:len(expected_journal)]],
                         [dump(node) for node in expected_journal])
        for constructor in (monitor, target):
            for node in ast.walk(constructor):
                self.assertFalse(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                                 and node.func.attr == '__init__', 'No fixture constructor followed by provenance changes')

    def test_original_caps_and_describe_do_not_claim_any_execution_or_reference_authority(self):
        with no_execution_io() as calls:
            for module in (sessions, live, journal):
                description = module.describe()
                self.assertEqual(description['resource_caps'], CAPS)
                self.assertFalse(description['native_resource_ready'])
                self.assertFalse(description['model_execution_authorized'])
                self.assertEqual(description['model_calls'], 0)
                self.assertFalse(description['arrays_decoded'])
                for name in ('gpu_capability_issued', 'reference_authority_issued', 'reference_authority',
                             'actual_authority', 'actual_ready', 'execution_ready'):
                    if name in description:
                        self.assertIs(description[name], False)
            self.assertEqual(live.PARENT_SEAL_RESERVATION_BYTES, 256 << 10)
            self.assertEqual(calls, [])

    def test_default_source_execution_and_describe_do_not_open_files_or_import_native_frameworks(self):
        for name in ADAPTER_FILES:
            path = ROOT / 'assets' / name
            source = path.read_bytes()
            namespace = {'__name__': 'e197_v2_default_source_control', '__file__': str(path)}
            with self.subTest(file_name=name), no_execution_io() as calls:
                exec(compile(source, str(path), 'exec'), namespace)
                description = namespace['describe']()
                self.assertFalse(description['native_resource_ready'])
                self.assertFalse(description['model_execution_authorized'])
                self.assertEqual(description['model_calls'], 0)
                self.assertEqual(calls, [])

    def test_parent_and_worker_initial_raw_bootstrap_are_ast_identical(self):
        parent = function('assets/development_sampling_live_native_monitor_parent_v2.py', 'bootstrap')
        worker = function('assets/development_sampling_live_native_monitor_worker_v2.py', 'bootstrap')
        self.assertEqual(dump(parent), dump(worker))
        bootstrap = parsed('assets/development_sampling_live_native_monitor_bootstrap_v2.py')
        initialized_names = []
        for node in ast.walk(bootstrap):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute) \
                            and isinstance(target.value.value, ast.Name) and target.value.value.id == 'sys' \
                            and target.value.attr == 'modules' and isinstance(target.slice, ast.Constant):
                        initialized_names.append(target.slice.value)
        self.assertEqual(initialized_names, ['assets'])


if __name__ == '__main__':
    unittest.main()
