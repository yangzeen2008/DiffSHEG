"""CPU-only STOP contract, forged-entry rejection and explicit scripted IO.

No native registry is populated or patched. No native API, real file publication,
process/model/GPU work or frozen actor entry runs. Root owns fresh test execution.
"""
import ast
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest import mock
from types import SimpleNamespace

from assets import development_sampling_owned_stop_v1 as stop
from assets import development_sampling_native_custody_v3 as native
from assets import development_sampling_qpc_contract_v1 as qpc

CASE_FACTS = {}


def saved(case, **facts):
    CASE_FACTS[case] = dict(synthetic_only=True, actual_authority=False, native_calls=0,
                          CPU_control_only=True, can_launch=False, physical_resource_release_certified=False,
                          process_launches=0, model_calls=0, gpu_calls=0, gpu_queries=0,
                          optimizer_updates=0, native_registry_modified=False, **facts)


def owner_fixture():
    descriptor = dict(schema='development_sampling_owned_qpc_clock_v1', backend='WINDOWS_QPC_RAW_V1',
        host_id='a' * 64, boot_id='00000000-0000-0000-0000-000000000001', frequency_hz=10,
        owner_nonce='b' * 32, owner_pid=1, owner_create_time=10., owner_start_tick=100,
        owner_deadline_tick=9100, wall_seconds=900)
    owner = dict(pid=1, create_time=10., executable='SCRIPTED/python.exe', parent_pid=2,
                 native_create_time_100ns=101)
    payload = dict(schema=stop.STOP_SCHEMA, owner_nonce=descriptor['owner_nonce'], owner_pid=1,
                   owner_native_create_time_100ns=101, stop=True)
    return descriptor, owner, payload


class ScriptedIO:
    def __init__(self, raw):
        self.raw = raw; self.pending = None; self.final = None; self.trace = []; self.checks = 0
        self.failures = {}; self.after_veto = None; self.exported = 0
        self.identity = dict(device=1, inode=2, size=len(raw), mtime_ns=3, ctime_ns=4)
        self.final_identity = dict(self.identity, ctime_ns=5)

    def call(self, name, operation):
        self.trace.append(name)
        if name in self.failures:
            raise self.failures[name]
        return operation()

    def check(self):
        self.checks += 1
        if self.after_veto is not None and self.checks == self.after_veto[0]:
            raise self.after_veto[1]

    def write(self, raw):
        def operation():
            if self.pending is not None:
                raise FileExistsError('SCRIPTED exclusive pending already exists')
            self.pending = raw
            self.trace.append('xb_write_flush_fsync_SCRIPTED')
            if 'fsync' in self.failures:
                raise self.failures['fsync']
            return copy.deepcopy(self.identity)
        return self.call('write_pending', operation)

    def rename(self):
        def operation():
            if self.final is not None:
                raise FileExistsError('SCRIPTED final name already exists')
            self.final, self.pending = self.pending, None
        return self.call('rename_nonreplace_SCRIPTED', operation)

    def operations(self):
        return dict(final_absent=lambda: self.call('final_absent', lambda: self.final is None),
            export_bytes=lambda: self.call('export_bytes', lambda: self.exported), write_pending=self.write,
            read_pending=lambda: self.call('read_pending', lambda: dict(raw=self.pending, identity=copy.deepcopy(self.identity))),
            rename=self.rename,
            read_final=lambda: self.call('read_final', lambda: dict(raw=self.final, identity=copy.deepcopy(self.final_identity))))

    def publish(self):
        return stop._publish_once(self.raw, check=self.check, operations=self.operations())


class OwnedStopChecks(unittest.TestCase):
    def test_01_exact_five_field_actor_contract(self):
        descriptor, owner, payload = owner_fixture()
        result = stop.consume_stop_payload(json.dumps(payload).encode(), descriptor=descriptor, owner=owner)
        self.assertEqual(result['value'], payload)
        self.assertTrue(result['metadata_only'])
        self.assertFalse(result['native_authority_issued'])
        self.assertFalse(result['cleanup_authority_issued'])
        root = Path(__file__).absolute().parents[2]
        actor_sets = []
        for path in ('assets/development_sampling_native_model_init_bootstrap_v15.py',
                     'assets/development_sampling_native_model_init_parent_v15.py'):
            tree = ast.parse((root / path).read_bytes())
            actor_sets.append([ast.literal_eval(node) for node in ast.walk(tree)
                if isinstance(node, ast.Set) and all(isinstance(x, ast.Constant) and isinstance(x.value, str)
                                                   for x in node.elts)
                and ast.literal_eval(node) == stop.STOP_KEYS])
        self.assertTrue(all(actor_sets))
        saved(self._testMethodName, five_actor_fields_match=True, consumer_metadata_only=True)

    def test_02_foreign_owner_nonce_pid_birth_denied(self):
        descriptor, owner, payload = owner_fixture()
        for key, value in (('owner_nonce', 'c' * 32), ('owner_pid', 2), ('owner_native_create_time_100ns', 102)):
            with self.subTest(key=key), self.assertRaises(stop.OwnedStopError):
                stop.validate_stop_payload(dict(payload, **{key:value}), descriptor=descriptor, owner=owner)
        saved(self._testMethodName, foreign_joins_rejected=3)

    def test_03_bool_integer_and_malformed_payload_denied(self):
        descriptor, owner, payload = owner_fixture()
        variants = [dict(payload, owner_pid=True), dict(payload, owner_native_create_time_100ns=True),
                    dict(payload, stop=1), dict(payload, stop=False), dict(payload, extra=0),
                    {k:v for k,v in payload.items() if k != 'schema'}, [], None]
        for value in variants:
            with self.subTest(value=value), self.assertRaises(stop.OwnedStopError):
                stop.validate_stop_payload(value, descriptor=descriptor, owner=owner)
        for key in ('pid', 'parent_pid', 'native_create_time_100ns'):
            with self.subTest(owner_key=key), self.assertRaises(stop.OwnedStopError):
                stop.validate_stop_payload(payload, descriptor=descriptor, owner=dict(owner, **{key:True}))
        saved(self._testMethodName, malformed_payloads_rejected=len(variants), owner_bool_fields_rejected=3)

    def test_04_raw_duplicate_nonfinite_and_oversize_denied(self):
        descriptor, owner, payload = owner_fixture()
        raws = [b'{"schema":1,"schema":2}', b'{"stop":NaN}', b'[]', b'null', b'{', b'\xff',
                b' ' * (stop.MAX_STOP_BYTES + 1), b'']
        for raw in raws:
            with self.subTest(raw_length=len(raw)), self.assertRaises((ValueError, UnicodeError)):
                stop.consume_stop_payload(raw, descriptor=descriptor, owner=owner)
        saved(self._testMethodName, invalid_raw_variants_rejected=len(raws))

    def test_05_fake_job_public_rejection_precedes_native_and_io(self):
        descriptor, owner, payload = owner_fixture()
        forged = object.__new__(native.NativeJob)
        class ForeignJob(native.NativeJob):
            pass
        values = [None, {}, object(), forged, object.__new__(ForeignJob)]
        with mock.patch.object(native, '_windows', side_effect=AssertionError('NATIVE must not run')) as windows, \
             mock.patch.object(native, '_job_sample', side_effect=AssertionError('QPC must not run')) as sample, \
             mock.patch.object(stop, '_namespace', side_effect=AssertionError('IO must not run')) as namespace, \
             mock.patch.object(stop, '_live_recheck', side_effect=AssertionError('LIVE must not run')) as live:
            for job in values:
                with self.subTest(type=type(job).__name__), self.assertRaises(native.NativeCustodyError):
                    stop.issue_owned_stop(job, object(), {}, namespace='logs/SCRIPTED')
            self.assertEqual((windows.call_count, sample.call_count, namespace.call_count, live.call_count), (0,0,0,0))
        self.assertNotIn(forged, native._jobs)
        self.assertNotIn(forged, stop._ISSUANCE_ATTEMPTS)
        saved(self._testMethodName, fake_entries_denied=len(values), before_native_and_io=True)

    def test_06_scripted_atomic_publication_then_consumption(self):
        descriptor, owner, payload = owner_fixture()
        raw = (json.dumps(payload, sort_keys=True) + '\n').encode()
        fixture = ScriptedIO(raw)
        facts = fixture.publish()
        self.assertTrue(facts['accepted'])
        self.assertIsNone(fixture.pending)
        self.assertEqual(fixture.final, raw)
        self.assertEqual(fixture.checks, 5)
        self.assertLess(fixture.trace.index('xb_write_flush_fsync_SCRIPTED'), fixture.trace.index('rename_nonreplace_SCRIPTED'))
        consumed = stop.consume_stop_payload(fixture.final, descriptor=descriptor, owner=owner)
        self.assertEqual(consumed['value'], payload)
        saved(self._testMethodName, publication_origin='SCRIPTED_EXPLICIT_IO', check_count=fixture.checks,
              exclusive_fsync_before_rename=True, metadata_consumption_valid=True)

    def test_07_scripted_existing_final_and_pending_refuse_replacement(self):
        fixture = ScriptedIO(b'{}'); fixture.final = b'old'
        with self.assertRaises(stop.OwnedStopError):
            fixture.publish()
        self.assertNotIn('write_pending', fixture.trace)
        self.assertEqual(fixture.final, b'old')
        fixture = ScriptedIO(b'{}'); fixture.pending = b'old pending'
        with self.assertRaises(FileExistsError):
            fixture.publish()
        self.assertEqual(fixture.pending, b'old pending')
        self.assertIsNone(fixture.final)
        saved(self._testMethodName, publication_origin='SCRIPTED_EXPLICIT_IO', final_pending_nonreplacement=True)

    def test_08_scripted_fsync_failure_original_exception_and_partial_retained(self):
        fixture = ScriptedIO(b'{}'); failure = OSError('SCRIPTED fsync failure')
        fixture.failures['fsync'] = failure
        with self.assertRaises(OSError) as caught:
            fixture.publish()
        self.assertIs(caught.exception, failure)
        self.assertEqual(fixture.pending, b'{}')
        self.assertIsNone(fixture.final)
        self.assertFalse(failure.owned_stop_publication['accepted'])
        self.assertNotIn('rename_nonreplace_SCRIPTED', fixture.trace)
        saved(self._testMethodName, publication_origin='SCRIPTED_EXPLICIT_IO', original_exception_preserved=True,
              pending_retained=True, rename_attempted=False)

    def test_09_scripted_budget_veto_retains_publication_unknown(self):
        fixture = ScriptedIO(b'{}'); failure = KeyboardInterrupt('SCRIPTED original deadline STOP')
        fixture.after_veto = (3, failure)
        with self.assertRaises(KeyboardInterrupt) as caught:
            fixture.publish()
        self.assertIs(caught.exception, failure)
        self.assertEqual(fixture.pending, b'{}')
        self.assertIsNone(fixture.final)
        self.assertEqual(failure.owned_stop_publication['automatic_retries'], 0)
        saved(self._testMethodName, publication_origin='SCRIPTED_EXPLICIT_IO', original_budget_veto=True,
              pending_retained=True, automatic_retries=0)

    def test_10_scripted_export_reserve_and_identity_veto(self):
        fixture = ScriptedIO(b'{}'); fixture.exported = stop.EXPORT_CAP - stop.SEAL_RESERVE
        with self.assertRaises(stop.OwnedStopError):
            fixture.publish()
        self.assertNotIn('write_pending', fixture.trace)
        fixture = ScriptedIO(b'{}'); fixture.final_identity['inode'] = 99
        with self.assertRaises(stop.OwnedStopError):
            fixture.publish()
        self.assertEqual(fixture.final, b'{}')
        saved(self._testMethodName, publication_origin='SCRIPTED_EXPLICIT_IO', export_reserve_preserved=True,
              final_inode_veto=True, failed_publication_retained=True)

    def test_11_defaults_are_describe_only(self):
        output = io.StringIO()
        with mock.patch.object(stop, '_namespace', side_effect=AssertionError('No IO')) as namespace, \
             mock.patch.object(native, '_windows', side_effect=AssertionError('No Native')) as windows, \
             redirect_stdout(output):
            self.assertEqual(stop.main([]), 0)
            self.assertEqual(stop.main(['--describe']), 0)
            with self.assertRaises(stop.OwnedStopError):
                stop.main(['--issue'])
        self.assertEqual((namespace.call_count, windows.call_count), (0,0))
        self.assertEqual([json.loads(line) for line in output.getvalue().splitlines()],
                         [stop.describe(), stop.describe()])
        self.assertFalse(stop.describe()['frozen_actor_wiring_changed'])
        saved(self._testMethodName, default_no_io_native=True, frozen_actor_wiring_changed=False)

    def test_12_scripted_live_deadline_and_fresh_birth_veto(self):
        descriptor, owner, payload = owner_fixture()
        worker = dict(pid=3, create_time=11., executable='SCRIPTED/python.exe', parent_pid=1,
                      native_create_time_100ns=201)
        context = dict(descriptor=descriptor, owner=owner, worker=worker,
                       command=['SCRIPTED/worker'], runtime_profile=dict(base_executable='SCRIPTED/python.exe'))
        process = SimpleNamespace(pid=3)
        parent_argv = ['SCRIPTED/python.exe','-I','-S','-B',
                      str(stop.ROOT/'assets/development_sampling_native_model_init_parent_v15.py'),
                      '--native-model-init-parent']
        for failure_kind in ('deadline', 'owner_birth', 'worker_birth'):
            with self.subTest(failure=failure_kind):
                trace = []; sample = {k:descriptor[k] for k in ('backend','host_id','boot_id','frequency_hz')}
                sample['tick'] = 2500 if failure_kind == 'deadline' else 101
                record = dict(descriptor=descriptor, last_tick=100, clock=SimpleNamespace(sample=lambda:dict(sample)),
                              api='SCRIPTED_API', process_handle=17, process_birth=201,
                              native=SimpleNamespace(handle=19))
                current_owner = dict(owner, native_create_time_100ns=102) if failure_kind == 'owner_birth' else owner
                current_worker = dict(worker, native_create_time_100ns=202) if failure_kind == 'worker_birth' else worker
                def observe(unused_psutil, unused_api, pid, **unused):
                    trace.append('birth:'+str(pid))
                    return (copy.deepcopy(current_owner), parent_argv, 0) if pid == 1 else \
                           (copy.deepcopy(current_worker), context['command'], 100)
                scripted_native = SimpleNamespace(_qpc=lambda:qpc, _job=lambda job:record,
                    original_worker_close_binding=lambda job,p:None, _real_popen=lambda p:None,
                    _observe_process=observe, _in_job=lambda *args:trace.append('membership'),
                    _member_ids=lambda *args:[3])
                with mock.patch.object(stop.os,'getpid',return_value=1), self.assertRaises(stop.OwnedStopError):
                    stop._live_recheck(scripted_native, object(), process, context, record, 'SCRIPTED_PSUTIL')
                self.assertNotIn('membership', trace)
                if failure_kind == 'deadline':
                    self.assertEqual(trace, [])
        saved(self._testMethodName, private_observation_origin='SCRIPTED_EXPLICIT_IO',
              deadline_before_process_observation=True, fresh_owner_worker_birth_veto=True,
              public_issuance_positive_not_simulated=True)

    def test_13_close_secondary_does_not_replace_first_error(self):
        primary = KeyboardInterrupt('SCRIPTED original STOP')
        class Stream:
            def close(self):
                raise OSError('SCRIPTED secondary close')
        with self.assertRaises(KeyboardInterrupt) as caught:
            try:
                raise primary
            except BaseException as error:
                stop._close_preserving_first(Stream(), error)
                raise
        self.assertIs(caught.exception, primary)
        self.assertEqual(primary.owned_stop_close_secondary, dict(type='OSError'))
        with self.assertRaises(OSError):
            stop._close_preserving_first(Stream(), None)
        saved(self._testMethodName, private_close_origin='SCRIPTED_EXPLICIT_IO', original_exception_preserved=True,
              secondary_close_recorded=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
