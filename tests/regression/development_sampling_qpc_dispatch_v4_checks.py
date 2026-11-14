"""Fake administrative failures prove that only created handles are contained."""
import importlib.util
import inspect
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/'logs/e183_final_outcome_admission_20261011/dispatcher_fixture_cases_v4'
HERE.mkdir(exist_ok=False)


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT/rel)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value); return value


dispatch = load('dispatch_controls', 'assets/development_sampling_qpc_dispatch_v3.py')
clock_module = dispatch.qpc.clock_module(root=ROOT)
CLUSTER = dict(path='logs/e183_final_outcome_admission_20261011/fake_cluster.json', bytes=111, sha256='a'*64)


class Clock:
    def __init__(self): self.tick = 700000000; self.fail = False; self.output = None; self.overrun_after_receipt = False
    def sample(self):
        if self.fail: raise KeyboardInterrupt('simulated native interruption')
        self.tick += 1000
        if self.overrun_after_receipt and (self.output/'dispatch_receipt.json').exists(): self.tick = 1350001001
        return dict(backend=dispatch.qpc.BACKEND, host_id='a'*64,
            boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=10000000, tick=self.tick)


class SelfProcess:
    pid = os.getpid()
    def create_time(self): return 100.5
    def username(self): return 'fixture-user'
    def exe(self): return 'C:/fixture/python.exe'


class Helpers:
    class psutil:
        @staticmethod
        def Process(pid):
            assert pid == os.getpid(); return SelfProcess()
    @staticmethod
    def _identity(process): return dict(pid=process.pid, create_time=process.create_time())


class Child:
    pid = 12345
    def __init__(self, *, clock, on_launch=None):
        self.code = None; self.killed = False
        self.callback = lambda: None
        if on_launch is not None: on_launch(clock)
    def poll(self): return self.code
    def kill(self): self.killed = True; self.code = 137


class Job:
    def __init__(self, *, attach_fails=False): self.attach_fails = attach_fails; self.stopped = False; self.closed = False
    def attach_and_resume(self, process):
        if self.attach_fails: raise OSError('simulated AssignProcessToJobObject failure')
        process.callback(); process.code = 0
    def hard_stop(self): self.stopped = True
    def close(self): self.closed = True


class Owned:
    def __init__(self, *, birth_fails=False, cleanup_raises=False, terminal_poll_drift=False):
        self.birth_fails = birth_fails; self.cleanup_raises = cleanup_raises; self.terminal_poll_drift = terminal_poll_drift
    def _capture_original_popen(self, process, ledger, helpers, sample_reader, descriptor):
        if self.birth_fails: raise OSError('simulated birth observation failure')
        ledger[process.pid] = dict(pid=process.pid, create_time=101.5, exe='C:/fixture/python.exe',
            ppid=os.getpid(), first_observed_sample=sample_reader(), ownership='OWNED_POPEN_HANDLE')
    def collect_native_members_qpc(self, job, ledger, username, helpers, sample_reader, clock_descriptor):
        return [], [], 16 << 20, 0
    def cleanup_qpc(self, process, job, ledger, username, helpers, *, descriptor, stop_sample, sample_reader, sleep):
        if self.cleanup_raises: raise KeyboardInterrupt('simulated cleanup helper interruption')
        if process is not None and process.poll() is None: process.kill()
        if job is not None: job.hard_stop(); job.close()
        try: end = sample_reader()
        except BaseException: end = None
        cleanup = None if stop_sample is None else clock_module.make_cleanup_descriptor(descriptor, stop_sample)
        if self.terminal_poll_drift and process is not None: process.code = 91
        return dict(cleanup_verified=end is not None and stop_sample is not None,
            remaining_running=[], remaining_zombie=[], native_owned_members_after_cleanup=0,
            cleanup_errors=[], cleanup_descriptor=cleanup, cleanup_end_sample=end,
            cleanup_elapsed_ticks=None if end is None or stop_sample is None else end['tick']-stop_sample['tick'],
            original_popen_cleanup=dict(entered=process is not None, returned=True, verified=True, errors=[]),
            clock_failure=None if end is not None else 'MISSING_NATIVE_SAMPLE')


class Outcome:
    """Fake custody implementation: filesystem only, no native or real launch."""
    def __init__(self, output, phase, cluster_fail_at=None, foreign_inode=False):
        self.path = output/'canonical_proof.json'; self.calls = 0; self.fail_at = cluster_fail_at
        self.foreign_inode = foreign_inode; self.original_inode = None
        self.PUBLICATION_PATHS = {phase: [self.path.relative_to(ROOT).as_posix()]}
    def load_cluster(self, root, guard, expected=None):
        dispatch.qpc.require(expected == CLUSTER, 'Exact fake complete cluster')
        return dict(binding=CLUSTER, manifest=dict(required_sources=['all_declared_sources']))
    def verify_cluster(self, cluster, root, guard):
        self.calls += 1; guard.check('fake_cluster_before')
        dispatch.qpc.require(self.calls != self.fail_at, 'Complete frozen source cluster drift')
        guard.check('fake_cluster_after')
    def publication(self):
        raw = self.path.read_bytes(); info = self.path.stat(); self.original_inode = (info.st_dev, info.st_ino)
        return dict(binding=dict(path=self.path.relative_to(ROOT).as_posix(), bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest()), inode=dict(st_dev=info.st_dev, st_ino=info.st_ino))
    def verify_terminal(self, terminal, phase, child, cluster):
        dispatch.qpc.keys(terminal, ('schema','phase','child','cluster_manifest','publications','revocation_errors'))
        dispatch.qpc.require(terminal['schema'] == 'development_sampling_owned_publication_terminal_v1'
            and terminal['phase'] == phase and terminal['cluster_manifest'] == cluster['binding']
            and terminal['child'] == {key:child[key] for key in ('pid','create_time','exe')}
            and terminal['revocation_errors'] == [], 'Original successful child terminal join')
    def verify_publications(self, phase, publications, root, guard):
        guard.check('fake_custody_before')
        dispatch.qpc.require(type(publications) is list and len(publications) == 1, 'Exact canonical inventory')
        if self.foreign_inode:
            self.foreign_inode = False; raw = self.path.read_bytes()
            self.path.rename(self.path.with_suffix('.original_retained')); self.path.write_bytes(raw)
        info = self.path.stat(); raw = self.path.read_bytes(); expected = publications[0]
        dispatch.qpc.require(expected['binding'] == dict(path=self.path.relative_to(ROOT).as_posix(),
            bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            and expected['inode'] == dict(st_dev=info.st_dev, st_ino=info.st_ino), 'Original canonical inode and bytes')
        guard.check('fake_custody_after')
    def validate_outcome(self, *args): raise AssertionError('Fixture must never enter actual admission validator')


class DispatchChecks(unittest.TestCase):
    def run_case(self, *, attach_fails=False, birth_fails=False, cleanup_raises=False,
            launch_clock_fails=False, job_clock_fails=False, publication_overrun=False, phase='target',
            terminal_mode=None, cluster_fail_at=None, foreign_inode=False, terminal_poll_drift=False,
            preexisting_canonical=False, preparation_expired=False):
        clock = Clock(); output = HERE/self._testMethodName; clock.output = output
        clock.overrun_after_receipt = publication_overrun
        authority = Outcome(output, phase, cluster_fail_at, foreign_inode); holder = dict(authority=authority)
        if preexisting_canonical:
            authority.path = HERE/(self._testMethodName+'_preexisting.json')
            authority.path.write_text('{"status":"PASS"}')
            authority.PUBLICATION_PATHS = {phase: [authority.path.relative_to(ROOT).as_posix()]}
        def job_factory():
            holder['job'] = Job(attach_fails=attach_fails)
            if job_clock_fails: clock.fail = True
            return holder['job']
        def factory(command, **options):
            self.assertFalse(options['shell']); self.assertEqual(options['creationflags'] & 4, 4)
            self.assertNotIn('DIFFSHEG_OWNER_STARTED_MONOTONIC', options['env'])
            self.assertIn('DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON', options['env'])
            self.assertEqual(json.loads(options['env']['DIFFSHEG_SOURCE_CLUSTER_BINDING_JSON']), CLUSTER)
            holder['child'] = Child(clock=clock, on_launch=(lambda clock: setattr(clock, 'fail', True)) if launch_clock_fails else None)
            def publish():
                authority.path.write_text('{"status":"PASS_CANONICAL_ONLY"}\n')
                terminal = dict(schema='development_sampling_owned_publication_terminal_v1', phase=phase,
                    child=dict(pid=Child.pid, create_time=101.5, exe='C:/fixture/python.exe'),
                    cluster_manifest=CLUSTER, publications=[authority.publication()], revocation_errors=[])
                if terminal_mode == 'birth': terminal['child']['create_time'] = 101.75
                if terminal_mode == 'exe': terminal['child']['exe'] = 'C:/foreign/python.exe'
                if terminal_mode == 'revocation': terminal['revocation_errors'] = ['Original revocation failed']
                if terminal_mode == 'inventory': terminal['publications'] = []
                value = dict(status='PRODUCED', publication_terminal=terminal)
                if terminal_mode == 'missing': value.pop('publication_terminal')
                raw = json.dumps(value).encode('utf8')
                if terminal_mode == 'duplicate':
                    raw = b'{"publication_terminal":'+json.dumps(terminal).encode('utf8')+b',"publication_terminal":{}}'
                if terminal_mode == 'nonfinite': raw = b'{"publication_terminal":{},"display":NaN}'
                options['stdout'].write(raw+b'\n'); options['stdout'].flush()
            holder['child'].callback = publish
            return holder['child']
        prepare = dispatch._prepare_seal
        def preparation(*args):
            canonical = prepare(*args)
            if preparation_expired: clock.tick = canonical['descriptor']['owner_deadline_tick']
            return canonical
        with patch.object(dispatch, '_prepare_seal', preparation):
            result = dispatch.guarded_command(['C:/fixture/python.exe', '-B', 'fixture.py'], output,
                phase=phase, cluster_binding=dict(CLUSTER), fixture_only=True,
                sample_reader=clock.sample, clock_module=clock_module, outcome_module=authority,
                helpers=Helpers(), owned=Owned(birth_fails=birth_fails, cleanup_raises=cleanup_raises,
                    terminal_poll_drift=terminal_poll_drift),
                job_factory=job_factory, process_factory=factory, sleep=lambda seconds: None)
        return result, holder

    def test_default_import_and_describe_perform_no_io(self):
        raw = (ROOT/'assets/development_sampling_qpc_dispatch_v3.py').read_bytes()
        namespace = dict(__file__=str(ROOT/'assets/development_sampling_qpc_dispatch_v3.py'), __name__='fresh')
        def refuse(*args, **kwargs): raise AssertionError('default I/O')
        with patch('builtins.open', refuse), patch.object(Path, 'open', refuse), patch('subprocess.Popen', refuse):
            exec(compile(raw, namespace['__file__'], 'exec'), namespace)
            self.assertFalse(namespace['describe']()['execution_ready'])

    def test_successful_fixture_outer_does_not_admit_producer(self):
        result, holder = self.run_case()
        self.assertEqual(result['status'], 'PASS_FIXTURE_ADMINISTRATIVE_FINAL_OUTCOME')
        self.assertTrue(result['fixture_only']); self.assertTrue(holder['job'].closed)
        self.assertEqual(result['terminal_returncode'], 0); self.assertEqual(result['original_handle_returncode'], 0)
        self.assertTrue(all(row == dict(entered=True, returned=True) for row in result['operations'].values()))
        self.assertEqual(holder['authority'].calls, 4)

    def test_suspended_attach_failure_kills_original_handle(self):
        result, holder = self.run_case(attach_fails=True)
        self.assertEqual(result['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')
        self.assertTrue(holder['child'].killed); self.assertTrue(holder['job'].stopped and holder['job'].closed)

    def test_birth_observation_failure_still_kills_original_handle(self):
        result, holder = self.run_case(birth_fails=True)
        self.assertIsNone(result['original_child'])
        self.assertTrue(holder['child'].killed and holder['job'].closed)

    def test_launch_returned_then_clock_failed_keeps_owned_handle(self):
        result, holder = self.run_case(launch_clock_fails=True)
        self.assertTrue(holder['child'].killed and holder['job'].closed)
        self.assertIsNone(result['execution_stop_sample'])
        self.assertEqual(result['operations']['process_launch'], dict(entered=True, returned=True))
        self.assertEqual(result['errors'][0]['failure_type'], 'KeyboardInterrupt')

    def test_created_job_returned_then_clock_failed_still_closes_job(self):
        result, holder = self.run_case(job_clock_fails=True)
        self.assertNotIn('child', holder)
        self.assertTrue(holder['job'].stopped and holder['job'].closed)
        self.assertIsNone(result['execution_stop_sample'])

    def test_interrupted_cleanup_helper_enters_emergency_containment(self):
        result, holder = self.run_case(attach_fails=True, cleanup_raises=True)
        self.assertTrue(holder['child'].killed and holder['job'].closed)
        self.assertEqual(result['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_publication_overrun_is_final_seal_failure(self):
        result, _ = self.run_case(publication_overrun=True)
        self.assertEqual(result['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')
        value = json.loads((HERE/self._testMethodName/'dispatch_postpublication_seal.json').read_bytes())
        self.assertEqual(value['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')
        self.assertTrue(value['final_seal_write_excluded'])

    def test_cold_admin_retains_original_900_cap(self):
        result, _ = self.run_case(phase='source_cost')
        self.assertEqual(result['descriptor']['wall_seconds'], 900)
        self.assertEqual(result['resource_caps']['export_bytes'], 32 << 20)

    def test_consumed_namespace_not_reused(self):
        output = HERE/self._testMethodName; output.mkdir()
        with self.assertRaises(ValueError):
            dispatch.guarded_command(['C:/fixture/python.exe'], output, cluster_binding=dict(CLUSTER), fixture_only=True)

    def test_injected_callbacks_cannot_run_as_production(self):
        with self.assertRaises(ValueError):
            dispatch.guarded_command(['C:/fixture/python.exe'], HERE/self._testMethodName,
                cluster_binding=dict(CLUSTER), sample_reader=lambda: None)

    def test_source_path_escape_is_refused_before_open(self):
        with patch.object(Path, 'open', side_effect=AssertionError('unconfined read')):
            with self.assertRaises(ValueError): dispatch._verify_source(dict(path='../secret.py', bytes=1, sha256='0'*64))

    def test_final_seal_has_exact_closed_keys_and_retained_final_sample(self):
        seal, _ = self.run_case()
        self.assertEqual(set(seal), set(('schema','status','fixture_only','phase','cluster_manifest',
            'administrative_receipt','original_child','operations','terminal_returncode','original_handle_returncode',
            'descriptor','execution_stop_sample','cleanup','final_sample','clock_receipts',
            'successful_hot_samples_not_exported','resource_caps','observed_tree_peak_rss_bytes',
            'observed_encoded_bytes','publication_terminal','errors','final_seal_write_excluded',
            'automatic_retries','budget_extension')))
        self.assertEqual(seal['clock_receipts'][-1]['sample'], seal['final_sample'])
        self.assertGreaterEqual(seal['observed_encoded_bytes'], dispatch.MAX_FINAL_SEAL_BYTES)

    def test_primary_receipt_exact_bytes_separately_bound(self):
        seal, _ = self.run_case(); item = seal['administrative_receipt']; raw = (ROOT/item['path']).read_bytes()
        self.assertEqual(item['bytes'], len(raw)); self.assertEqual(item['sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(json.loads(raw)['status'], 'PASS_ADMINISTRATIVE_GUARD_ONLY')

    def test_missing_complete_cluster_cannot_launch(self):
        with self.assertRaises(ValueError):
            dispatch.guarded_command(['C:/fixture/python.exe'], HERE/self._testMethodName, fixture_only=True)

    def test_legacy_phase_is_rejected_before_execution(self):
        with self.assertRaises(ValueError):
            dispatch.guarded_command(['C:/fixture/python.exe'], HERE/self._testMethodName,
                cluster_binding=dict(CLUSTER), fixture_only=True, phase='metadata')

    def test_missing_child_terminal_rejects_residual_canonical_pass(self):
        seal, holder = self.run_case(terminal_mode='missing')
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')
        self.assertTrue(holder['authority'].path.exists())

    def test_duplicate_child_terminal_json_rejects(self):
        seal, _ = self.run_case(terminal_mode='duplicate')
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_nonfinite_child_terminal_json_rejects(self):
        seal, _ = self.run_case(terminal_mode='nonfinite')
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_original_child_birth_mismatch_rejects(self):
        seal, _ = self.run_case(terminal_mode='birth')
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_original_child_executable_mismatch_rejects(self):
        seal, _ = self.run_case(terminal_mode='exe')
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_original_handle_zero_changed_after_cleanup_rejects(self):
        seal, _ = self.run_case(terminal_poll_drift=True)
        self.assertEqual(seal['terminal_returncode'], 0); self.assertEqual(seal['original_handle_returncode'], 91)
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_original_revocation_error_rejects_residual_pass(self):
        seal, _ = self.run_case(terminal_mode='revocation')
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_partial_canonical_inventory_rejects(self):
        seal, _ = self.run_case(terminal_mode='inventory')
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_same_bytes_foreign_inode_replacement_rejects(self):
        seal, holder = self.run_case(foreign_inode=True)
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')
        info = holder['authority'].path.stat()
        self.assertNotEqual((info.st_dev, info.st_ino), holder['authority'].original_inode)

    def test_complete_cluster_drift_before_launch_prevents_birth(self):
        seal, holder = self.run_case(cluster_fail_at=1)
        self.assertNotIn('child', holder); self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_complete_cluster_drift_after_exit_rejects_and_closes_job(self):
        seal, holder = self.run_case(cluster_fail_at=3)
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME'); self.assertTrue(holder['job'].closed)

    def test_complete_cluster_drift_before_final_seal_cannot_promote_primary_pass(self):
        seal, _ = self.run_case(cluster_fail_at=4)
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')
        primary = json.loads((HERE/self._testMethodName/'dispatch_receipt.json').read_bytes())
        self.assertEqual(primary['status'], 'PASS_ADMINISTRATIVE_GUARD_ONLY')

    def test_cluster_drift_after_job_create_prevents_launch_and_closes_original_job(self):
        seal, holder = self.run_case(cluster_fail_at=2)
        self.assertNotIn('child', holder); self.assertTrue(holder['job'].stopped and holder['job'].closed)
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_expiry_during_pure_validation_and_serialization_rejects_final_authority(self):
        seal, _ = self.run_case(preparation_expired=True)
        self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')
        primary = json.loads((HERE/self._testMethodName/'dispatch_receipt.json').read_bytes())
        self.assertEqual(primary['status'], 'PASS_ADMINISTRATIVE_GUARD_ONLY')
        self.assertEqual(seal['errors'][-1]['operation'], 'final_pure_authority_validation')

    def test_live_native_tuple_identity_is_json_normalized_before_actual_pure_validation(self):
        identity = ('a'*64, '12345678-1234-1234-1234-123456789abc'); observed = []
        pure = load('pure_final_outcome_api', 'assets/development_sampling_final_outcome_v1.py')
        start = dict(backend=dispatch.qpc.BACKEND, host_id=identity[0], boot_id=identity[1],
            frequency_hz=10000000, tick=700000000)
        descriptor = clock_module.make_descriptor(start, owner_nonce='b'*32, owner_pid=os.getpid(),
            owner_create_time=100.5, wall_seconds=65)
        sample = dict(start, tick=700000010)
        names = ('identity_before','frequency_before','counter_before_validation','frequency_after',
            'identity_after','counter_after_validation')
        values = (identity,10000000,700000009,10000000,identity,700000010)
        receipt = dict(status='NATIVE_SAMPLE_VALIDATED', calls=[dict(api=name,status='RETURNED',value=item)
            for name,item in zip(names,values)])
        class Validator:
            def validate_outcome(self, value, phase, cluster):
                observed.append(value)
                self.assertion = type(value['clock_receipts'][0]['native_receipt']['calls'][0]['value']) is list
                pure._native_receipt(value['clock_receipts'][0]['native_receipt'], descriptor, sample)
        validator = Validator()
        value = dict(clock_receipts=[dict(native_receipt=receipt)])
        result = dispatch._prepare_seal(value, validator, 'target', {}, False)
        self.assertTrue(validator.assertion); self.assertEqual(result, observed[0])
        self.assertEqual(result['clock_receipts'][0]['native_receipt']['calls'][0]['value'], list(identity))

    def test_preexisting_canonical_pass_prevents_launch(self):
        seal, holder = self.run_case(preexisting_canonical=True)
        self.assertNotIn('child', holder); self.assertEqual(seal['status'], 'FAIL_ADMINISTRATIVE_FINAL_OUTCOME')

    def test_cluster_helper_signatures_are_compatible(self):
        owned = load('current_owned_api', 'assets/probe_development_sampling_owned_stop_v7.py')
        signature = inspect.signature(owned.cleanup_qpc)
        self.assertIn('descriptor', signature.parameters); self.assertIn('sample_reader', signature.parameters)
        self.assertIn('clock_descriptor', inspect.signature(owned.collect_native_members_qpc).parameters)


def main():
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DispatchChecks))
    print(json.dumps(dict(status='PASS_QPC_DISPATCH_CPU_CONTROLS' if result.wasSuccessful() else 'FAIL',
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        native_qpc_calls=0, native_jobs=0, actual_model_calls=0, gpu_queries=0), sort_keys=True))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__': raise SystemExit(main())
