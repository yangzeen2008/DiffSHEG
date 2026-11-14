"""Private scalar/source fixtures only; never native Job/QPC/process execution."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_native_entry_supervisor_v2 as producer
from assets import development_sampling_native_custody_v2 as custody
from assets import development_sampling_popen_close_v1 as closer


def rows():
    return [dict(path=path, bytes=7, sha256='0' * 64) for path in producer.REQUIRED_SOURCE_PATHS]


def completion():
    descriptor = dict(schema='development_sampling_owned_qpc_clock_v1', backend='WINDOWS_QPC_RAW_V1',
        host_id='b' * 64, boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=10,
        owner_nonce='c' * 32, owner_pid=111, owner_create_time=1234., owner_start_tick=1000,
        owner_deadline_tick=10000, wall_seconds=900)
    context = {'duplicate_job_handle': 901, 'descriptor': descriptor}
    sample = {key: descriptor[key] for key in ('backend', 'host_id', 'boot_id', 'frequency_hz')}; sample['tick'] = 1200
    value = dict(schema='e191_worker_complete_v2', status='CPU_NATIVE_WORKER_COMPLETED', context=context,
        query_handle_closed=True, query_handle_close_receipt=dict(schema='development_sampling_native_cpu_custody_close_v2', role='WORKER', closed=True,
        duplicate_handle_closed=True, close_handle_checked=True, duplicate_job_handle=901),
        completion_sample=sample, actual_authority=False, model_calls=0,
        arrays_decoded=False, gpu_capability_issued=False)
    return value, context


def fixture_close_receipt():
    """Fabricated typed observations solely for pure join validation, no live proof."""
    binding = dict(schema='development_sampling_original_worker_close_binding_v2', pid=111,
        native_create_time_100ns=555, popen_object_id=222, handle_object_id=333, handle_value=444)
    before = {key: binding[key] for key in producer.POPEN_SNAPSHOT_KEYS if key != 'returncode'}
    before['returncode'] = 0
    process = dict(before, native_create_time_100ns=555)
    worker = dict(pid=111, create_time=1234., executable=str(ROOT / 'private/python.exe'),
        parent_pid=1, native_create_time_100ns=555)
    calls = []
    for stage, returned in zip(closer.STAGES, [1, 111, 1, 0, 1, None, True, 0]):
        values = dict(flags=0) if stage.startswith('GetHandleInformation.') else (
            dict(create_time_100ns=555, exit_time_100ns=777) if stage == 'GetProcessTimes.before' else (
            dict(exit_code=0) if stage == 'GetExitCodeProcess.before' else {}))
        last_error = None if stage in ('CPython.Handle.Close', 'Handle.closed.after') else (
            6 if stage == 'GetHandleInformation.after' else 0)
        calls.append(dict(stage=stage, status='RETURNED', return_value=returned,
            last_error=last_error, values=values, exception=None))
    observation = dict(schema=closer.SCHEMA, status=closer.SUCCESS, original_process=process, calls=calls,
        python_handle_closed_before=False, python_handle_closed_after=True, close_attempted=True,
        physical_handle_closed=True, primary_failure=None, secondary_failures=[], actual_authority=False,
        native_entry_authority=False, gpu_capability_issued=False, model_authority=False,
        reference_authority=False, model_calls=0, arrays_decoded=False, automatic_retries=0)
    receipt = dict(schema='e191_original_popen_close_receipt_v2', observation=observation,
        original_handle_closed=True, original_identity_join_verified=True, original_worker_identity=worker,
        original_worker_close_binding=binding, original_popen_before_close=before,
        actual_authority=False, gpu_capability_issued=False, model_calls=0, arrays_decoded=False)
    return receipt, copy.deepcopy(worker), copy.deepcopy(binding)


class CloseIntegrationChecks(unittest.TestCase):
    def validate(self, value, worker, binding):
        return producer.validate_original_popen_close_receipt(value,
            expected_worker_identity=worker, expected_binding=binding)

    def test_fabricated_complete_observation_is_only_pure_validation(self):
        value, worker, binding = fixture_close_receipt()
        with mock.patch.object(closer, '_windows', side_effect=AssertionError('native')), \
             mock.patch.object(Path, 'open', side_effect=AssertionError('IO')):
            result = self.validate(value, worker, binding)
        self.assertTrue(result['validation_only']); self.assertFalse(result['native_authenticity_verified'])
        self.assertFalse(result['actual_authority']); self.assertFalse(result['gpu_capability_issued'])

    def test_close_birth_must_match_pre_resume_registered_birth(self):
        value, worker, binding = fixture_close_receipt()
        binding['native_create_time_100ns'] += 1
        value['original_worker_close_binding'] = copy.deepcopy(binding)
        with self.assertRaises(producer.EntrySupervisorError): self.validate(value, worker, binding)

    def test_close_birth_must_match_original_issued_worker(self):
        value, worker, binding = fixture_close_receipt()
        worker['native_create_time_100ns'] += 1; value['original_worker_identity'] = copy.deepcopy(worker)
        with self.assertRaises(producer.EntrySupervisorError): self.validate(value, worker, binding)

    def test_close_pid_must_match_original_worker(self):
        value, worker, binding = fixture_close_receipt()
        worker['pid'] += 1; value['original_worker_identity'] = copy.deepcopy(worker)
        with self.assertRaises(producer.EntrySupervisorError): self.validate(value, worker, binding)

    def test_before_snapshot_object_ids_and_raw_handle_must_be_original(self):
        for field in ('popen_object_id', 'handle_object_id', 'handle_value'):
            value, worker, binding = fixture_close_receipt(); value['original_popen_before_close'][field] += 1
            with self.assertRaises(producer.EntrySupervisorError): self.validate(value, worker, binding)

    def test_returncode_joins_original_cached_exit_before_close(self):
        value, worker, binding = fixture_close_receipt(); value['original_popen_before_close']['returncode'] = 9
        with self.assertRaises(producer.EntrySupervisorError): self.validate(value, worker, binding)

    def test_old_closed_attribute_or_flag_only_cannot_prove_physical_close(self):
        value, worker, binding = fixture_close_receipt(); value['observation']['_closed'] = True
        with self.assertRaises(closer.PopenCloseError): self.validate(value, worker, binding)
        value, worker, binding = fixture_close_receipt(); value['observation']['calls'][-1]['last_error'] = 0
        with self.assertRaises(closer.PopenCloseError): self.validate(value, worker, binding)

    def test_wrapper_cannot_add_authority_or_use_boolean_zero(self):
        for field, bad in (('actual_authority', True), ('gpu_capability_issued', True), ('model_calls', False)):
            value, worker, binding = fixture_close_receipt(); value[field] = bad
            with self.assertRaises(producer.EntrySupervisorError): self.validate(value, worker, binding)
        value, worker, binding = fixture_close_receipt(); value['native_verified'] = True
        with self.assertRaises(producer.EntrySupervisorError): self.validate(value, worker, binding)

    def test_old_wrapper_schema_and_unjoined_expected_binding_are_rejected(self):
        value, worker, binding = fixture_close_receipt(); value['schema'] = 'e190_original_popen_close_receipt_v1'
        with self.assertRaises(producer.EntrySupervisorError): self.validate(value, worker, binding)
        value, worker, binding = fixture_close_receipt(); binding['handle_value'] += 1
        with self.assertRaises(producer.EntrySupervisorError): self.validate(value, worker, binding)

    def test_fake_popen_and_unregistered_job_never_reach_native_close(self):
        fake = types.SimpleNamespace(pid=111, returncode=0, _handle=444)
        with mock.patch.object(closer, '_windows', side_effect=AssertionError('native')), \
             mock.patch.object(custody, '_windows', side_effect=AssertionError('native')):
            with self.assertRaises(custody.NativeCustodyError) as found:
                producer.close_original_popen_handle(fake, original_job=object(), expected_worker_identity={})
        self.assertTrue(found.exception.popen_close_secondary_failures)

    def test_first_error_object_and_partial_close_trace_survive_cleanup_failure(self):
        first = RuntimeError('original execution failure'); close_error = OSError('close failed')
        value, _, _ = fixture_close_receipt(); close_error.popen_close_observation = value['observation']
        close_error.popen_close_secondary_failures = [dict(type='OSError', message='after-close observation failure')]
        ledger = producer._FailureLedger(); ledger.add('execution', first); ledger.add('cleanup:close', close_error)
        capture = dict(status='FAIL', failures=ledger.failures, secondary_failures=ledger.failures[1:])
        self.assertIs(ledger.preserve(capture), first)
        self.assertEqual(first.native_entry_capture['secondary_failures'][0]['popen_close_observation']['calls'], value['observation']['calls'])
        self.assertEqual(first.native_entry_capture['secondary_failures'][0]['popen_close_secondary_failures'][0]['message'], 'after-close observation failure')
        value['observation']['calls'].clear(); capture['failures'].clear()
        self.assertEqual(len(first.native_entry_capture['secondary_failures'][0]['popen_close_observation']['calls']), 8)

    def test_close_failure_itself_remains_first_error_with_partial_trace(self):
        failure = OSError('original close failure'); failure.popen_close_observation = dict(status='INCOMPLETE', calls=[])
        ledger = producer._FailureLedger(); ledger.add('cleanup:close', failure)
        self.assertIs(ledger.preserve(dict(failures=ledger.failures)), failure)
        self.assertEqual(failure.native_entry_capture['failures'][0]['popen_close_observation']['status'], 'INCOMPLETE')

    def test_secondary_publication_error_never_replaces_first_error(self):
        primary = RuntimeError('execution'); secondary = OSError('publication')
        ledger = producer._FailureLedger(); ledger.add('execution', primary); ledger.add('secondary_failure_capture_publication', secondary)
        capture = dict(primary_failure=ledger.failures[0], secondary_failures=ledger.failures[1:])
        self.assertIs(ledger.preserve(capture), primary)
        self.assertEqual(primary.native_entry_capture['secondary_failures'][0]['label'], 'secondary_failure_capture_publication')


class MetadataChecks(unittest.TestCase):
    def test_default_and_describe_perform_no_io_or_native_work(self):
        with mock.patch.object(producer, '_plain', side_effect=AssertionError('IO')), \
             mock.patch.object(producer, 'prepare_cpu_bootstrap', side_effect=AssertionError('bootstrap')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(producer.main([]), 0)
            self.assertEqual(producer.main(['--describe']), 0)
        self.assertIn('DESCRIBE_ONLY_NO_IO', output.getvalue())
        self.assertEqual(producer.describe()['native_calls'], 0)

    def test_unknown_cli_never_calls_native_entry(self):
        with mock.patch.object(producer, 'run_cpu_native_entry', side_effect=AssertionError('native')):
            self.assertEqual(producer.main(['--cpu-native-once']), 2)

    def test_exact_seventeen_cpu_sources_include_frozen_close_and_are_small(self):
        value = producer.validate_source_cluster(rows())
        self.assertEqual(len(value), 17)
        self.assertEqual([row['path'] for row in value], sorted(producer.REQUIRED_SOURCE_PATHS))
        self.assertLess(len(producer.canonical(value)), 16 << 10)
        self.assertFalse(any('full_material' in row['path'] for row in value))
        self.assertIn('assets/development_sampling_popen_close_v1.py', [row['path'] for row in value])
        self.assertEqual(producer.describe()['bootstrap_source_count'], 17)

    def test_missing_source_is_rejected_before_reads(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('read')):
            with self.assertRaises(producer.EntrySupervisorError): producer.prepare_cpu_bootstrap(rows()[:-1])

    def test_reordered_source_is_rejected(self):
        value = rows(); value[0], value[1] = value[1], value[0]
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_source_cluster(value)

    def test_duplicate_and_extra_source_are_rejected(self):
        duplicate = rows(); duplicate[1] = copy.deepcopy(duplicate[0])
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_source_cluster(duplicate)
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_source_cluster(rows() + [rows()[0]])

    def test_source_boolean_size_and_uppercase_hash_are_rejected(self):
        value = rows(); value[0]['bytes'] = True
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_source_cluster(value)
        value = rows(); value[0]['sha256'] = 'A' * 64
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_source_cluster(value)

    def test_source_byte_cap_and_extra_binding_key_are_rejected(self):
        value = rows(); value[0]['bytes'] = (1 << 20) + 1
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_source_cluster(value)
        value = rows(); value[0]['native_verified'] = True
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_source_cluster(value)

    def test_traversal_backslash_absolute_and_drive_paths_are_rejected(self):
        for path in ('../x', 'assets//x', 'assets\\x', '/x', 'C:/x', 'assets/./x'):
            with self.assertRaises(producer.EntrySupervisorError): producer.relative(path)
        self.assertEqual(producer.relative('assets/x.py'), 'assets/x.py')

    def test_duplicate_nonfinite_invalid_utf8_json_are_rejected(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}', b'\xff', b''):
            with self.assertRaises(producer.EntrySupervisorError): producer.strict_json(raw)
        self.assertEqual(producer.strict_json(b'{"x":false}'), {'x': False})

    def test_canonical_preserves_bool_int_and_float_types(self):
        self.assertNotEqual(producer.canonical({'x': True}), producer.canonical({'x': 1}))
        self.assertNotEqual(producer.canonical({'x': 1}), producer.canonical({'x': 1.0}))

    def test_only_attested_native_identity_tuples_normalize(self):
        original = {'calls': [{'api': 'identity_before', 'value': ('host', 'boot')},
                              {'api': 'counter', 'value': 5}]}
        value = producer.normalize_native_receipt(original)
        self.assertEqual(value['calls'][0]['value'], ['host', 'boot'])
        self.assertIsInstance(original['calls'][0]['value'], tuple)
        self.assertEqual(json.loads(producer.canonical(value)), value)

    def test_unexpected_tuple_or_nonfinite_native_receipt_is_rejected(self):
        for value in ({'calls': [{'api': 'counter', 'value': (1, 2)}]},
                      {'calls': [{'api': 'identity_after', 'value': ('host', 7)}]}):
            with self.assertRaises(producer.EntrySupervisorError): producer.normalize_native_receipt(value)
        with self.assertRaises(ValueError): producer.normalize_native_receipt({'calls': [{'api': 'counter', 'value': float('nan')}]})

    def test_normalized_receipt_is_independent_of_later_native_receipt_mutation(self):
        live = {'calls': [{'api': 'identity_before', 'value': ('host', 'boot')},
                          {'api': 'counter', 'value': [7]}]}
        capture = producer.normalize_native_receipt(live); durable = producer.canonical(capture)
        live['calls'].append({'api': 'counter', 'value': 8}); live['calls'][1]['value'][0] = 9
        self.assertEqual(producer.canonical(capture), durable)
        self.assertEqual(capture['calls'][1]['value'], [7])

    def test_direct_parent_worker_command_uses_frozen_flags_and_paths(self):
        parent = producer.command('C:/base/python.exe', worker=False)
        worker = producer.command('C:/base/python.exe', worker=True)
        self.assertEqual(parent[1:4], ['-I', '-S', '-B'])
        self.assertEqual(parent[-1], '--cpu-native-once')
        self.assertEqual(worker[-1], '--cpu-worker')
        self.assertTrue(worker[-2].endswith('development_sampling_native_entry_worker_v2.py'))

    def test_parent_environment_excludes_python_path_launcher_and_credentials(self):
        original = {'SystemRoot': 'C:/Windows', 'TEMP': 'C:/tmp', 'PYTHONPATH': 'bad', 'PATH': 'bad', 'SECRET': 'private'}
        with mock.patch.dict(os.environ, original, clear=True): value = producer.environment(rows(), {}, {})
        self.assertNotIn('PYTHONPATH', value); self.assertNotIn('PATH', value); self.assertNotIn('SECRET', value)
        self.assertEqual(value['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(value['DIFFSHEG_E191_CPU_ONLY'], '1')

    def test_bootstrap_constructor_and_forged_token_never_launch(self):
        with self.assertRaises(producer.EntrySupervisorError): producer.CPUEntryBootstrap()
        forged = object.__new__(producer.CPUEntryBootstrap)
        with mock.patch.object(producer, 'capture_sources', side_effect=AssertionError('source read')):
            with self.assertRaises(producer.EntrySupervisorError): producer.run_cpu_native_entry(forged, {})

    def test_cross_registry_and_serialized_receipt_cannot_be_native_bootstrap(self):
        with mock.patch.object(producer, '_bootstraps', {}):
            for forged in (dict(schema=producer.BOOTSTRAP_SCHEMA, native_verified=True), object()):
                with self.assertRaises(producer.EntrySupervisorError): producer.run_cpu_native_entry(forged, {})
        self.assertFalse(producer.describe()['actual_authority'])

    def test_single_consume_marks_before_failed_native_constructor(self):
        class PrimaryStop(BaseException): pass
        primary = PrimaryStop('private stop before any native API')
        clock = types.SimpleNamespace(NativeQPC=mock.Mock(side_effect=primary))
        token = producer.CPUEntryBootstrap(producer._bootstrap_key)
        record = {'clock': clock, 'consumed': False}
        producer._bootstraps[token] = record
        with mock.patch.object(producer.os, 'name', 'nt'):
            with self.assertRaises(PrimaryStop) as found: producer.run_cpu_native_entry(token, {})
            self.assertIs(found.exception, primary); self.assertTrue(record['consumed'])
            with self.assertRaises(producer.EntrySupervisorError): producer.run_cpu_native_entry(token, {})
        self.assertEqual(clock.NativeQPC.call_count, 1)
        del producer._bootstraps[token]

    def test_completion_requires_exact_closed_context_and_checked_handle(self):
        value, context = completion()
        self.assertEqual(producer.validate_worker_completion(value, expected_context=context, parent_observed_tick=1100), value)
        changed = copy.deepcopy(value); changed['query_handle_close_receipt']['duplicate_job_handle'] += 1
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_worker_completion(changed, expected_context=context, parent_observed_tick=1100)
        changed = copy.deepcopy(value); changed['query_handle_close_receipt']['close_handle_checked'] = False
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_worker_completion(changed, expected_context=context, parent_observed_tick=1100)

    def test_completion_cannot_claim_gpu_or_boolean_zero_calls(self):
        value, context = completion()
        for field, bad in (('actual_authority', True), ('gpu_capability_issued', True), ('model_calls', False), ('arrays_decoded', True)):
            changed = copy.deepcopy(value); changed[field] = bad
            with self.assertRaises(producer.EntrySupervisorError): producer.validate_worker_completion(changed, expected_context=context, parent_observed_tick=1100)
        changed = copy.deepcopy(value); changed['gpu_proof'] = True
        with self.assertRaises(producer.EntrySupervisorError): producer.validate_worker_completion(changed, expected_context=context, parent_observed_tick=1100)

    def test_completion_rejects_future_deadline_and_pre_parent_or_wrong_domain(self):
        value, context = completion()
        for tick in (1099, 10000):
            changed = copy.deepcopy(value); changed['completion_sample']['tick'] = tick
            with self.assertRaises(ValueError): producer.validate_worker_completion(changed, expected_context=context, parent_observed_tick=1100)
        changed = copy.deepcopy(value); changed['completion_sample']['host_id'] = 'd' * 64
        with self.assertRaises(ValueError): producer.validate_worker_completion(changed, expected_context=context, parent_observed_tick=1100)


class PrivateRawAndPublicationChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='e191_private_producer_')
        self.root = Path(self.temp.name)
        self.root_patch = mock.patch.object(producer, 'ROOT', self.root); self.root_patch.start()
        self.output = self.root / producer.NAMESPACE; self.output.mkdir(parents=True)

    def tearDown(self):
        self.root_patch.stop(); self.temp.cleanup()

    def source(self, raw=b'x' * 150001):
        path = self.root / 'assets/private.py'; path.parent.mkdir(exist_ok=True); path.write_bytes(raw)
        return path, dict(path='assets/private.py', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

    def test_raw_stream_checks_each_64k_chunk_and_retains_original_snapshot(self):
        path, row = self.source(); check = mock.Mock()
        item, raw = producer._read_bound(row, check=check)
        self.assertEqual(len(raw), row['bytes']); self.assertEqual(item['identity']['inode'], path.stat().st_ino)
        self.assertEqual(check.call_count, 8)
        self.assertEqual(producer._read_bound(row, expected=item)[0], item)

    def test_raw_guard_stop_is_original_and_no_followup_reads(self):
        _, row = self.source()
        class PrimaryStop(BaseException): pass
        primary = PrimaryStop('chunk stop'); count = 0
        def check():
            nonlocal count
            count += 1
            if count == 3: raise primary
        with self.assertRaises(PrimaryStop) as found: producer._read_bound(row, check=check)
        self.assertIs(found.exception, primary); self.assertEqual(count, 3)

    def test_mid_read_mutation_is_rejected(self):
        path, row = self.source(); calls = 0
        def check():
            nonlocal calls
            calls += 1
            if calls == 3:
                with path.open('r+b') as stream: stream.write(b'Z')
        with self.assertRaises(producer.EntrySupervisorError): producer._read_bound(row, check=check)
        self.assertEqual(path.read_bytes()[0:1], b'Z')

    def test_same_byte_replacement_is_not_original_source(self):
        path, row = self.source(); item, raw = producer._read_bound(row)
        replacement = path.with_suffix('.replacement'); replacement.write_bytes(raw); os.replace(replacement, path)
        with self.assertRaises(producer.EntrySupervisorError): producer._read_bound(row, expected=item)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row['sha256'])

    def test_sha_mismatch_and_open_inode_mismatch_are_rejected(self):
        _, row = self.source(); bad = dict(row, sha256='0' * 64)
        with self.assertRaises(producer.EntrySupervisorError): producer._read_bound(bad)
        original = os.fstat
        def changed(fd):
            info = original(fd); values = list(info); values[1] += 1; return os.stat_result(values)
        with mock.patch.object(producer.os, 'fstat', side_effect=changed):
            with self.assertRaises(producer.EntrySupervisorError): producer._read_bound(row)

    def test_reparse_ancestry_is_rejected_before_open(self):
        path, row = self.source(); original = Path.lstat
        def reparse(target):
            info = original(target)
            if target == path.parent:
                return types.SimpleNamespace(st_file_attributes=0x400, st_mode=info.st_mode)
            return info
        with mock.patch.object(Path, 'lstat', reparse), mock.patch.object(Path, 'open', side_effect=AssertionError('read')):
            with self.assertRaises(producer.EntrySupervisorError): producer._read_bound(row)

    def test_atomic_publication_exposes_only_complete_original_bytes(self):
        value = {'stage': 'complete', 'authority': False}; raw = producer.canonical(value) + b'\n'; original = os.link
        calls = []
        def visible(staging, final):
            self.assertFalse(final.exists()); self.assertEqual(staging.read_bytes(), raw)
            calls.append((staging, final)); return original(staging, final)
        with mock.patch.object(producer.os, 'link', side_effect=visible): binding = producer.publish_json('owned_envelope.json', value)
        self.assertEqual(len(calls), 1); self.assertFalse(calls[0][0].exists())
        self.assertEqual(binding['sha256'], hashlib.sha256(raw).hexdigest())
        parsed, read_binding, observed = producer.read_json('owned_envelope.json', include_identity=True)
        self.assertEqual(parsed, value); self.assertEqual(binding, read_binding)
        self.assertEqual(observed, producer.published_identity('owned_envelope.json'))

    def test_publication_collision_preserves_original_and_rejects_retry(self):
        producer.publish_json('owned_envelope.json', {'first': True})
        before = (self.output / 'owned_envelope.json').read_bytes()
        with self.assertRaises(producer.EntrySupervisorError): producer.publish_json('owned_envelope.json', {'first': False})
        self.assertEqual((self.output / 'owned_envelope.json').read_bytes(), before)

    def test_atomic_destination_race_never_overwrites_peer_file(self):
        original = os.link; final = self.output / 'owned_envelope.json'
        def collision(staging, target):
            target.write_bytes(b'peer original'); return original(staging, target)
        with mock.patch.object(producer.os, 'link', side_effect=collision):
            with self.assertRaises(FileExistsError): producer.publish_json('owned_envelope.json', {'candidate': 1})
        self.assertEqual(final.read_bytes(), b'peer original')
        self.assertTrue((self.output / 'owned_envelope.json.pending').exists())

    def test_failed_staging_is_retained_without_visible_final(self):
        with mock.patch.object(producer.os, 'link', side_effect=OSError('private link stop')):
            with self.assertRaises(OSError): producer.publish_json('owned_envelope.json', {'candidate': 1})
        self.assertTrue((self.output / 'owned_envelope.json.pending').is_file())
        self.assertFalse((self.output / 'owned_envelope.json').exists())
        with self.assertRaises(FileExistsError): producer.publish_json('owned_envelope.json', {'retry': True})

    def test_unknown_publication_and_json_read_names_fail_before_io(self):
        with mock.patch.object(producer, '_plain', side_effect=AssertionError('IO')):
            with self.assertRaises(producer.EntrySupervisorError): producer.publish_json('../wrong.json', {})
            with self.assertRaises(producer.EntrySupervisorError): producer.read_json('wrong.json')

    def test_local_published_identity_rejects_same_byte_replacement(self):
        producer.publish_json('owned_envelope.json', {'candidate': 1})
        path = self.output / 'owned_envelope.json'; raw = path.read_bytes()
        changed = path.with_suffix('.replacement'); changed.write_bytes(raw); os.replace(changed, path)
        with self.assertRaises(producer.EntrySupervisorError): producer.published_identity('owned_envelope.json')
        self.assertEqual(path.read_bytes(), raw)

    def test_raw_artifact_read_has_one_original_open_not_hash_reparse_race(self):
        producer.publish_json('owned_envelope.json', {'candidate': 1})
        with mock.patch.object(producer, '_read_bound', side_effect=AssertionError('second read')):
            value, binding = producer.read_json('owned_envelope.json')
        self.assertEqual(value, {'candidate': 1}); self.assertGreater(binding['bytes'], 0)


if __name__ == '__main__':
    raise SystemExit(2)  # The separately frozen root CPU runner owns execution.
