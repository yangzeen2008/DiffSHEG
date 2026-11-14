"""Private CPU metadata/negative custody controls; no native capability minting.

Fixture receipts are validator inputs only. No test launches a process, opens a
Job, samples a native clock, reads a model/checkpoint or returns a successful
live native consumption receipt. The real positive handshake is separate.
"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import types
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_native_custody_v3 as custody
from assets import development_sampling_cpu_runtime_v1 as runtime


def fixture_envelope():
    """Pure fabricated candidate metadata; never an issuable native token."""
    base = Path('C:/E191_private_fixture/python.exe')
    binding = lambda path: dict(path=path, bytes=3, sha256='a' * 64)
    profile = dict(schema=runtime.SCHEMA, fixture_only=True, execution_ready=False,
        base_executable=str(base), base_version=[3, 9, 13], launch_flags=['-I', '-S', '-B'],
        worker_creation_flags=12, child_creation_flags=8,
        venv_config_binding=binding(runtime.CONFIG_PATH),
        psutil_bindings=[binding(path) for path in sorted(runtime.MODULE_FILES.values())],
        image_bindings=[binding(path) for path in sorted([str(base), str(base.parent / 'python39.dll')])])
    all_runtime = sorted([profile['venv_config_binding'], *profile['psutil_bindings'],
        *profile['image_bindings']], key=lambda row: row['path'])
    snapshot = dict(schema=runtime.SNAPSHOT_SCHEMA, profile=copy.deepcopy(profile),
        files=[dict(binding=copy.deepcopy(row), path=row['path'], device=1, inode=index + 1,
            size=row['bytes'], mtime_ns=123456) for index, row in enumerate(all_runtime)])
    sources = [binding(path) for path in custody.SOURCE_PATHS]
    frozen = {custody.HELPER_BINDING['path']: custody.HELPER_BINDING,
        custody.CLOSE_BINDING['path']: custody.CLOSE_BINDING,
        custody._qpc().CLOCK_BINDING['path']: custody._qpc().CLOCK_BINDING}
    sources = sorted([copy.deepcopy(frozen.get(row['path'], row)) for row in sources], key=lambda row: row['path'])
    source_snapshot = [dict(binding=copy.deepcopy(row), identity=dict(dev=1, inode=index + 1,
        size=row['bytes'], mtime_ns=123456, ctime_ns=123456)) for index, row in enumerate(sources)]
    owner = dict(pid=111, create_time=1234., executable=str(base), parent_pid=1, native_create_time_100ns=1111111)
    worker = dict(pid=222, create_time=1235., executable=str(base), parent_pid=111, native_create_time_100ns=2222222)
    descriptor = dict(schema=custody._qpc().SCHEMA, backend=custody._qpc().BACKEND,
        host_id='b' * 64, boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=10,
        owner_nonce='c' * 32, owner_pid=111, owner_create_time=1234., owner_start_tick=1000,
        owner_deadline_tick=10000, wall_seconds=900)
    return dict(schema=custody.ENVELOPE_SCHEMA, descriptor=descriptor, owner=owner, worker=worker,
        caps=copy.deepcopy(custody.CAPS), job_name='DUPLICATED_ORIGINAL_JOB_' + descriptor['owner_nonce'],
        command=[str(base), '-I', '-S', '-B', str(ROOT / 'assets/development_sampling_native_entry_worker_v3.py')],
        source_bindings=sources, source_snapshot=source_snapshot, runtime_profile=profile,
        runtime_snapshot=snapshot, material_profile=copy.deepcopy(custody.MATERIAL_PROFILE_METADATA),
        material_profile_sha256=custody.MATERIAL_PROFILE_SHA256, namespace=custody.NAMESPACE,
        duplicate_job_handle=444, cpu_only=True, actual_authority=False, gpu_capability_issued=False,
        model_authority=False, reference_authority=False)


def fixture_receipt(role='WORKER', tick=1200):
    envelope = fixture_envelope()
    sample = {key: envelope['descriptor'][key] for key in ('backend', 'host_id', 'boot_id', 'frequency_hz')}
    sample['tick'] = tick
    labels = ('identity_before', 'frequency_before', 'counter_before_validation',
        'frequency_after', 'identity_after', 'counter_after_validation')
    values = [[sample['host_id'], sample['boot_id']], 10, tick - 1, 10,
        [sample['host_id'], sample['boot_id']], tick]
    context = {key: copy.deepcopy(envelope[key]) for key in custody.CONTEXT_KEYS}
    return dict(context, schema=custody.RECEIPT_SCHEMA, role=role, cpu_only=True,
        native_observation_verified=True, cpu_entry_consumed=True,
        native_clock_sample=sample, native_clock_receipt=dict(status='NATIVE_SAMPLE_VALIDATED',
            loader='LOADED', calls=[dict(api=label, status='RETURNED', value=value)
                for label, value in zip(labels, values)]), material_files_current_verified=False,
        actual_authority=False, gpu_capability_issued=False, model_authority=False,
        reference_authority=False, model_calls=0, arrays_decoded=False,
        job_handle_access='ORIGINAL_PARENT' if role == 'PARENT' else 'QUERY_ONLY_WORKER')


class PureMetadataChecks(unittest.TestCase):
    def setUp(self): self.envelope = fixture_envelope()

    def test_candidate_validation_is_pure_and_returns_copy(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('I/O')), \
                mock.patch.object(custody, '_windows', side_effect=AssertionError('native')):
            result = custody.validate_envelope(self.envelope)
        result['caps']['field_calls'] = 1
        self.assertEqual(self.envelope['caps']['field_calls'], 10000)

    def test_e191_closure_requires_exact_frozen_popen_close_source(self):
        self.assertIn(custody.CLOSE_BINDING, self.envelope['source_bindings'])
        candidate = copy.deepcopy(self.envelope)
        row = next(row for row in candidate['source_bindings'] if row['path'] == custody.CLOSE_BINDING['path'])
        row['sha256'] = '0' * 64
        with mock.patch.object(Path, 'open', side_effect=AssertionError('IO')):
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_e190_namespace_and_envelope_schema_cannot_enter_new_custody(self):
        for field, bad in (('schema', 'development_sampling_native_cpu_envelope_v1'),
                ('namespace', 'logs/e190_native_entry_capability_20261011/cpu_native_entry_v1')):
            candidate = copy.deepcopy(self.envelope); candidate[field] = bad
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_persisted_receipt_both_roles_validates_without_authority(self):
        for role in ('PARENT', 'WORKER'):
            receipt = json.loads(json.dumps(fixture_receipt(role)))
            self.assertFalse(custody.validate_receipt(receipt)['actual_authority'])

    def test_original_full_caps_reject_reduced_or_boolean(self):
        for key in custody.CAPS:
            for changed in (1, True):
                candidate = copy.deepcopy(self.envelope); candidate['caps'][key] = changed
                with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_extra_envelope_field_rejected(self):
        self.envelope['native_authority'] = True
        with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(self.envelope)

    def test_cpu_flags_cannot_upgrade(self):
        for key in custody.RIGHT_KEYS:
            candidate = copy.deepcopy(self.envelope); candidate[key] = key != 'cpu_only'
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_original_owner_birth_pid_join(self):
        for key, value in (('pid', 112), ('create_time', 1234.1)):
            candidate = copy.deepcopy(self.envelope); candidate['owner'][key] = value
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_worker_parent_and_distinct_pid(self):
        for key, value in (('parent_pid', 112), ('pid', 111)):
            candidate = copy.deepcopy(self.envelope); candidate['worker'][key] = value
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_native_birth_requires_exact_positive_integer(self):
        for value in (True, 0, 1., -1):
            candidate = copy.deepcopy(self.envelope); candidate['worker']['native_create_time_100ns'] = value
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_finite_birth_rejects_nan(self):
        self.envelope['worker']['create_time'] = float('nan')
        with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(self.envelope)

    def test_fresh_namespace_nonce_label(self):
        for key, value in (('namespace', 'logs/e187_old'), ('job_name', 'arbitrary')):
            candidate = copy.deepcopy(self.envelope); candidate[key] = value
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_query_handle_rejects_bool_and_zero(self):
        for value in (True, 0, -1, '444'):
            candidate = copy.deepcopy(self.envelope); candidate['duplicate_job_handle'] = value
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_exact_worker_argv_flags_and_path(self):
        for index, value in ((0, 'wrong.exe'), (1, '-s'), (4, 'old_worker.py')):
            candidate = copy.deepcopy(self.envelope); candidate['command'][index] = value
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_runtime_profile_snapshot_join(self):
        self.envelope['runtime_snapshot']['profile']['worker_creation_flags'] = 8
        with self.assertRaises(ValueError): custody.validate_envelope(self.envelope)

    def test_runtime_requires_all_eight_files(self):
        self.envelope['runtime_snapshot']['files'].pop()
        with self.assertRaises(ValueError): custody.validate_envelope(self.envelope)

    def test_source_closure_missing_or_duplicate(self):
        for altered in (self.envelope['source_bindings'][:-1], self.envelope['source_bindings'] * 2):
            candidate = copy.deepcopy(self.envelope); candidate['source_bindings'] = altered
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_frozen_job_or_clock_binding_rejected(self):
        for path in (custody.HELPER_BINDING['path'], custody._qpc().CLOCK_BINDING['path']):
            candidate = copy.deepcopy(self.envelope)
            next(row for row in candidate['source_bindings'] if row['path'] == path)['sha256'] = 'f' * 64
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_source_snapshot_complete_order_and_identity(self):
        for kind in ('missing', 'reordered', 'size'):
            candidate = copy.deepcopy(self.envelope)
            if kind == 'missing': candidate['source_snapshot'].pop()
            if kind == 'reordered': candidate['source_snapshot'].reverse()
            if kind == 'size': candidate['source_snapshot'][0]['identity']['size'] += 1
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_source_traversal_and_large_file_rejected(self):
        for key, value in (('path', '../evil.py'), ('bytes', custody.MAX_FILE_BYTES + 1)):
            candidate = copy.deepcopy(self.envelope); candidate['source_bindings'][0][key] = value
            with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(candidate)

    def test_declared_material_label_cannot_claim_current(self):
        self.envelope['material_profile']['material_files_current_verified'] = True
        with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(self.envelope)

    def test_declared_material_hash_exact(self):
        self.envelope['material_profile_sha256'] = '0' * 64
        with self.assertRaises(custody.NativeCustodyError): custody.validate_envelope(self.envelope)

    def test_expired_original_clock_receipt(self):
        with self.assertRaises(custody.NativeCustodyError): custody.validate_receipt(fixture_receipt(tick=10000))

    def test_wrong_clock_domain(self):
        receipt = fixture_receipt(); receipt['native_clock_sample']['host_id'] = 'f' * 64
        with self.assertRaises(ValueError): custody.validate_receipt(receipt)

    def test_regressed_clock_trace_and_omitted_calls(self):
        for kind in ('regressed', 'missing', 'extra', 'order'):
            receipt = fixture_receipt(); calls = receipt['native_clock_receipt']['calls']
            if kind == 'regressed': calls[2]['value'] = 1201
            if kind == 'missing': calls.pop()
            if kind == 'extra': calls[0]['authority'] = True
            if kind == 'order': calls.reverse()
            with self.assertRaises(custody.NativeCustodyError): custody.validate_receipt(receipt)

    def test_clock_trace_bind_decision_tick_and_identity(self):
        receipt = fixture_receipt(); receipt['native_clock_receipt']['calls'][4]['value'][1] = 'other'
        with self.assertRaises(custody.NativeCustodyError): custody.validate_receipt(receipt)

    def test_only_documented_native_identity_tuples_normalized(self):
        receipt = fixture_receipt(); trace = receipt['native_clock_receipt']
        for index in (0, 4): trace['calls'][index]['value'] = tuple(trace['calls'][index]['value'])
        clock = types.SimpleNamespace(last_receipt=trace)
        result = custody._clock_receipt(clock, receipt['native_clock_sample'])
        self.assertIs(type(result['calls'][0]['value']), list)
        self.assertIs(type(trace['calls'][0]['value']), tuple)
        trace['calls'][1]['value'] = (10,)
        with self.assertRaises(custody.NativeCustodyError): custody._clock_receipt(clock, receipt['native_clock_sample'])

    def test_native_clock_integer_evidence_rejects_float(self):
        receipt = fixture_receipt(); receipt['native_clock_receipt']['calls'][1]['value'] = 10.
        with self.assertRaises(custody.NativeCustodyError): custody.validate_receipt(receipt)

    def test_receipt_cannot_claim_material_arrays_or_model(self):
        for key, changed in (('material_files_current_verified', True), ('arrays_decoded', True),
                ('model_calls', 1), ('job_handle_access', 'ALL_ACCESS')):
            receipt = fixture_receipt(); receipt[key] = changed
            with self.assertRaises(custody.NativeCustodyError): custody.validate_receipt(receipt)

    def test_gpu_refusal_precedes_every_io(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('I/O')), \
                mock.patch.object(custody, '_windows', side_effect=AssertionError('native')):
            with self.assertRaises(custody.NativeCustodyError): custody.require_real_gpu_capability(self.envelope)


class NegativeOpaqueCustodyChecks(unittest.TestCase):
    def test_original_close_binding_refuses_json_or_orphan_job_before_native(self):
        with mock.patch.object(custody, '_windows', side_effect=AssertionError('native')):
            for job in (fixture_envelope(), object.__new__(custody.NativeJob)):
                with self.assertRaises(custody.NativeCustodyError): custody.original_worker_close_binding(job, object())

    def test_replaced_original_handle_object_cannot_export_binding_or_consume(self):
        # Deliberately impossible private state, rejection only; no live Popen/Job minting.
        class InertPopen: pass
        job = object.__new__(custody.NativeJob); process = InertPopen()
        process.pid = 111; process._handle = object()
        custody._jobs[job] = dict(closed=False, process=process, process_handle_object=object(),
            process_handle=444, process_pid=111, process_birth=555)
        try:
            with mock.patch.object(custody.subprocess, 'Popen', InertPopen), \
                 mock.patch.object(custody, '_sample', side_effect=AssertionError('native clock')), \
                 mock.patch.object(custody, '_windows', side_effect=AssertionError('native')):
                with self.assertRaises(custody.NativeCustodyError): custody.original_worker_close_binding(job, process)
                with self.assertRaises(custody.NativeCustodyError): custody._live_check(dict(job=job, process=process), original=True)
        finally: del custody._jobs[job]

    def test_changed_original_pid_is_rejected_before_binding_export(self):
        class InertPopen: pass
        job = object.__new__(custody.NativeJob); process = InertPopen()
        process.pid = 112; process._handle = 444
        custody._jobs[job] = dict(closed=False, process=process, process_handle_object=process._handle,
            process_handle=444, process_pid=111, process_birth=555)
        try:
            with mock.patch.object(custody.subprocess, 'Popen', InertPopen), \
                 mock.patch.object(custody, '_sample', side_effect=AssertionError('native clock')), \
                 mock.patch.object(custody, '_windows', side_effect=AssertionError('native')):
                with self.assertRaises(custody.NativeCustodyError): custody.original_worker_close_binding(job, process)
        finally: del custody._jobs[job]

    def test_plain_json_cannot_consume_before_io(self):
        with mock.patch.object(custody, '_live_check', side_effect=AssertionError('native')):
            with self.assertRaises(custody.NativeCustodyError): custody.consume_cpu_custody(fixture_envelope())

    def test_public_token_constructor_and_job_constructor_refused(self):
        for constructor in (custody.NativeCpuCustody, custody.NativeJob):
            with self.assertRaises(custody.NativeCustodyError): constructor()

    def test_unregistered_exact_type_refused(self):
        orphan = object.__new__(custody.NativeCpuCustody)
        with mock.patch.object(custody, '_live_check', side_effect=AssertionError('native')):
            with self.assertRaises(custody.NativeCustodyError): custody.consume_cpu_custody(orphan)

    def test_cross_module_registry_refused(self):
        name = '_e191_private_fixture_foreign_registry'
        specification = importlib.util.spec_from_file_location(name, custody.__file__)
        foreign = importlib.util.module_from_spec(specification)
        exec(compile(Path(custody.__file__).read_bytes(), custody.__file__, 'exec'), foreign.__dict__)
        orphan = object.__new__(foreign.NativeCpuCustody)
        with mock.patch.object(custody, '_live_check', side_effect=AssertionError('native')):
            with self.assertRaises(custody.NativeCustodyError): custody.consume_cpu_custody(orphan)

    def test_spend_precedes_failure_and_preserves_original_exception(self):
        # Explicitly negative private state: never reaches a native observation
        # or a successful receipt, and has no production issuance provenance.
        token = object.__new__(custody.NativeCpuCustody)
        record = dict(valid=True, closed=False, consumed=False, role='WORKER')
        custody._tokens[token] = record
        failure = RuntimeError('private negative entered-check sentinel')
        def fail(*args, **kwargs):
            self.assertTrue(record['consumed']); raise failure
        try:
            with mock.patch.object(custody, '_live_check', side_effect=fail):
                with self.assertRaises(RuntimeError) as observed: custody.consume_cpu_custody(token)
            self.assertIs(observed.exception, failure)
            self.assertFalse(record['valid']); self.assertTrue(record['consumed'])
            with self.assertRaises(custody.NativeCustodyError): custody.consume_cpu_custody(token)
        finally: del custody._tokens[token]

    def test_envelope_wrong_role_never_exports_worker(self):
        token = object.__new__(custody.NativeCpuCustody)
        custody._tokens[token] = dict(valid=True, closed=False, consumed=False, role='WORKER')
        try:
            with self.assertRaises(custody.NativeCustodyError): custody.worker_envelope(token)
        finally: del custody._tokens[token]

    def test_original_owner_nonce_cannot_reissue_before_io(self):
        descriptor = fixture_envelope()['descriptor']; descriptor['owner_pid'] = os.getpid()
        nonce = descriptor['owner_nonce']; custody._owner_nonces.add(nonce)
        try:
            with mock.patch.object(Path, 'open', side_effect=AssertionError('I/O')), \
                    mock.patch.object(custody, '_windows', side_effect=AssertionError('native')):
                with self.assertRaises(custody.NativeCustodyError): custody.create_native_job(descriptor)
        finally: custody._owner_nonces.discard(nonce)

    def test_original_worker_entry_cannot_reissue_before_io(self):
        envelope = fixture_envelope(); envelope['worker']['pid'] = os.getpid()
        key = (envelope['descriptor']['owner_nonce'], os.getpid(), envelope['duplicate_job_handle'])
        custody._worker_entries.add(key)
        try:
            with mock.patch.object(custody, '_windows', side_effect=AssertionError('native')):
                with self.assertRaises(custody.NativeCustodyError): custody.issue_worker_custody(envelope)
        finally: custody._worker_entries.discard(key)

    def test_private_negative_membership_failure_closes_held_job_handle(self):
        # Private mocked failure only: never registers or consumes native
        # authority, and no mocked close receipt is published as native fact.
        envelope = fixture_envelope(); envelope['worker']['pid'] = os.getpid()
        key = (envelope['descriptor']['owner_nonce'], os.getpid(), envelope['duplicate_job_handle'])
        closed = []
        kernel = types.SimpleNamespace(GetCurrentProcess=lambda: 9999,
            CloseHandle=lambda handle: closed.append(handle) or 1)
        windows = types.SimpleNamespace(HANDLE=lambda handle: handle)
        failure = RuntimeError('private mocked membership failure')
        original_count = len(custody._tokens)
        try:
            with mock.patch.object(custody, '_windows', return_value=(None, windows, kernel)), \
                    mock.patch.object(custody, '_member_ids', return_value=[os.getpid()]), \
                    mock.patch.object(custody, '_in_job', side_effect=failure):
                with self.assertRaises(RuntimeError) as observed: custody.issue_worker_custody(envelope)
            self.assertIs(observed.exception, failure)
            self.assertEqual(closed, [444])
            self.assertTrue(failure.native_duplicate_close_receipt['close_handle_checked'])
            self.assertEqual(len(custody._tokens), original_count)
        finally: custody._worker_entries.discard(key)

    def test_private_observer_close_failure_preserves_primary(self):
        failure = RuntimeError('private original native identity failure')
        close_failure = OSError('private observer close failure')
        kernel = types.SimpleNamespace(OpenProcess=lambda *args: 777,
            CloseHandle=mock.Mock(side_effect=close_failure))
        windows = types.SimpleNamespace(HANDLE=lambda handle: handle)
        psutil = types.SimpleNamespace(Process=lambda pid: object())
        with mock.patch.object(custody, '_native_birth', side_effect=failure):
            with self.assertRaises(RuntimeError) as observed:
                custody._observe_process(psutil, (None, windows, kernel), 111)
        self.assertIs(observed.exception, failure)
        self.assertEqual(failure.native_observer_close_failure['close_failure_type'], 'OSError')
        kernel.CloseHandle.assert_called_once_with(777)


class BoundedSourceFixtureChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='e191_private_fixture_')
        self.root = Path(self.temp.name)
        self.bindings = fixture_envelope()['source_bindings']
        frozen = {custody.HELPER_BINDING['path'], custody.CLOSE_BINDING['path'], custody._qpc().CLOCK_BINDING['path']}
        for row in self.bindings:
            path = self.root / row['path']; path.parent.mkdir(parents=True, exist_ok=True)
            raw = (ROOT / row['path']).read_bytes() if row['path'] in frozen else b'cpu'
            path.write_bytes(raw); row['bytes'] = len(raw); row['sha256'] = hashlib.sha256(raw).hexdigest()

    def tearDown(self): self.temp.cleanup()

    def test_small_source_snapshot_recheck_same_original_inode(self):
        checks = []
        capture = lambda: custody.capture_source_files(self.bindings, check=lambda: checks.append(True), root=self.root)
        original = capture(); self.assertEqual(original, capture())
        self.assertGreater(len(checks), len(self.bindings) * 2)

    def test_replaced_same_bytes_changes_original_snapshot(self):
        capture = lambda: custody.capture_source_files(self.bindings, check=lambda: None, root=self.root)
        original = capture(); target = self.root / self.bindings[0]['path']
        replacement = target.with_suffix('.replacement'); replacement.write_bytes(target.read_bytes())
        replacement.replace(target)
        self.assertNotEqual(original, capture())

    def test_modified_bytes_refused(self):
        (self.root / self.bindings[0]['path']).write_bytes(b'bad')
        with self.assertRaises(custody.NativeCustodyError):
            custody.capture_source_files(self.bindings, check=lambda: None, root=self.root)

    def test_budget_exception_preserved_before_file_read(self):
        failure = RuntimeError('original CPU fixture budget stop')
        def check(): raise failure
        with mock.patch.object(Path, 'open', side_effect=AssertionError('read')):
            with self.assertRaises(RuntimeError) as observed:
                custody.capture_source_files(self.bindings, check=check, root=self.root)
        self.assertIs(observed.exception, failure)

    def test_file_growth_during_read_refused(self):
        target = self.root / self.bindings[0]['path']; count = [0]
        def check():
            count[0] += 1
            if count[0] == 3:
                with target.open('ab') as stream: stream.write(b'growth')
        with self.assertRaises(custody.NativeCustodyError):
            custody.capture_source_files(self.bindings, check=check, root=self.root)


if __name__ == '__main__':
    unittest.main()
