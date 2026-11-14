"""Private pure metadata joins and negative entry gates, no native execution.

The fabricated native envelope/receipt helpers exercise public pure validators.
No test issues or successfully consumes a native capability. Successful live
CPU entry is exclusively the separately frozen original Job handover.
"""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_native_custody_v3 as native
from assets import development_sampling_native_entry_support_v3 as support

# Compile this original small helper source; do not run its unittest entrypoint
# or treat its fixture metadata as process-local registered native custody.
_HELPER = ROOT / 'tests/regression/development_sampling_native_custody_v3_checks.py'
_SPEC = importlib.util.spec_from_file_location('_e191_private_support_metadata', _HELPER)
_FIXTURE = importlib.util.module_from_spec(_SPEC)
exec(compile(_HELPER.read_bytes(), str(_HELPER), 'exec'), _FIXTURE.__dict__)
fixture_envelope = _FIXTURE.fixture_envelope
fixture_receipt = _FIXTURE.fixture_receipt


def fixture_worker_entry(tick=1200):
    """Pure outer metadata only; never a successful live consumption mock."""
    receipt = fixture_receipt(tick=tick)
    return dict(schema=support.WORKER_SCHEMA, status=support.WORKER_STATUS, cpu_only=True,
        worker_native_consumption=receipt,
        context_join=support.validate_worker_entry_receipt(receipt, fixture_envelope()),
        actual_authority=False, gpu_capability_issued=False, model_authority=False,
        reference_authority=False, model_calls=0, arrays_decoded=False,
        material_files_current_verified=False, current_gpu_target_verified=False,
        native_gpu_proofs_issued=False, training_authorized=False)


class PureEntryChecks(unittest.TestCase):
    def test_old_native_receipt_and_old_worker_outer_cannot_join_new_entry(self):
        receipt = fixture_receipt(); receipt['schema'] = 'development_sampling_native_cpu_consumption_v1'
        with self.assertRaises(native.NativeCustodyError): support.validate_worker_entry_receipt(receipt, fixture_envelope())
        entry = fixture_worker_entry(); entry['schema'] = 'development_sampling_native_worker_entry_v1'
        with self.assertRaises(support.EntryError): support.validate_entry_pair(fixture_receipt('PARENT', tick=1300), entry, expected_context=fixture_envelope())

    def test_support_new_context_cannot_omit_frozen_close_source(self):
        context = fixture_envelope()
        context['source_bindings'] = [row for row in context['source_bindings'] if row['path'] != native.CLOSE_BINDING['path']]
        with mock.patch.object(Path, 'open', side_effect=AssertionError('IO')), \
             mock.patch.object(native, '_windows', side_effect=AssertionError('native')):
            with self.assertRaises(native.NativeCustodyError): support.validate_worker_entry_receipt(fixture_receipt(), context)

    def setUp(self):
        self.envelope = fixture_envelope()
        self.worker = fixture_receipt()

    def worker_join(self, receipt=None, context=None):
        return support.validate_worker_entry_receipt(
            self.worker if receipt is None else receipt,
            self.envelope if context is None else context)

    def pair(self, parent=None, worker=None):
        return support.validate_entry_pair(
            fixture_receipt('PARENT', tick=1300) if parent is None else parent,
            fixture_worker_entry() if worker is None else worker,
            expected_context=self.envelope)

    def test_pure_worker_join_never_grants_authority(self):
        result = self.worker_join()
        self.assertTrue(result['validation_only'])
        self.assertEqual(result['context_field_count'], 14)
        self.assertFalse(result['actual_admission'])
        for field in ('actual_authority', 'gpu_capability_issued', 'model_authority',
                'reference_authority', 'arrays_decoded', 'material_files_current_verified',
                'current_gpu_target_verified', 'native_gpu_proofs_issued', 'training_authorized'):
            self.assertIs(result[field], False)
        self.assertEqual(result['model_calls'], 0)

    def test_pure_pair_accepts_same_context_and_order(self):
        result = self.pair()
        self.assertTrue(result['validation_only'])
        self.assertFalse(result['actual_admission'])
        self.assertEqual((result['worker_observed_tick'], result['parent_observed_tick']), (1200, 1300))
        self.assertEqual(result['original_descriptor'], self.envelope['descriptor'])

    def test_metadata_join_has_no_file_or_native_observation(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('file')), \
                mock.patch.object(native, '_windows', side_effect=AssertionError('native')):
            worker = self.worker_join(); pair = self.pair()
        self.assertTrue(worker['validation_only']); self.assertTrue(pair['validation_only'])
        self.assertFalse(worker['actual_authority']); self.assertFalse(pair['actual_authority'])

    def test_persisted_json_has_explicit_same_pure_scope(self):
        result = self.worker_join(json.loads(json.dumps(self.worker)), json.loads(json.dumps(self.envelope)))
        self.assertTrue(result['validation_only']); self.assertFalse(result['actual_authority'])

    def test_returned_metadata_copies_do_not_mutate_inputs(self):
        result = self.worker_join()
        result['original_owner']['pid'] = 999
        result['source_bindings'][0]['sha256'] = 'f' * 64
        self.assertEqual(self.worker['owner']['pid'], 111)
        self.assertEqual(self.worker['source_bindings'], self.envelope['source_bindings'])

    def test_worker_role_must_be_exact(self):
        with self.assertRaises(ValueError): self.worker_join(fixture_receipt('PARENT'))

    def test_parent_role_must_be_exact(self):
        with self.assertRaises(ValueError): self.pair(parent=fixture_receipt())

    def test_query_only_worker_handle_access_required(self):
        self.worker['job_handle_access'] = 'ORIGINAL_PARENT'
        with self.assertRaises(ValueError): self.worker_join()

    def test_original_parent_handle_access_required(self):
        parent = fixture_receipt('PARENT', tick=1300); parent['job_handle_access'] = 'QUERY_ONLY_WORKER'
        with self.assertRaises(ValueError): self.pair(parent=parent)

    def test_all_context_fields_are_closed_and_joined(self):
        for field in native.CONTEXT_KEYS:
            changed = copy.deepcopy(self.worker)
            value = changed[field]
            if isinstance(value, dict): value['extra_private_field'] = 'changed'
            elif isinstance(value, list): value.reverse()
            elif isinstance(value, int): changed[field] += 1
            else: changed[field] += '_different'
            with self.subTest(field=field), self.assertRaises(ValueError): self.worker_join(changed)

    def test_independently_valid_changed_duplicate_fails_original_join(self):
        self.worker['duplicate_job_handle'] += 1
        native.validate_receipt(self.worker)
        with self.assertRaises(support.EntryError): self.worker_join()

    def test_independently_valid_changed_source_binding_fails_original_join(self):
        target = next(row for row in self.worker['source_bindings']
            if row['path'] == 'assets/development_sampling_native_custody_v3.py')
        target['sha256'] = 'f' * 64
        next(row for row in self.worker['source_snapshot']
            if row['binding']['path'] == target['path'])['binding']['sha256'] = 'f' * 64
        native.validate_receipt(self.worker)
        with self.assertRaises(support.EntryError): self.worker_join()

    def test_independently_valid_changed_source_inode_fails_original_join(self):
        self.worker['source_snapshot'][0]['identity']['inode'] += 1
        native.validate_receipt(self.worker)
        with self.assertRaises(support.EntryError): self.worker_join()

    def test_current_material_cannot_be_claimed(self):
        for field in ('material_files_current_verified', 'arrays_decoded'):
            changed = copy.deepcopy(self.worker); changed[field] = True
            with self.subTest(field=field), self.assertRaises(ValueError): self.worker_join(changed)

    def test_model_calls_exact_zero_not_boolean(self):
        for value in (True, 1, 0.0):
            changed = copy.deepcopy(self.worker); changed['model_calls'] = value
            with self.subTest(value=value), self.assertRaises(ValueError): self.worker_join(changed)

    def test_native_consumed_observation_required(self):
        for field in ('cpu_only', 'native_observation_verified', 'cpu_entry_consumed'):
            changed = copy.deepcopy(self.worker); changed[field] = False
            with self.subTest(field=field), self.assertRaises(ValueError): self.worker_join(changed)

    def test_receipt_authority_escalation_rejected(self):
        for field in ('actual_authority', 'gpu_capability_issued', 'model_authority', 'reference_authority'):
            changed = copy.deepcopy(self.worker); changed[field] = True
            with self.subTest(field=field), self.assertRaises(ValueError): self.worker_join(changed)

    def test_original_clock_domain_required(self):
        for field, value in (('host_id', 'f' * 64), ('boot_id', 'ffffffff-ffff-ffff-ffff-ffffffffffff'),
                ('frequency_hz', 11)):
            changed = copy.deepcopy(self.worker); changed['native_clock_sample'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): self.worker_join(changed)

    def test_original_start_boundary_valid_pure_metadata(self):
        result = self.worker_join(fixture_receipt(tick=1000))
        self.assertEqual(result['observed_tick'], 1000); self.assertFalse(result['actual_authority'])

    def test_tick_before_original_start_rejected(self):
        with self.assertRaises(ValueError): self.worker_join(fixture_receipt(tick=999))

    def test_original_deadline_is_exclusive(self):
        with self.assertRaises(ValueError): self.worker_join(fixture_receipt(tick=10000))

    def test_worker_consumption_precedes_parent_acceptance(self):
        with self.assertRaises(support.EntryError): self.pair(parent=fixture_receipt('PARENT', tick=1199))

    def test_pair_equal_observation_ticks_is_consistent(self):
        self.assertFalse(self.pair(parent=fixture_receipt('PARENT', tick=1200))['actual_authority'])

    def test_outer_entry_extra_key_rejected(self):
        worker = fixture_worker_entry(); worker['grant'] = True
        with self.assertRaises(support.EntryError): self.pair(worker=worker)

    def test_outer_entry_missing_key_rejected(self):
        worker = fixture_worker_entry(); del worker['training_authorized']
        with self.assertRaises(support.EntryError): self.pair(worker=worker)

    def test_outer_entry_scope_escalations_rejected(self):
        for field in ('actual_authority', 'gpu_capability_issued', 'model_authority', 'reference_authority',
                'arrays_decoded', 'material_files_current_verified', 'current_gpu_target_verified',
                'native_gpu_proofs_issued', 'training_authorized'):
            worker = fixture_worker_entry(); worker[field] = True
            with self.subTest(field=field), self.assertRaises(support.EntryError): self.pair(worker=worker)

    def test_outer_context_join_cannot_be_shortened_or_tampered(self):
        for kind in ('missing', 'authority', 'tick'):
            worker = fixture_worker_entry()
            if kind == 'missing': del worker['context_join']['original_owner']
            if kind == 'authority': worker['context_join']['actual_authority'] = True
            if kind == 'tick': worker['context_join']['observed_tick'] += 1
            with self.subTest(kind=kind), self.assertRaises(support.EntryError): self.pair(worker=worker)

    def test_outer_schema_status_and_calls_are_exact(self):
        for field, value in (('schema', 'old_entry'), ('status', 'PASS'), ('model_calls', True)):
            worker = fixture_worker_entry(); worker[field] = value
            with self.subTest(field=field), self.assertRaises(support.EntryError): self.pair(worker=worker)


class NegativeLiveGateChecks(unittest.TestCase):
    def test_plain_metadata_cannot_consume_before_adaptive_validation(self):
        with mock.patch.object(native, '_live_check', side_effect=AssertionError('native')), \
                mock.patch.object(native, 'validate_envelope', side_effect=AssertionError('adaptive')):
            with self.assertRaises(native.NativeCustodyError):
                support.consume_worker_entry(fixture_receipt(), expected_context={'bad': 'context'})

    def test_unregistered_exact_type_cannot_consume(self):
        orphan = object.__new__(native.NativeCpuCustody)
        with mock.patch.object(Path, 'open', side_effect=AssertionError('file')), \
                mock.patch.object(native, '_live_check', side_effect=AssertionError('native')):
            with self.assertRaises(native.NativeCustodyError):
                support.consume_worker_entry(orphan, expected_context=fixture_envelope())

    def test_original_consumer_failure_is_preserved_and_no_join_runs(self):
        failure = RuntimeError('private negative original consumer stop')
        with mock.patch.object(native, 'consume_cpu_custody', side_effect=failure) as consumer, \
                mock.patch.object(support, 'validate_worker_entry_receipt', side_effect=AssertionError('adaptive')):
            with self.assertRaises(RuntimeError) as observed:
                support.consume_worker_entry(object(), expected_context={'bad': 'context'})
        self.assertIs(observed.exception, failure); consumer.assert_called_once()

    def test_gpu_backend_frontdoor_unconditionally_refuses_cpu_metadata_before_io(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('file')), \
                mock.patch.object(native, '_windows', side_effect=AssertionError('native')):
            for value in (fixture_envelope(), fixture_receipt(), object.__new__(native.NativeCpuCustody), None):
                with self.subTest(value=type(value).__name__), self.assertRaises(native.NativeCustodyError):
                    support.require_real_backend_capability(value)

    def test_default_and_unknown_cli_are_descriptive_without_native_or_files(self):
        with mock.patch.object(support, '_native', side_effect=AssertionError('native import')), \
                mock.patch.object(Path, 'open', side_effect=AssertionError('file')):
            for argv, expected in (([], 0), (['--describe'], 0), (['--run-actual'], 2)):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(support.main(argv), expected)
                value = json.loads(output.getvalue())
                self.assertFalse(value['actual_authority']); self.assertEqual(value['model_calls'], 0)

    def test_description_is_declared_material_metadata_without_current_proof(self):
        with mock.patch.object(support, '_native', side_effect=AssertionError('native import')):
            value = support.describe()
        self.assertTrue(value['material_binding_metadata_only'])
        self.assertFalse(value['material_files_current_verified'])
        self.assertEqual(value['original_material_profile_sha256'], native.MATERIAL_PROFILE_SHA256)


if __name__ == '__main__':
    unittest.main()
