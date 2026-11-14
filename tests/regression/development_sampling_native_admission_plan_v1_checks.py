"""Fresh source-bound preparation controls; no native or model admission.

Current frozen source bytes supply the selected functions. Synthetic metadata
and the E221 R2 pure leaf fixtures are exercised without calling old test
methods. A CPU success remains a preparation result, never a live capability.
"""
import ast
from contextlib import ExitStack, redirect_stdout
import copy
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

from assets import development_sampling_native_admission_plan_v1 as plan_module
from assets import development_sampling_native_model_init_bootstrap_v11 as boot
from assets import development_sampling_native_model_init_parent_v11 as parent
from assets import development_sampling_model_init_admission_v11 as admission
from assets import development_sampling_actual_model_monitor_v11 as monitors
from assets import development_sampling_native_gpu_target_v11 as targets
from assets import development_sampling_inference_source_loader_v12 as loader
from assets import development_sampling_diagnostic_spans_v1 as spans
from assets import development_sampling_cleanup_ledger_shield_v1 as shield
from tests.regression.development_sampling_full_guard_wiring_v2_checks import (
    Timer, fake_guard, counts, parent_original_fixture, raw_source)

ROOT = Path(__file__).absolute().parents[2]
OUT = ROOT / 'logs/e222_native_admission_plan_20261012'
CASE_FACTS = {}


def base_plan():
    return json.loads((OUT / 'integration_plan_v1.json').read_bytes())['preparation_contract']


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def raw_binding(name, raw):
    return dict(path=OUT.relative_to(ROOT).as_posix() + '/' + name,
        bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def matrix_fixture():
    prepared = base_plan()
    raw_protocol = (OUT / 'protocol_v1.json').read_bytes()
    protocol_binding = raw_binding('protocol_v1.json', raw_protocol)
    marker = encoded(dict(attempt=1, automatic_retries=0, protocol_binding=protocol_binding))
    review = encoded(dict(status='PASS', blocking_findings=[], protocol_binding=protocol_binding,
        frozen_probe_sources=prepared['frozen_probe_sources']))
    log = ('\n'.join(case + ' ... ok' for case in prepared['control_cases'])
        + '\n\n----------------------------------------------------------------------\nRan 50 tests in 0.001s\n\nOK\n').encode()
    stdout = encoded(dict(status='PASS', tests=50, failures=0, errors=0, skipped=0,
        native_jobs=0, model_calls=0, optimizer_updates=0, arrays_decoded=False, control_attempts=1))
    args = dict(raw_stdout=stdout, protocol_binding=protocol_binding,
        log_binding=raw_binding('controls_stderr_v1.txt', log),
        stdout_binding=raw_binding('controls_stdout_v1.txt', stdout),
        marker_binding=raw_binding('controls_consumed_v1.json', marker),
        source_review=review, source_review_binding=raw_binding('source_peer_review_v1.json', review))
    receipt = dict(schema=plan_module.RECEIPT_SCHEMA, status='PASS', tests=50, fresh_tests=50,
        retained_tests=0, failures=0, errors=0, skipped=0, control_attempts=1,
        protocol_binding=protocol_binding, sources=prepared['frozen_probe_sources'],
        log_binding=args['log_binding'], stdout_binding=args['stdout_binding'],
        marker_binding=args['marker_binding'], source_review_binding=args['source_review_binding'],
        observations=copy.deepcopy(plan_module.OBSERVATIONS))
    return dict(plan=prepared, receipt=receipt, marker=marker, log=log, args=args)


def verify(fixture):
    return plan_module.verify_prelaunch_controls(fixture['plan'], fixture['receipt'],
        fixture['marker'], fixture['log'], **fixture['args'])


def replace_raw(fixture, kind, raw):
    names = dict(marker='controls_consumed_v1.json', log='controls_stderr_v1.txt',
        stdout='controls_stdout_v1.txt', review='source_peer_review_v1.json')
    binding = raw_binding(names[kind], raw)
    if kind in ('marker', 'log'):
        fixture[kind] = raw
        key = 'marker_binding' if kind == 'marker' else 'log_binding'
    elif kind == 'stdout':
        fixture['args']['raw_stdout'] = raw; key = 'stdout_binding'
    else:
        fixture['args']['source_review'] = raw; key = 'source_review_binding'
    fixture['args'][key] = binding; fixture['receipt'][key] = binding


def audit_inputs():
    protocol = json.loads((OUT / 'protocol_v1.json').read_bytes())
    bindings = {row['binding']['path']:row['binding'] for row in protocol['frozen_probe_sources']}
    payloads = {name:(ROOT / name).read_bytes() for name in bindings}
    for name, raw in payloads.items():
        if (len(raw), hashlib.sha256(raw).hexdigest()) != (bindings[name]['bytes'], bindings[name]['sha256']):
            raise AssertionError('Frozen E222 source raw: ' + name)
    return payloads, bindings


def save(case, **facts):
    value = dict(synthetic_only=True, preparation_only=True, actual_authority=False,
        can_launch=False, native_calls=0, model_calls=0, gpu_calls=0,
        physical_release_certified=False, **facts)
    CASE_FACTS[case] = json.loads(json.dumps(value, allow_nan=False))


def context_fixture():
    prepared = base_plan()
    protocol = dict(sources=copy.deepcopy(prepared['frozen_probe_sources']),
        runtime_profile=copy.deepcopy(prepared['runtime_snapshot']['profile']),
        runtime_snapshot=copy.deepcopy(prepared['runtime_snapshot']))
    executable = protocol['runtime_profile']['base_executable']
    descriptor = dict(schema='development_sampling_owned_qpc_clock_v1',
        backend='WINDOWS_QPC_RAW_V1', host_id='a' * 64,
        boot_id='00000000-0000-0000-0000-000000000000', frequency_hz=10,
        owner_nonce='b' * 32, owner_pid=100, owner_create_time=1.0,
        owner_start_tick=100, owner_deadline_tick=9100, wall_seconds=900)
    owner = dict(pid=100, create_time=1.0, executable=executable, parent_pid=99,
        native_create_time_100ns=116444736010000000)
    worker = dict(pid=101, create_time=2.0, executable=executable, parent_pid=100,
        native_create_time_100ns=116444736020000000)
    value = dict(schema=boot.CONTEXT_SCHEMA, descriptor=descriptor, owner=owner,
        worker=worker, command=[executable, '-I', '-S', '-B', str(ROOT / boot.WORKER),
            '--native-model-init-worker'], job_name='DUPLICATED_ORIGINAL_JOB_' + descriptor['owner_nonce'],
        query_handle=7, source_bindings=[row['binding'] for row in protocol['sources']],
        source_snapshot=copy.deepcopy(protocol['sources']),
        runtime_profile=copy.deepcopy(protocol['runtime_profile']),
        runtime_snapshot=copy.deepcopy(protocol['runtime_snapshot']), caps=copy.deepcopy(boot.CAPS))
    return value, protocol


class NativeAdmissionPlanChecks(unittest.TestCase):
    def test_prelaunch_valid_fifty_fresh_metadata_still_blocks_native_activation(self):
        fixture = matrix_fixture(); result = verify(fixture)
        self.assertEqual(result['status'], 'CPU_METADATA_VALID_NATIVE_ACTIVATION_BLOCKED')
        self.assertTrue(result['metadata_only']); self.assertIs(result['can_launch'], False)
        save(self._testMethodName, current_fresh_cases=50, retained_cases=0,
            synthetic_raw_validation_returned=True, activation_blocked=True)

    def test_plan_closed_keys_schema_and_preparation_policy(self):
        for key, value in (('schema', 'wrong'), ('new_native_authority', True)):
            prepared = base_plan(); prepared[key] = value
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        for key in base_plan()['policy']:
            prepared = base_plan(); original = prepared['policy'][key]
            prepared['policy'][key] = not original if type(original) is bool else 'changed'
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        save(self._testMethodName, policy_fields_closed=True, schema_and_extra_key_rejected=True)

    def test_plan_fifty_unique_current_names_cannot_use_retained_forty_two(self):
        for fresh, retained in ((50, 42), (8, 42), (True, 0), (49, 0)):
            prepared = base_plan(); prepared['fresh_control_tests'] = fresh; prepared['retained_control_tests'] = retained
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        for names in ([], base_plan()['control_cases'][:-1], [base_plan()['control_cases'][0]] * 50):
            prepared = base_plan(); prepared['control_cases'] = names
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        save(self._testMethodName, old_effective_42_not_reused_as_fresh=True, exact_fifty_required=True)

    def test_plan_current_control_source_binding_and_class_are_explicit(self):
        prepared = base_plan(); prepared['control_source_binding']['path'] = 'tests/regression/old_checks.py'
        with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        for name in ('', 'ForeignChecks', None):
            prepared = base_plan(); prepared['control_class'] = name
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        save(self._testMethodName, current_test_source_and_class_required=True)

    def test_plan_nine_canonical_roles_guard_binding_and_nineteen_stage_closure(self):
        for field in ('canonical_bindings', 'guard_timing_binding'):
            prepared = base_plan(); prepared[field] = {}
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        for stage_ids in ([], base_plan()['stage_ids'][:-1], ['worker_check_total'] * 19):
            prepared = base_plan(); prepared['stage_ids'] = stage_ids
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        save(self._testMethodName, canonical_roles_required=9, exact_stage_ids_required=19)

    def test_plan_source_rows_identity_types_order_and_input_caps(self):
        for key, value in (('device', True), ('inode', 0), ('size', -1), ('mtime_ns', True), ('ctime_ns', 0)):
            prepared = base_plan(); prepared['frozen_probe_sources'][0]['identity'][key] = value
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        prepared = base_plan(); prepared['frozen_probe_sources'].reverse()
        with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        prepared = base_plan(); prepared['frozen_probe_sources'][0]['binding']['bytes'] = (1 << 20) + 1
        with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        save(self._testMethodName, source_identity_type_order_and_file_cap_rejected=True)

    def test_plan_runtime_eight_files_exact_schema_and_binding_types(self):
        for count in (0, 7, 9):
            prepared = base_plan(); files = prepared['runtime_snapshot']['files']
            prepared['runtime_snapshot']['files'] = files[:count] if count < 8 else files + [copy.deepcopy(files[0])]
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        prepared = base_plan(); prepared['runtime_snapshot']['files'][0]['binding']['bytes'] = True
        with self.assertRaises(ValueError): plan_module.validate_preparation_plan(prepared)
        save(self._testMethodName, eight_runtime_raw_declarations_required=True, bool_byte_count_rejected=True)

    def test_prelaunch_source_review_status_failure_and_blocking_findings_rejected(self):
        for field, value in (('status', 'FAIL'), ('blocking_findings', ['unresolved'])):
            fixture = matrix_fixture(); review = json.loads(fixture['args']['source_review']); review[field] = value
            replace_raw(fixture, 'review', encoded(review))
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, incomplete_source_reviews_rejected=2)

    def test_prelaunch_source_review_protocol_and_frozen_rows_exact_join(self):
        for field, value in (('protocol_binding', {}), ('frozen_probe_sources', [])):
            fixture = matrix_fixture(); review = json.loads(fixture['args']['source_review']); review[field] = value
            replace_raw(fixture, 'review', encoded(review))
            with self.assertRaises(ValueError): verify(fixture)
        fixture = matrix_fixture(); review = json.loads(fixture['args']['source_review'])
        zero = next(row for row in review['frozen_probe_sources'] if row['binding']['path'] == 'utils/__init__.py')
        self.assertEqual(zero['binding']['bytes'], 0)
        zero['binding']['bytes'] = False; zero['identity']['size'] = False
        replace_raw(fixture, 'review', encoded(review))
        with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, source_review_protocol_and_rows_join_required=True,
            boolean_zero_cannot_replace_exact_source_integer=True)

    def test_prelaunch_marker_exact_once_types_and_no_automatic_retry(self):
        for field, value in (('attempt', True), ('attempt', 2), ('automatic_retries', False), ('automatic_retries', 1)):
            fixture = matrix_fixture(); marker = json.loads(fixture['marker']); marker[field] = value
            replace_raw(fixture, 'marker', encoded(marker))
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, typed_one_attempt_marker_required=True)

    def test_prelaunch_marker_raw_length_and_sha_cannot_be_substituted(self):
        for field, value in (('bytes', 1), ('sha256', '0' * 64)):
            fixture = matrix_fixture(); changed = dict(fixture['args']['marker_binding']); changed[field] = value
            fixture['args']['marker_binding'] = changed; fixture['receipt']['marker_binding'] = changed
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, original_marker_raw_binding_required=True)

    def test_prelaunch_aggregate_fresh_fifty_retained_zero_exact_integer_counts(self):
        for field, value in (('tests', 8), ('tests', True), ('fresh_tests', 49),
                ('retained_tests', 42), ('control_attempts', 2)):
            fixture = matrix_fixture(); fixture['receipt'][field] = value
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, fresh_fifty_not_aggregate_old_controls=True)

    def test_prelaunch_aggregate_failure_error_skip_and_partial_status_never_pass(self):
        for field, value in (('status', 'FAIL'), ('failures', 1), ('errors', 1), ('skipped', 1), ('failures', False)):
            fixture = matrix_fixture(); fixture['receipt'][field] = value
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, any_failed_skipped_or_unknown_case_rejected=True)

    def test_prelaunch_stdout_duplicate_keys_and_nonfinite_json_denied(self):
        for raw in (b'{"status":"PASS","status":"PASS"}', b'{"tests":NaN}', b'{"tests":Infinity}'):
            fixture = matrix_fixture(); replace_raw(fixture, 'stdout', raw)
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, ambiguous_or_nonfinite_stdout_rejected=3)

    def test_prelaunch_stdout_closed_keys_and_exact_typed_case_result(self):
        for field, value in (('tests', True), ('tests', 49), ('errors', False), ('skipped', 1), ('extra', False)):
            fixture = matrix_fixture(); value_dict = json.loads(fixture['args']['raw_stdout']); value_dict[field] = value
            replace_raw(fixture, 'stdout', encoded(value_dict))
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, exact_fifty_stdout_schema_required=True)

    def test_prelaunch_stdout_raw_byte_count_and_sha_binding_required(self):
        for field, value in (('bytes', True), ('bytes', 1), ('sha256', '0' * 64)):
            fixture = matrix_fixture(); changed = dict(fixture['args']['stdout_binding']); changed[field] = value
            fixture['args']['stdout_binding'] = changed; fixture['receipt']['stdout_binding'] = changed
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, current_stdout_raw_binding_required=True)

    def test_prelaunch_stderr_raw_byte_count_and_sha_binding_required(self):
        for field, value in (('bytes', True), ('bytes', 1), ('sha256', '0' * 64)):
            fixture = matrix_fixture(); changed = dict(fixture['args']['log_binding']); changed[field] = value
            fixture['args']['log_binding'] = changed; fixture['receipt']['log_binding'] = changed
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, current_stderr_raw_binding_required=True)

    def test_prelaunch_fifty_named_headers_no_duplicate_missing_or_extra_cases(self):
        fixture = matrix_fixture(); first = fixture['plan']['control_cases'][0] + ' ... ok\n'
        for edit in (lambda text: text.replace(first, '', 1), lambda text: first + text,
                lambda text: text.replace(first, 'test_foreign (foreign.Checks) ... ok\n', 1)):
            current = matrix_fixture(); replace_raw(current, 'log', edit(current['log'].decode()).encode())
            with self.assertRaises(ValueError): verify(current)
        save(self._testMethodName, missing_duplicate_and_foreign_headers_rejected=True)

    def test_prelaunch_failed_unknown_and_skipped_named_headers_not_promoted(self):
        for status in ('FAIL', 'ERROR', 'skipped', 'unknown'):
            fixture = matrix_fixture(); changed = fixture['log'].replace(b' ... ok', (' ... ' + status).encode(), 1)
            replace_raw(fixture, 'log', changed)
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, non_ok_case_headers_rejected=4)

    def test_prelaunch_ran_fifty_summary_and_terminal_ok_exactly_once(self):
        for edit in (lambda raw: raw.replace(b'Ran 50 tests', b'Ran 49 tests'),
                lambda raw: raw.replace(b'\nOK\n', b'\nFAILED\n'),
                lambda raw: raw.replace(b'\nOK\n', b'\nOK\n\nOK\n'),
                lambda raw: raw + b'\nRan 50 tests in 0.001s\n\nOK\n'):
            fixture = matrix_fixture(); replace_raw(fixture, 'log', edit(fixture['log']))
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, incomplete_or_duplicate_terminal_summaries_rejected=True)

    def test_prelaunch_zero_execution_observations_exact_typed_closed_fields(self):
        for field, original in plan_module.OBSERVATIONS.items():
            fixture = matrix_fixture()
            fixture['receipt']['observations'][field] = True if type(original) is bool else True
            with self.assertRaises(ValueError): verify(fixture)
        fixture = matrix_fixture(); fixture['receipt']['observations']['new_authority'] = False
        with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, observation_fields_tested=len(plan_module.OBSERVATIONS),
            no_execution_vector_closed=True)

    def test_prelaunch_receipt_closed_keys_protocol_sources_and_review_bindings(self):
        for field, value in (('schema', 'wrong'), ('extra', False), ('protocol_binding', {}),
                ('sources', []), ('source_review_binding', {})):
            fixture = matrix_fixture(); fixture['receipt'][field] = value
            with self.assertRaises(ValueError): verify(fixture)
        save(self._testMethodName, receipt_cannot_substitute_source_protocol_or_review=True)

    def test_context_closed_schema_and_exact_keys(self):
        for change in (lambda v: v.update(schema='wrong'), lambda v: v.update(authority=True),
                lambda v: v.pop('owner')):
            value, protocol = context_fixture(); change(value)
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, malformed_contracts_rejected=3)

    def test_context_source_binding_and_snapshot_same_original_join(self):
        for field in ('source_bindings', 'source_snapshot'):
            value, protocol = context_fixture(); value[field] = []
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, independently_changed_source_fields_rejected=2)

    def test_context_runtime_profile_and_eight_file_snapshot_join(self):
        for field in ('runtime_profile', 'runtime_snapshot'):
            value, protocol = context_fixture(); value[field] = {}
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, independently_changed_runtime_fields_rejected=2)

    def test_context_resource_caps_cannot_be_added_or_extended(self):
        for key, replacement in (('wall_seconds', 901), ('field_calls', 10001), ('new_authority', True)):
            value, protocol = context_fixture(); value['caps'][key] = replacement
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, resource_extensions_rejected=3)

    def test_context_descriptor_closed_schema_backend_and_domain_fields(self):
        for key, replacement in (('schema', 'wrong'), ('backend', 'SYNTHETIC'),
                ('host_id', ''), ('boot_id', ''), ('extra', 1)):
            value, protocol = context_fixture(); value['descriptor'][key] = replacement
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, invalid_descriptor_fields_rejected=5)

    def test_context_qpc_integer_types_and_original_nine_hundred_seconds(self):
        for key, replacement in (('frequency_hz', True), ('frequency_hz', 0),
                ('owner_start_tick', True), ('owner_deadline_tick', 9101), ('wall_seconds', 901)):
            value, protocol = context_fixture(); value['descriptor'][key] = replacement
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, typed_QPC_contracts_rejected=5, lifetime_extension=False)

    def test_context_nonce_exact_lowercase_thirty_two_hex(self):
        for nonce in (None, '', 'b' * 31, 'B' * 32, 'g' * 32):
            value, protocol = context_fixture(); value['descriptor']['owner_nonce'] = nonce
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, malformed_nonces_rejected=5)

    def test_context_owner_worker_pid_parent_and_distinct_process_join(self):
        for role, key, replacement in (('owner', 'pid', 102), ('worker', 'parent_pid', 99),
                ('worker', 'pid', 100), ('worker', 'pid', True)):
            value, protocol = context_fixture(); value[role][key] = replacement
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, inconsistent_process_metadata_rejected=4, actual_process_observed=False)

    def test_context_create_time_native_birth_exact_types_and_finite_values(self):
        for role, key, replacement in (('owner', 'create_time', True), ('worker', 'create_time', math.nan),
                ('worker', 'native_create_time_100ns', True), ('owner', 'native_create_time_100ns', 0)):
            value, protocol = context_fixture(); value[role][key] = replacement
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, typed_birth_metadata_rejected=4, native_birth_freshly_queried=False)

    def test_context_query_handle_positive_integer_and_original_job_name(self):
        for handle in (True, 0, -1, '7'):
            value, protocol = context_fixture(); value['query_handle'] = handle
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        value, protocol = context_fixture(); value['job_name'] = 'FOREIGN_JOB'
        with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, invalid_query_and_job_metadata_rejected=5, duplicate_handle_rights_observed=False)

    def test_context_isolated_worker_command_canonical_flags_path_and_role(self):
        for position, replacement in ((1, '-s'), (2, '-E'), (3, ''), (4, 'foreign.py'), (5, '--parent')):
            value, protocol = context_fixture(); value['command'][position] = replacement
            with self.assertRaises(RuntimeError): boot.validate_context(value, protocol)
        save(self._testMethodName, changed_direct_worker_commands_rejected=5)

    def test_context_canonical_image_and_valid_metadata_return_no_live_authority(self):
        value, protocol = context_fixture(); self.assertIs(boot.validate_context(value, protocol), value)
        for role in ('owner', 'worker'):
            changed = copy.deepcopy(value); changed[role]['executable'] = 'foreign-python'
            with self.assertRaises(RuntimeError): boot.validate_context(changed, protocol)
        save(self._testMethodName, original_context_object_returned=True,
            metadata_consistency_only=True, live_registration_observed=False)

    def test_forged_native_worker_none_unregistered_and_foreign_class_denied(self):
        with self.assertRaises(RuntimeError): boot.NativeWorkerObservation()
        forged = object.__new__(boot.NativeWorkerObservation)
        for token in (None, {}, object(), forged):
            with self.assertRaises(RuntimeError): boot._record(token)
        save(self._testMethodName, invalid_native_worker_tokens_rejected=5, entry_issued=False)

    def test_forged_model_capability_factory_and_weak_registry_denied(self):
        with self.assertRaises(ValueError): admission.ModelInitCapability()
        forged = object.__new__(admission.ModelInitCapability)
        for token in (None, {}, object(), forged):
            with self.assertRaises(ValueError): admission._record(token)
        save(self._testMethodName, invalid_model_capabilities_rejected=5, capability_issued=False)

    def test_forged_monitor_exact_type_local_registry_and_capability_denied(self):
        with self.assertRaises(ValueError): monitors.ActualModelMonitor()
        forged = object.__new__(monitors.ActualModelMonitor)
        for token in (None, {}, object(), forged):
            with self.assertRaises(ValueError): monitors._pure_record(token)
        save(self._testMethodName, invalid_monitor_objects_rejected=5, monitor_issued=False)

    def test_forged_target_source_session_and_model_handle_factories_denied(self):
        with self.assertRaises(ValueError): targets.TargetObservation()
        with self.assertRaises(loader.SourceLoaderError): loader.Session()
        backend = importlib.import_module('assets.development_sampling_source_bound_model_init_backend_v11')
        with self.assertRaises(backend.frozen.SourceCostError): backend.ModelInitHandle()
        forged = object.__new__(backend.ModelInitHandle)
        with self.assertRaises(backend.frozen.SourceCostError): backend._handle_record(forged)
        save(self._testMethodName, invalid_target_session_handle_factories_rejected=4,
            inference_source_execution_performed=False)

    def test_guard_no_wait_full_original_leaf_order_and_three_qpc_samples(self):
        plain = fake_guard(); plain.bound['_check_unobserved'](plain.state, 'fresh_w0')
        guard = fake_guard(); remaining = guard.check('fresh_w0')
        self.assertEqual(guard.trace, plain.trace); self.assertEqual(counts(guard), counts(plain))
        self.assertEqual(guard.leaf_counts['clock.sample']['attempted'], 3)
        self.assertEqual(guard.leaf_counts['stop.lstat']['attempted'], 2)
        self.assertEqual(guard.leaf_counts['export_bytes']['attempted'], 2)
        self.assertGreater(remaining, 0)
        save(self._testMethodName, leaf_counts=counts(guard), original_leaf_order=True)

    def test_guard_two_wait_singleton_budget_query_sleep_counts_original_order(self):
        config = dict(members=[[101, 103], [101, 103], [101]])
        plain = fake_guard(config); plain.bound['_check_unobserved'](plain.state, 'fresh_w2')
        guard = fake_guard(config); guard.check('fresh_w2')
        self.assertEqual(guard.trace, plain.trace)
        for stage, count in (('clock.sample', 7), ('stop.lstat', 6), ('export_bytes', 6),
                ('native.members', 3), ('sleep', 2)):
            self.assertEqual(guard.leaf_counts[stage]['attempted'], count)
        save(self._testMethodName, leaf_counts=counts(guard), original_leaf_order=True,
            scripted_waits=2, physical_singleton_verified=False)

    def test_guard_valid_typed_stop_budget_veto_before_members_rss_and_exports(self):
        guard = fake_guard(dict(stop=True))
        with self.assertRaisesRegex(RuntimeError, 'OWNED_STOP'): guard.check('fresh_stop')
        self.assertIsNotNone(guard.state['stop_observation'])
        for stage in ('native.members', 'rss', 'export_bytes'): self.assertNotIn(stage, guard.leaf_counts)
        save(self._testMethodName, leaf_counts=counts(guard), stop_captured=True,
            no_members_rss_or_exports_after_STOP=True)

    def test_guard_stop_bool_pid_and_foreign_nonce_do_not_latch_valid_stop(self):
        facts = []
        for field, replacement in (('owner_pid', True), ('owner_nonce', 'a' * 32)):
            stop = dict(schema=boot.STOP_SCHEMA, owner_nonce='b' * 32, owner_pid=100,
                owner_native_create_time_100ns=10000, stop=True)
            stop[field] = replacement; guard = fake_guard(dict(stop=stop))
            with self.assertRaises(RuntimeError): guard.check('fresh_invalid_stop')
            self.assertIsNone(guard.state['stop_observation'])
            facts.append(dict(field=field, leaf_counts=counts(guard)))
        save(self._testMethodName, rejected_STOP_cases=facts, valid_stop_latched=False)

    def test_guard_domain_regression_inclusive_deadline_save_only_returned_prefix(self):
        sample = dict(backend='WINDOWS_QPC_RAW_V1', host_id='b' * 64,
            boot_id='00000000-0000-0000-0000-000000000000', frequency_hz=10, tick=101)
        facts = []
        for name, ticks, expected_last in (('domain', [sample], 100), ('regression', [99], 100),
                ('deadline', [2500], 2500)):
            guard = fake_guard(dict(ticks=ticks))
            with self.assertRaises(BaseException): guard.check('fresh_' + name)
            self.assertEqual(guard.state['last_tick'], expected_last)
            self.assertNotIn('identity.check_plan', guard.leaf_counts)
            facts.append(dict(kind=name, saved_last_tick=expected_last, leaf_counts=counts(guard)))
        save(self._testMethodName, rejected_clock_prefixes=facts, lifetime_renewed=False)

    def test_guard_diagnostic_veto_preserves_returned_facts_and_original_failure_object(self):
        guard = fake_guard(timer=Timer([OSError('diagnostic endpoint fault')] + list(range(1, 1000))))
        with self.assertRaises(RuntimeError) as caught: guard.check('fresh_diagnostic_veto')
        self.assertGreater(caught.exception.guard_timing_partial['returned_remaining_seconds'], 0)
        self.assertEqual(guard.leaf_counts['clock.sample']['attempted'], 3)
        original = OSError('original identity gate failure')
        failed = fake_guard(dict(failures={'identity.check_plan': original}),
            Timer([RuntimeError('secondary diagnostic timer')] * 64))
        with self.assertRaises(OSError) as error: failed.check('fresh_original_failure')
        self.assertIs(error.exception, original); self.assertNotIn('observer.OWNER', failed.leaf_counts)
        save(self._testMethodName, returned_before_veto=True, original_error_object_preserved=True,
            successful_operation_leaf_counts=counts(guard), failed_prefix=counts(failed))

    def test_cleanup_critical_ledger_failure_preserves_first_cause_and_shared_two_seconds(self):
        execution = OSError('original execution failure'); clock_error = RuntimeError('original cleanup clock')
        ledger_error = OSError('secondary ledger failure')
        def remember(stage, error): raise ledger_error
        ledger = parent.ParentFailureLedger(remember); ledger.record('execution', execution)
        original, process, job, closer, debug, clock, trace = parent_original_fixture(clock_error=clock_error)
        token = shield.CleanupAttempt()
        result = parent._guarded_parent_cleanup(original, process, job, None, closer, ledger.cleanup_remember,
            debug, clock, None, shield_module=shield, attempt=token, collector=spans.SpanCollector(Timer()))
        self.assertIs(ledger.first_error, execution); self.assertTrue(token.consumed)
        self.assertEqual((result['wrapper_invocations'], result['original_invocations']), (1, 1))
        self.assertEqual(result['cleanup']['cleanup_wait_deadline'], result['cleanup']['cleanup_wait_start'] + 2)
        self.assertLess(trace.index('debug_drain'), trace.index(('wait', 1.5)))
        with self.assertRaises(ValueError): parent._require_parent_cleanup_guard_complete(result)
        save(self._testMethodName, first_error_object_preserved=True, original_cleanup_invocations=1,
            shared_cleanup_seconds=2, wait_remaining_seconds=1.5, trace=trace,
            ledger_secondary_is_not_PASS=True)

    def test_cleanup_nonledger_original_error_unknown_facts_consumed_once_no_retry(self):
        primary = RuntimeError('original cleanup start fault')
        original, process, job, closer, debug, clock, trace = parent_original_fixture(first_time_error=primary)
        token = shield.CleanupAttempt()
        with self.assertRaises(RuntimeError) as caught:
            parent._guarded_parent_cleanup(original, process, job, None, closer, lambda stage, error: None,
                debug, clock, None, shield_module=shield, attempt=token,
                collector=spans.SpanCollector(Timer([OSError('secondary endpoint')] + list(range(1, 1000)))))
        self.assertIs(caught.exception, primary); self.assertTrue(token.consumed)
        partial = primary.parent_cleanup_guard_partial
        self.assertFalse(partial['cleanup_returned']); self.assertIsNone(partial['cleanup'])
        with self.assertRaises(ValueError):
            parent._guarded_parent_cleanup(original, process, job, None, closer, lambda stage, error: None,
                debug, clock, None, shield_module=shield, attempt=token, collector=spans.SpanCollector(Timer()))
        self.assertEqual(trace, ['monotonic'])
        save(self._testMethodName, exact_original_error=True, original_invocations=partial['original_invocations'],
            cleanup_returned=False, cleanup_facts_unknown=True, token_consumed=True, retry_operations=0)

    def test_disabled_canonical_load_refuses_before_io_even_with_fifty_cpu_pass(self):
        verify(matrix_fixture())
        with mock.patch.object(boot, 'read_raw', side_effect=AssertionError('No bootstrap I/O')) as reads:
            with self.assertRaisesRegex(RuntimeError, 'activation pending'): boot.load()
        self.assertEqual(reads.call_count, 0); self.assertIs(boot.NATIVE_ACTIVATION_ENABLED, False)
        save(self._testMethodName, fifty_CPU_metadata_did_not_activate_bootstrap=True, bootstrap_reads=0)

    def test_default_invalid_driver_dispatch_pure_no_file_resource_or_test_execution(self):
        driver = importlib.import_module('assets.probe_development_sampling_native_admission_plan_v1')
        with ExitStack() as stack:
            for name in ('prepare', 'controls', 'reconcile', 'archive'):
                stack.enter_context(mock.patch.object(driver, name, side_effect=AssertionError('No stage execution')))
            stack.enter_context(mock.patch.object(Path, 'read_bytes', side_effect=AssertionError('No file read')))
            stack.enter_context(mock.patch.object(Path, 'lstat', side_effect=AssertionError('No metadata read')))
            stack.enter_context(mock.patch.object(os, 'stat', side_effect=AssertionError('No stat')))
            stack.enter_context(mock.patch.object(os, 'lstat', side_effect=AssertionError('No lstat')))
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                for args in ([], ['--describe']):
                    with mock.patch.object(sys, 'argv', ['synthetic-probe'] + args):
                        self.assertEqual(driver.main(), 0)
            with mock.patch.object(sys, 'argv', ['synthetic-probe', '--native-resource']):
                self.assertEqual(driver.main(), 2)
        values = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(len(values), 2)
        self.assertTrue(all(value['native_activation_enabled'] is False for value in values))
        save(self._testMethodName, pure_default_descriptions=2, invalid_native_dispatch_denied=True,
            file_resource_stage_calls=0)

    def test_staged_executor_ast_audit_reports_unresolved_live_chain_blockers(self):
        payloads, bindings = audit_inputs(); result = plan_module.audit_staged_executor(payloads, bindings)
        codes = {row['code'] for row in result['blocking_conditions']}
        required = {'NATIVE_ACTIVATION_DISABLED', 'CURRENT_CONTROL_CATALOG_STILL_E215',
            'RETAINED_42_ARE_HISTORICAL_ONLY', 'DECLARED_63_DIFFERS_STATIC_CLOSURE',
            'PRELAUNCH_VERIFIER_NOT_WIRED', 'WORKER_LEDGER_CAN_ABORT_CLEANUP',
            'PARENT_COMPLETION_TIMING_NOT_VALIDATED', 'OUTER_QPC_BEFORE_RESOURCE_TRY'}
        self.assertTrue(required <= codes)
        self.assertIs(result['full_live_call_closure_complete'], False)
        save(self._testMethodName, saved_static_blocker_codes=sorted(codes), native_sources_modified=False,
            blocker_audit_is_not_native_execution=True)

    def test_preparation_plan_unknown_permissions_never_reissue_live_authority(self):
        prepared = base_plan(); result = plan_module.validate_preparation_plan(prepared)
        self.assertEqual(result['status'], 'PREPARATION_PLAN_VALID_NATIVE_ACTIVATION_BLOCKED')
        self.assertTrue(result['metadata_only']); self.assertIs(result['can_launch'], False)
        for field in ('caps', 'diagnostic_caps', 'outer_watchdog', 'model_init'):
            changed = copy.deepcopy(prepared); changed[field]['extra_authority'] = True
            with self.assertRaises(ValueError): plan_module.validate_preparation_plan(changed)
        payloads, bindings = audit_inputs(); name = boot.SOURCE
        payloads[name] += b'\n# unbound mutation\n'
        with self.assertRaises(ValueError): plan_module.audit_staged_executor(payloads, bindings)
        save(self._testMethodName, preparation_consistency_only=True, unbound_source_mutation_rejected=True,
            original_native_protocol_reissued=False, original_live_chain_evaluated=False)
