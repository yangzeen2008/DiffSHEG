"""E177 synthetic CPU admission controls; no model, bank arrays, or GPU read.

The positive cases validate a synthetic evidence schema.  They never grant
execution authority or provide a capability to the frozen E176 backend.
"""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_admission_v7 as admission

NOW = 1_790_000_000


def synthetic_authority(phases, **_):
    """Mock only for unrelated parser/schema fixtures; no production seal."""
    return {phase:dict(binding=dict(path='synthetic_outcomes/'+phase+'.json',bytes=1,sha256='a'*64),
        seal=dict(fixture_only=True)) for phase in phases}


def synthetic_complete_cluster():
    module=admission.outcome
    return dict(binding=dict(path=module.CLUSTER_PATH,bytes=1,sha256='a'*64),
        manifest=dict(schema=module.CLUSTER_SCHEMA,namespace=module.NAMESPACE,fixture_only=False,
            cluster_id='c'*32,source_bindings=[dict(path=path,bytes=1,sha256='d'*64)
                for path in module.SOURCE_PATHS],admin_caps=copy.deepcopy(module.CAPS),
            automatic_retries=0,budget_extension=False))


class FakeGuard:
    def __init__(self): self.events=[]
    def check(self,label='check'):
        self.events.append(label); return 123
    def guarded_action(self,label,action):
        self.check(label+':before'); result=action(); self.check(label+':after'); return result


class FinalOutcomeBoundaryControls(unittest.TestCase):
    def test_real_authority_rejects_failed_seal_before_primary_capture_or_canonical_reads(self):
        module=admission.outcome
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/module.OUTCOME_PATHS['target']
            path.parent.mkdir(parents=True)
            seal={key:None for key in module.SEAL_KEYS}
            seal.update(schema=module.SCHEMA,status='FAIL_ADMINISTRATIVE_FINAL_OUTCOME',
                phase='target',fixture_only=False)
            path.write_text(json.dumps(seal),encoding='utf8')
            with mock.patch.object(module,'load_cluster',return_value=synthetic_complete_cluster()), \
                mock.patch.object(module,'verify_cluster',side_effect=AssertionError('Failed seal must stop before recheck')), \
                mock.patch.object(module,'_verify_binding',side_effect=AssertionError('Failed seal must stop before primary receipt')), \
                mock.patch.object(admission,'make_request',side_effect=AssertionError('Early request/context read')), \
                mock.patch.object(admission,'strict_json',side_effect=AssertionError('Early canonical proof read')):
                with self.assertRaisesRegex(module.OutcomeError,'Successful actual final outcome'):
                    admission.verify_admission(root=root,guard=FakeGuard())

    def test_exact_four_producer_and_complete_review_phases_are_required(self):
        self.assertEqual(admission.OUTCOME_PHASES,
            ('target','owned_stop_wall','owned_stop_rss','source_cost','independent_review'))

    def test_authority_failure_preserves_original_and_blocks_first_request_or_proof_read(self):
        failure = KeyboardInterrupt('SYNTHETIC ORIGINAL QPC FAILURE')
        with mock.patch.object(admission.outcome,'verify_required',side_effect=failure) as verify, \
            mock.patch.object(admission,'make_request',side_effect=AssertionError('Early context/request read')), \
            mock.patch.object(admission,'metadata_binding',side_effect=AssertionError('Early proof hash')), \
            mock.patch.object(admission,'strict_json',side_effect=AssertionError('Early canonical read')):
            with self.assertRaises(KeyboardInterrupt) as caught:
                admission.verify_admission(guard=FakeGuard())
        self.assertIs(caught.exception,failure)
        self.assertEqual(verify.call_args.args[0],admission.OUTCOME_PHASES)

    def test_recheck_refuses_changed_authoritative_seal_binding(self):
        original = synthetic_authority(admission.OUTCOME_PHASES)
        changed = copy.deepcopy(original)
        changed['source_cost']['binding']['sha256'] = 'b'*64
        with mock.patch.object(admission.outcome,'verify_required',return_value=changed):
            with self.assertRaisesRegex(admission.AdmissionError,'outcomes changed'):
                admission.recheck_outcomes(original,admission.OUTCOME_PHASES,guard=FakeGuard())

    def test_cli_defers_aliased_canonical_request_until_authority_verifier(self):
        import io
        from contextlib import redirect_stdout
        def rejected(request, **kwargs):
            self.assertEqual(request,admission.confined(admission.PROOF_PATHS['target']))
            raise admission.AdmissionError('SYNTHETIC MISSING OUTER SEAL')
        with mock.patch.object(admission,'_observe_inherited_guard',return_value=FakeGuard()), \
            mock.patch.object(admission,'verify_admission',side_effect=rejected), \
            mock.patch.object(admission,'strict_json',side_effect=AssertionError('Canonical request read before authority')), \
            redirect_stdout(io.StringIO()):
            self.assertEqual(admission.main(['--request',admission.PROOF_PATHS['target']]),2)


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


class ParserAndPathChecks(unittest.TestCase):
    def test_duplicate_keys_and_nonfinite_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'metadata.json'
            for raw in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}',
                        '{"a":-Infinity}', '{"a":1e999}'):
                path.write_text(raw, encoding='utf8')
                with self.subTest(raw=raw), self.assertRaises(admission.AdmissionError):
                    admission.strict_json(path)

    def test_unbounded_integer_and_metadata_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'metadata.json'
            for raw in ('{"a":' + '1' * 21 + '}', '"' + 'x' * (1 << 20) + '"'):
                path.write_text(raw, encoding='utf8')
                with self.subTest(bytes=len(raw)), self.assertRaises(admission.AdmissionError):
                    admission.strict_json(path)

    def test_absolute_traversal_and_noncanonical_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for raw in ('../outside.json', 'safe/../outside.json', '/outside.json',
                        'C:/outside.json', 'safe\\outside.json', 'safe//x.json'):
                with self.subTest(raw=raw), self.assertRaises(admission.AdmissionError):
                    admission.confined(raw, root=Path(directory))

    def test_regular_file_binding_detects_byte_hash_and_size_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'source.py'
            path.write_bytes(b'fixture source before')
            stamp = admission.binding(path, root=root)
            self.assertEqual(stamp['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            admission.verify_binding(stamp, root=root)
            with self.assertRaises(admission.AdmissionError):
                admission.verify_binding(dict(stamp, bytes=stamp['bytes'] + 1), root=root)
            path.write_bytes(b'fixture source after!')
            with self.assertRaises(admission.AdmissionError):
                admission.verify_binding(stamp, root=root)

    def test_source_change_during_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'source.py'
            path.write_bytes(b'a' * ((1 << 20) + 1))
            real_hash = hashlib.sha256
            class ChangingHash:
                def __init__(self):
                    self.inner = real_hash()
                    self.changed = False
                def update(self, block):
                    self.inner.update(block)
                    if not self.changed:
                        self.changed = True
                        with path.open('ab') as stream:
                            stream.write(b'changed during hash')
                def hexdigest(self):
                    return self.inner.hexdigest()
            with mock.patch.object(admission.hashlib, 'sha256', side_effect=ChangingHash):
                with self.assertRaisesRegex(admission.AdmissionError, 'changed while hashing'):
                    admission.binding(path, root=root)

    def test_bool_size_and_unknown_binding_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'source.py'
            path.write_bytes(b'fixture')
            stamp = admission.binding(path, root=root)
            for change in ({'bytes': True}, {'extra': 'unbound'}, {'sha256': 'g' * 64}):
                with self.subTest(change=change), self.assertRaises(admission.AdmissionError):
                    admission.verify_binding(dict(stamp, **change), root=root)

    def test_symlink_cannot_substitute_for_bound_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'real.py'
            target.write_bytes(b'fixture')
            link = root / 'linked.py'
            try:
                os.symlink(target, link)
            except OSError:
                # Windows may withhold link creation privilege.  Exercise the
                # same path guard with a reported link instead of skipping it.
                original = Path.is_symlink
                with mock.patch.object(Path, 'is_symlink',
                        lambda path: path == link or original(path)):
                    with self.assertRaises(admission.AdmissionError):
                        admission.confined('linked.py', root=root)
            else:
                with self.assertRaises(admission.AdmissionError):
                    admission.confined('linked.py', root=root)
                with self.assertRaises(admission.AdmissionError):
                    admission.binding(link, root=root)


class EvidenceChecks(unittest.TestCase):
    def setUp(self):
        self.context = admission.fixture_context()
        self.bundle = admission.fixture_bundle(self.context, NOW)

    def reject(self, change, *, context_change=None, now=NOW):
        bundle = copy.deepcopy(self.bundle)
        context = copy.deepcopy(self.context)
        change(bundle)
        if context_change is not None:
            context_change(context)
        with self.assertRaises(admission.AdmissionError):
            admission.validate_evidence_bundle(bundle, context, now_epoch=now)

    def proof(self, name='source_cost'):
        return self.bundle['proofs'][name]

    def test_complete_fixture_is_only_structural_and_does_not_mutate_inputs(self):
        before = copy.deepcopy((self.bundle, self.context))
        result = admission.validate_evidence_bundle(self.bundle, self.context, now_epoch=NOW)
        self.assertEqual(result['status'], 'STRUCTURAL_VALIDATION_ONLY')
        for key in ('execution_ready', 'real_backend_admitted', 'model_material_current_verified',
                    'gpu_entry_connected', 'full_sampling_completion_proven', 'evidence_gate_passed',
                    'training_authorized', 'sealed_holdout_read', 'new_generated_quality_evaluated'):
            self.assertIs(result[key], False)
        self.assertEqual(result['cold_probe_field_calls'], 200)
        self.assertEqual(result['full_reference_field_calls'], 6600)
        self.assertEqual(result['full_timing_field_calls'], 8500)
        self.assertEqual((self.bundle, self.context), before)

    def test_fixture_mutation_cannot_change_fixed_source_contract(self):
        expected = copy.deepcopy(admission.CLIPS)
        context = admission.fixture_context()
        context['spec']['clips'][0] = 'modified synthetic context'
        self.assertEqual(admission.CLIPS, expected)
        fresh = admission.fixture_context()
        bundle = admission.fixture_bundle(fresh, NOW)
        bundle['proofs']['source_cost']['observations']['clips'][0] = 'modified synthetic cost'
        self.assertEqual(admission.CLIPS, expected)
        self.assertEqual(admission.fixture_context()['spec']['clips'], expected)
        result = admission.validate_evidence_bundle(admission.fixture_bundle(admission.fixture_context(), NOW),
            admission.fixture_context(), now_epoch=NOW)
        self.assertEqual(result['status'], 'STRUCTURAL_VALIDATION_ONLY')
        self.assertIs(result['execution_ready'], False)

    def test_actual_descendant_may_differ_from_windows_launcher(self):
        for proof in self.bundle['proofs'].values():
            receipt = proof['supervisor']
            self.assertNotEqual(receipt['worker']['pid'], receipt['owned_identities'][0]['pid'])
            self.assertIn(receipt['worker'], receipt['owned_identities'])
        result = admission.validate_evidence_bundle(self.bundle, self.context, now_epoch=NOW)
        self.assertIs(result['execution_ready'], False)

    def test_expired_future_and_excessive_lifetime_target_are_rejected(self):
        for change in ({'expires_utc': utc(NOW)}, {'issued_utc': utc(NOW + 1)},
                       {'expires_utc': utc(NOW + admission.TTL_SECONDS + 1)}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['target'].update(change))

    def test_freshness_clock_and_timestamp_types_are_strict(self):
        for value in (True, 0, float('nan'), float('inf')):
            with self.subTest(clock=value):
                self.reject(lambda b: None, now=value)
        for value in (True, NOW, '2026-10-11', '2026-13-11T00:00:00Z',
                      '2026-10-11T00:00:00+00:00', '2026-10-11T00:00:00.000Z'):
            with self.subTest(timestamp=value):
                self.reject(lambda b: b['proofs']['target'].update(issued_utc=value))

    def test_context_nonce_mismatch_and_job_nonce_reuse_are_rejected(self):
        self.reject(lambda b: b['proofs']['source_cost'].update(context_nonce='9' * 32))
        self.reject(lambda b: b['independent_review'].update(context_nonce='9' * 32))
        self.reject(lambda b: b['proofs']['source_cost']['supervisor'].update(
            nonce=b['proofs']['target']['supervisor']['nonce']))
        self.reject(lambda b: b.update(context_nonce=True))

    def test_device_uuid_and_device_index_cannot_change_between_proofs(self):
        for change in ({'gpu_uuid': 'GPU-44444444-4444-4444-4444-444444444444'},
                       {'gpu_uuid': 'CUDA:0'}, {'device_index': 1}, {'device_index': True}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['source_cost']['identity'].update(change))

    def test_host_boot_session_and_software_join_cannot_drift(self):
        for key, value in (('host_id', '9' * 64), ('boot_id', '44444444-4444-4444-4444-444444444444'),
                           ('session_id', '44444444-4444-4444-4444-444444444444'), ('gpu_name', 'other')):
            with self.subTest(key=key):
                self.reject(lambda b: b['proofs']['source_cost']['identity'].update({key: value}))
        for key in ('python', 'torch', 'cuda', 'cudnn', 'driver'):
            with self.subTest(software=key):
                self.reject(lambda b: b['proofs']['source_cost']['identity']['software'].update({key: 'other'}))

    def test_wrong_encoder_or_checkpoint_even_when_all_proofs_agree_is_rejected(self):
        for key in ('model_sha256', 'checkpoint_sha256'):
            def change(bundle):
                for proof in bundle['proofs'].values():
                    proof['identity'][key] = '9' * 64
                bundle['independent_review']['identity'][key] = '9' * 64
            with self.subTest(key=key):
                self.reject(change)

    def test_bank_card_protocol_source_and_clip_joins_are_exact(self):
        for key in ('input_bank', 'data_card', 'protocol'):
            with self.subTest(key=key):
                self.reject(lambda b: b['proofs']['source_cost']['identity'][key].update(sha256='9' * 64))
        self.reject(lambda b: b['proofs']['source_cost']['identity']['source_bindings'][
            'assets/development_sampling_quality_v1.py'].update(sha256='9' * 64))
        self.reject(lambda b: b['proofs']['source_cost']['identity']['clips'].reverse())

    def test_old_bank_or_mixed_nomination_context_is_rejected(self):
        self.reject(lambda b: None, context_change=lambda c: c['input_bank'].update(
            path='archives/old_batch4_inputs.npz'))
        self.reject(lambda b: None, context_change=lambda c: c['clips'].reverse())
        self.reject(lambda b: None, context_change=lambda c: c['clips'][0].update(clip='old_source'))
        self.reject(lambda b: None, context_change=lambda c: c['source_bindings'].update(
            extra=copy.deepcopy(c['source_bindings'][admission.RUNTIME['path']])))

    def test_complete_spec_and_mode_counts_cannot_be_weakened(self):
        for change in ({'gt_prefix': True}, {'own_generated_history': False}, {'seeds': [1, 2]},
                       {'windows_per_chain': 15}, {'extra': 'unbound'}):
            with self.subTest(change=change):
                self.reject(lambda b: None, context_change=lambda c: c['spec'].update(change))
        for change in ({'field_calls': 6600.0}, {'completed_windows': 32}, {'extra': 'unbound'}):
            with self.subTest(change=change):
                self.reject(lambda b: None, context_change=lambda c: c['mode_counts']['reference'].update(change))

    def test_unknown_bundle_record_supervisor_observation_and_review_fields_rejected(self):
        for edit in (lambda b: b.update(extra=True),
                     lambda b: b['proofs']['target'].update(extra=True),
                     lambda b: b['proofs']['target']['supervisor'].update(extra=True),
                     lambda b: b['proofs']['source_cost']['observations'].update(extra=True),
                     lambda b: b['independent_review'].update(extra=True),
                     lambda b: b['proofs'].update(old_cost=copy.deepcopy(b['proofs']['source_cost']))):
            with self.subTest(edit=edit):
                self.reject(edit)

    def test_actual_worker_must_match_pid_and_creation_time_in_ledger(self):
        for change in ({'pid': 9999}, {'create_time': 9999}, {'pid': True}, {'create_time': float('nan')}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['source_cost']['supervisor']['worker'].update(change))

    def test_duplicate_reused_pid_and_owner_in_owned_ledger_are_rejected(self):
        for edit in (
            lambda r: r['owned_identities'].append(copy.deepcopy(r['worker'])),
            lambda r: r['owned_identities'].append(dict(r['worker'], create_time=9999)),
            lambda r: r['owned_identities'].append(copy.deepcopy(r['owner']))):
            with self.subTest(edit=edit):
                self.reject(lambda b: edit(b['proofs']['source_cost']['supervisor']))

    def test_ledger_creation_times_are_current_and_owner_predates_children(self):
        for offset in (-1000, 1000):
            def change(bundle):
                record = bundle['proofs']['source_cost']
                receipt = record['supervisor']
                changed = NOW + offset
                receipt['worker']['create_time'] = changed
                for identity in receipt['owned_identities']:
                    identity['create_time'] = changed
            with self.subTest(offset=offset):
                self.reject(change)
        self.reject(lambda b: b['proofs']['source_cost']['supervisor']['owner'].update(create_time=NOW))

    def test_owned_terminal_typed_zeroes_and_booleans_are_strict(self):
        for change in ({'native_owned_members_after_cleanup': False}, {'cleanup_verified': 1},
                       {'completed': 1}, {'worker_returncode': False}, {'automatic_retries': False},
                       {'aggregate_encoded_bytes': 1000.0}, {'observed_worker_tree_peak_rss_bytes': True},
                       {'elapsed_seconds': True}, {'budget_extension': 0}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['source_cost']['supervisor'].update(change))

    def test_native_containment_cleanup_and_leftovers_must_be_verified(self):
        for change in ({'native_owned_members_after_cleanup': 1}, {'cleanup_verified': False},
                       {'native_containment': 'NONE'}, {'platform': 'darwin'},
                       {'remaining_running': [999]}, {'remaining_zombie': [999]},
                       {'cleanup_errors': ['fixture cleanup failed']}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['target']['supervisor'].update(change))

    def test_wall_stop_reason_trigger_and_measured_limit_must_agree(self):
        for change in ({'stop_reason': 'OWNED_RSS_LIMIT'},
                       {'execution_elapsed_seconds': 1.985, 'cleanup_elapsed_seconds': .005, 'elapsed_seconds': 1.99},
                       {'completed': True}, {'worker_returncode': 0},
                       {'observed_worker_tree_peak_rss_bytes': admission.STOP_CAPS['rss_bytes'] + 1}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['owned_stop_wall']['supervisor'].update(change))
        self.reject(lambda b: b['proofs']['owned_stop_wall']['observations'].update(trigger_observed=False))

    def test_rss_stop_reason_trigger_and_measured_limit_must_agree(self):
        for change in ({'stop_reason': 'WALL_DEADLINE'},
                       {'observed_worker_tree_peak_rss_bytes': admission.STOP_CAPS['rss_bytes']},
                       {'execution_elapsed_seconds': 1.99, 'cleanup_elapsed_seconds': 2.01, 'elapsed_seconds': 4}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['owned_stop_rss']['supervisor'].update(change))
        self.reject(lambda b: b['proofs']['owned_stop_rss']['observations'].update(cuda_calls=1))

    def test_execution_deadline_cleanup_allowance_and_time_sum_are_separate(self):
        for name, change in (
            ('owned_stop_wall', dict(execution_elapsed_seconds=1.99, cleanup_elapsed_seconds=.01, elapsed_seconds=2)),
            ('owned_stop_wall', dict(execution_elapsed_seconds=2.02, cleanup_elapsed_seconds=.01, elapsed_seconds=2.03)),
            ('owned_stop_rss', dict(execution_elapsed_seconds=2.001, cleanup_elapsed_seconds=.01, elapsed_seconds=2.011)),
            ('owned_stop_rss', dict(execution_elapsed_seconds=1, cleanup_elapsed_seconds=2.001, elapsed_seconds=3.001)),
            ('source_cost', dict(execution_elapsed_seconds=.8, cleanup_elapsed_seconds=.3, elapsed_seconds=1))):
            with self.subTest(proof=name, change=change):
                self.reject(lambda b: b['proofs'][name]['supervisor'].update(change))

    def test_stop_cap_budget_extension_and_export_overflow_are_rejected(self):
        for change in ({'execution_elapsed_seconds': 2.01, 'cleanup_elapsed_seconds': 2.01, 'elapsed_seconds': 4.02},
                       {'aggregate_encoded_bytes': (1 << 20) + 1},
                       {'automatic_retries': 1}, {'budget_extension': True}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['owned_stop_wall']['supervisor'].update(change))
        self.reject(lambda b: b['proofs']['owned_stop_wall']['supervisor']['resource_caps'].update(wall_seconds=3))

    def test_target_query_does_not_substitute_model_or_archive_work(self):
        for change in ({'actual_device_query': False}, {'checkpoint_read': True},
                       {'archive_read': True}, {'model_calls': 1}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['target']['observations'].update(change))

    def test_exact_observed_200_field_calls_are_required(self):
        for change in ({'actual_field_calls': 199}, {'actual_field_calls': 200.0},
                       {'actual_field_calls': True}, {'field_call_indices': list(range(1, 200))},
                       {'field_call_indices': list(range(200, 0, -1))},
                       {'field_call_indices': [True] + list(range(2, 201))},
                       {'field_call_indices': [1] * 200}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['source_cost']['observations'].update(change))

    def test_old_or_wrong_source_cost_cannot_fill_current_cold_first_probe(self):
        for change in ({'clips': ['old_source'] * 4}, {'batch_size': 6}, {'window_index': 1},
                       {'warmup_calls': 200}, {'cold_first': False}, {'seed': 244123}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['source_cost']['observations'].update(change))
        self.reject(lambda b: b['proofs']['source_cost'].update(schema='e167_old_cost_proof'))
        self.reject(lambda b: b['proofs']['source_cost']['producer'].update(
            path='assets/run_e9_batch4_cost_probe_v1.py'))

    def test_cost_solver_history_prefix_and_output_shape_are_fixed(self):
        for change in ({'solver': 'euler'}, {'steps': 25}, {'precision': 'float16'},
                       {'prefix': 'ground truth'}, {'gt_prefix': True}, {'own_history': True},
                       {'shape': [6, 34, 192]}, {'output_shape': [4, 30, 192]},
                       {'output_dtype': 'float64'}, {'finite_output': False}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['source_cost']['observations'].update(change))

    def test_readonly_model_hashes_gradients_optimizer_and_scope_are_required(self):
        for change in ({'model_hash_before': '9' * 64}, {'model_hash_after': '9' * 64},
                       {'optimizer_updates': 1}, {'optimizer_present': True}, {'gradients_present': True},
                       {'model_training': True}, {'material_rechecked_by_worker': False},
                       {'sealed_holdout_read': True}, {'postprocessing': True}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['source_cost']['observations'].update(change))
        self.reject(lambda b: b['proofs']['source_cost']['identity']['deterministic_flags'].update(allow_tf32=True))

    def test_sampling_seconds_must_be_positive_finite_and_inside_job(self):
        for value in (0, -1, True, float('nan'), float('inf'), .81):
            with self.subTest(value=value):
                self.reject(lambda b: b['proofs']['source_cost']['observations'].update(sampling_seconds=value))

    def test_source_cost_cpu_cuda_and_export_caps_are_inclusive(self):
        for change in ({'execution_elapsed_seconds': 899.8, 'cleanup_elapsed_seconds': .2, 'elapsed_seconds': 900},
                       {'observed_worker_tree_peak_rss_bytes': (8 << 30) + 1},
                       {'aggregate_encoded_bytes': (32 << 20) + 1}, {'automatic_retries': 1}, {'budget_extension': True}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['source_cost']['supervisor'].update(change))
        for change in ({'cuda_allocated_peak_bytes': (2 << 30) + 1},
                       {'cuda_reserved_peak_bytes': 1000}, {'cuda_allocated_peak_bytes': 1024.0}):
            with self.subTest(change=change):
                self.reject(lambda b: b['proofs']['source_cost']['observations'].update(change))

    def test_exact_inclusive_memory_and_export_caps_do_not_grant_execution(self):
        receipt = self.proof()['supervisor']
        receipt['observed_worker_tree_peak_rss_bytes'] = 8 << 30
        receipt['aggregate_encoded_bytes'] = 32 << 20
        self.proof()['observations'].update(cuda_allocated_peak_bytes=2 << 30,
            cuda_reserved_peak_bytes=2 << 30)
        result = admission.validate_evidence_bundle(self.bundle, self.context, now_epoch=NOW)
        self.assertIs(result['execution_ready'], False)
        self.assertIs(result['full_sampling_completion_proven'], False)

    def test_cold_200_call_evidence_cannot_expand_to_full_reference_or_timing(self):
        self.reject(lambda b: b['proofs']['source_cost']['supervisor']['resource_caps'].update(field_calls=6600))
        self.reject(lambda b: b['proofs']['source_cost']['observations'].update(actual_field_calls=6600))
        self.reject(lambda b: b['proofs']['source_cost']['observations'].update(full_sampling_completion_proven=True))
        self.reject(lambda b: b['proofs']['source_cost']['observations'].update(new_generated_quality_evaluated=True))

    def test_review_must_be_independent_of_worker_owner_and_launcher(self):
        for change in ({'independent': False}, {'issues': ['unresolved']}, {'status': 'PASS_OLD_COST_ONLY'}):
            with self.subTest(change=change):
                self.reject(lambda b: b['independent_review'].update(change))
        for key in ('worker', 'owner'):
            with self.subTest(process=key):
                self.reject(lambda b: b['independent_review'].update(
                    reviewer_process=copy.deepcopy(b['proofs']['source_cost']['supervisor'][key])))
        self.reject(lambda b: b['independent_review'].update(reviewer_process=copy.deepcopy(
            b['proofs']['source_cost']['supervisor']['owned_identities'][0])))

    def test_review_capture_and_producer_hash_bindings_cannot_drift(self):
        for key in ('reviewed_capture_bindings', 'reviewed_producer_bindings'):
            with self.subTest(key=key):
                self.reject(lambda b: b['independent_review'][key]['source_cost'].update(sha256='9' * 64))
        self.reject(lambda b: b['independent_review']['reviewed_proof_bindings']['source_cost'].update(
            path='logs/e167_old_cost/receipt.json'))
        self.reject(lambda b: b['independent_review']['reviewed_proof_bindings']['source_cost'].update(bytes=True))

    def test_review_and_all_proofs_stay_inside_current_target_window(self):
        self.reject(lambda b: b['proofs']['source_cost'].update(issued_utc=utc(NOW - 11)))
        self.reject(lambda b: b['proofs']['source_cost'].update(expires_utc=utc(NOW + 201)))
        self.reject(lambda b: b['independent_review'].update(issued_utc=utc(NOW - 11)))
        self.reject(lambda b: b['independent_review'].update(expires_utc=utc(NOW + 201)))

    def test_review_process_creation_time_is_current(self):
        for value in (NOW - 1000, NOW + 1000, True, float('nan')):
            with self.subTest(value=value):
                self.reject(lambda b: b['independent_review']['reviewer_process'].update(create_time=value))

    def test_separate_proof_jobs_cannot_reuse_worker_identity(self):
        def change(bundle):
            receipt = bundle['proofs']['source_cost']['supervisor']
            receipt['worker'] = copy.deepcopy(bundle['proofs']['target']['supervisor']['worker'])
            receipt['owned_identities'].append(copy.deepcopy(receipt['worker']))
        self.reject(change)

    def test_fixture_marker_is_typed_and_consistent_across_proofs_and_review(self):
        self.reject(lambda b: b.update(fixture_only=1))
        self.reject(lambda b: b['proofs']['source_cost'].update(fixture_only=False))
        self.reject(lambda b: b['independent_review'].update(fixture_only=False))

    def test_direct_python_non_json_values_are_rejected(self):
        for value in ((1, 2), {1, 2}, {1: 'non-string key'}, float('nan'), float('inf')):
            with self.subTest(value=value):
                self.reject(lambda b: b.update(extra=value))


class PublicEntryChecks(unittest.TestCase):
    def test_fresh_module_describe_is_stdlib_only_and_does_not_read_files(self):
        # Fresh module bytes in this CPU interpreter; no fresh-interpreter claim.
        import io
        from contextlib import redirect_stdout
        raw = (ROOT/admission.VERIFIER_REL).read_bytes()
        namespace = dict(__file__=str(ROOT/admission.VERIFIER_REL), __name__='_fresh_cpu_admission')
        output = io.StringIO()
        with mock.patch.object(Path,'open',side_effect=AssertionError('Describe file IO')), \
             mock.patch('builtins.open',side_effect=AssertionError('Describe file IO')), \
             mock.patch.object(admission.qpc,'clock_module',side_effect=AssertionError('Native clock load')), \
             redirect_stdout(output):
            exec(compile(raw, namespace['__file__'], 'exec'), namespace)
            self.assertEqual(namespace['main'](['--describe']), 0)
        scope = json.loads(output.getvalue())
        for key in ('execution_ready', 'real_backend_admitted', 'gpu_entry_connected',
                    'full_sampling_completion_proven', 'training_authorized'):
            self.assertIs(scope[key], False)
        self.assertFalse(any(name.split('.')[0] in ('numpy','torch','lmdb','models','datasets')
            for name in sys.modules))

    def test_unowned_cli_refuses_all_request_paths_before_read_or_native_entry(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory(dir=ROOT / 'logs/e183_final_outcome_admission_20261011') as directory:
            synthetic = Path(directory) / 'synthetic_request.json'
            old = Path(directory) / 'old_request.json'
            synthetic.write_text(json.dumps(admission.fixture_bundle(admission.fixture_context(), NOW)), encoding='utf8')
            old.write_text(json.dumps(dict(schema='e167_owned_gpu_probe', nonce='old', worker_pid=123)), encoding='utf8')
            for path in (Path(directory) / 'missing.json', synthetic, old):
                with self.subTest(path=path.name):
                    output = io.StringIO()
                    with mock.patch.dict(os.environ, {}, clear=True), \
                         mock.patch.object(Path,'open',side_effect=AssertionError('Request IO before ownership')), \
                         mock.patch('builtins.open',side_effect=AssertionError('Request IO before ownership')), \
                         mock.patch.object(admission.qpc,'clock_module',side_effect=AssertionError('Native clock before ownership')), \
                         redirect_stdout(output):
                        code = admission.main(['--execute','--request',path.relative_to(ROOT).as_posix()])
                    self.assertEqual(code, 2)
                    scope = json.loads(output.getvalue())
                    self.assertEqual(scope['status'], 'NOT_ADMITTED')
                    self.assertEqual(scope['reason'], 'EXECUTION_NOT_IMPLEMENTED')
                    self.assertNotIn('error', scope)
                    self.assertIs(scope['execution_ready'], False)
                    self.assertIs(scope['training_authorized'], False)

    def test_production_rejects_synthetic_proofs_without_reading_model_or_bank(self):
        context = admission.fixture_context()
        bundle = admission.fixture_bundle(context, NOW)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, path in admission.PROOF_PATHS.items():
                destination = root / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(bundle['proofs'][kind]), encoding='utf8')
            (root / admission.REVIEW_PATH).write_text(json.dumps(bundle['independent_review']), encoding='utf8')
            request = dict(context=context)
            with mock.patch.object(admission, 'verify_outcomes', side_effect=synthetic_authority), \
                 mock.patch.object(admission.outcome, 'match_record', return_value=None), \
                 mock.patch.object(admission, 'make_request', return_value=request), \
                 mock.patch.object(admission, 'load_context', side_effect=AssertionError('Read real context')):
                with self.assertRaisesRegex(admission.AdmissionError, 'fixture|Fixture|nonce'):
                    admission.verify_admission(root=root,guard=FakeGuard())

    def test_missing_production_proofs_return_closed_scope_and_exact_paths(self):
        request = dict(context=admission.fixture_context())
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(admission, 'verify_outcomes', side_effect=synthetic_authority), \
             mock.patch.object(admission, 'make_request', return_value=request), \
             mock.patch.object(admission, 'validate_request', return_value=request), \
             mock.patch.object(admission, 'load_context', side_effect=AssertionError('Read real context')):
            result = admission.verify_admission(root=Path(directory),guard=FakeGuard())
        self.assertEqual(result['status'], 'NOT_ADMITTED')
        self.assertEqual(result['reason'], 'MISSING_CURRENT_PROOFS')
        self.assertEqual(result['missing_paths'], [*admission.PROOF_PATHS.values(), admission.REVIEW_PATH])
        for key in ('execution_ready', 'evidence_gate_passed', 'real_backend_admitted', 'arrays_decoded'):
            self.assertIs(result[key], False)
        for key in ('model_calls', 'cuda_calls', 'process_launches', 'optimizer_updates'):
            self.assertEqual(result[key], 0)

    def test_production_detects_proof_file_drift_between_binding_and_json_parse(self):
        context = admission.fixture_context()
        bundle = admission.fixture_bundle(context, NOW)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, relative in admission.PROOF_PATHS.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(bundle['proofs'][kind]), encoding='utf8')
            (root / admission.REVIEW_PATH).write_text(json.dumps(bundle['independent_review']), encoding='utf8')
            original = admission.strict_json
            changed = []
            def drift(path, **kwargs):
                result = original(path,**kwargs)
                if Path(path) == root / admission.PROOF_PATHS['target'] and not changed:
                    with Path(path).open('a', encoding='utf8') as stream:
                        stream.write('\n')
                    changed.append(str(path))
                return result
            with mock.patch.object(admission, 'verify_outcomes', side_effect=synthetic_authority), \
                 mock.patch.object(admission.outcome, 'match_record', return_value=None), \
                 mock.patch.object(admission, 'make_request', return_value=dict(context=context)), \
                 mock.patch.object(admission, 'load_context', side_effect=AssertionError('Read real context')), \
                 mock.patch.object(admission, 'strict_json', side_effect=drift):
                with self.assertRaisesRegex(admission.AdmissionError, 'changed|size|bytes'):
                    admission.verify_admission(root=root,guard=FakeGuard())
            self.assertEqual(len(changed), 1)

    def test_fixed_request_scope_rejects_unknown_fields_and_execution_upgrade_before_context_read(self):
        request = dict(schema=admission.SCHEMA, experiment='E-183', context=admission.fixture_context(),
            verifier_binding=dict(path=admission.VERIFIER_REL, bytes=1, sha256='8' * 64),
            proof_paths=copy.deepcopy(admission.PROOF_PATHS), review_path=admission.REVIEW_PATH,
            producer_paths=copy.deepcopy(admission.PRODUCERS), ttl_seconds=admission.TTL_SECONDS,
            stop_caps=copy.deepcopy(admission.STOP_CAPS), scope=copy.deepcopy(admission.SCOPE))
        for edit in (lambda r: r.update(extra=True), lambda r: r['scope'].update(execution_ready=True),
                     lambda r: r.update(ttl_seconds=300.0), lambda r: r['proof_paths'].update(target='../old.json'),
                     lambda r: r['producer_paths'].update(source_cost='assets/old_cost.py')):
            mutated = copy.deepcopy(request)
            edit(mutated)
            with self.subTest(edit=edit), \
                 mock.patch.object(admission, 'load_context', side_effect=AssertionError('Premature context read')):
                with self.assertRaises(admission.AdmissionError):
                    admission.validate_request(mutated)

    def test_boolean_callback_cannot_open_frozen_e176_backend(self):
        from assets import development_sampling_runtime_v1 as runtime
        context = admission.fixture_context()
        context['execution_ready'] = True
        callback = mock.Mock(return_value=True)
        with self.assertRaisesRegex(runtime.IncompleteRun, 'NOT_IMPLEMENTED'):
            runtime.build_backend(context, None, object(), admission_validator=callback)
        callback.assert_not_called()
        self.assertNotIn('numpy', sys.modules)
        self.assertNotIn('torch', sys.modules)


def retime(receipt, execution_ticks, cleanup_ticks):
    """Set synthetic raw observations consistently so the semantic bound is tested."""
    descriptor=receipt['clock_descriptor']; start=descriptor['owner_start_tick']
    stopped=admission.fixture_sample(descriptor,start+execution_ticks)
    ended=admission.fixture_sample(descriptor,start+execution_ticks+cleanup_ticks)
    receipt.update(execution_stop_sample=stopped,cleanup_end_sample=ended,
        execution_elapsed_ticks=execution_ticks,cleanup_elapsed_ticks=cleanup_ticks,
        elapsed_ticks=execution_ticks+cleanup_ticks)
    receipt['cleanup_descriptor'].update(stop_tick=stopped['tick'],
        cleanup_deadline_tick=stopped['tick']+2*descriptor['frequency_hz'])
    samples=[admission.fixture_sample(descriptor,start),
        *[row['first_observed_sample'] for row in receipt['native_member_observations']],stopped,ended]
    receipt['native_clock_receipts']=[admission.fixture_native_receipt(descriptor,sample) for sample in samples]


class RawQPCAdmissionControls(unittest.TestCase):
    def setUp(self):
        self.context=admission.fixture_context()
        self.bundle=admission.fixture_bundle(self.context,NOW)

    def validate(self, value=None, now=NOW):
        return admission.validate_evidence_bundle(self.bundle if value is None else value,self.context,now_epoch=now)

    def reject(self, change):
        value=copy.deepcopy(self.bundle); change(value)
        with self.assertRaises(admission.AdmissionError): self.validate(value)

    def test_raw_wall_exact_original_integer_endpoints_are_inclusive(self):
        for ticks in (20000,20100):
            value=copy.deepcopy(self.bundle); retime(value['proofs']['owned_stop_wall']['supervisor'],ticks,0)
            self.assertFalse(self.validate(value)['execution_ready'])

    def test_raw_wall_one_tick_outside_either_original_endpoint_rejected(self):
        for ticks in (19999,20101):
            with self.subTest(ticks=ticks):
                self.reject(lambda b:retime(b['proofs']['owned_stop_wall']['supervisor'],ticks,0))

    def test_cleanup_exact_original_two_second_endpoint_inclusive(self):
        value=copy.deepcopy(self.bundle); retime(value['proofs']['owned_stop_wall']['supervisor'],20100,20000)
        self.assertFalse(self.validate(value)['execution_ready'])

    def test_cleanup_one_tick_over_original_deadline_is_rejected(self):
        self.reject(lambda b:retime(b['proofs']['owned_stop_wall']['supervisor'],20000,20001))

    def test_rss_observation_at_original_wall_deadline_is_rejected(self):
        self.reject(lambda b:retime(b['proofs']['owned_stop_rss']['supervisor'],20000,0))

    def test_target_cleanup_must_finish_before_original_deadline(self):
        self.reject(lambda b:retime(b['proofs']['target']['supervisor'],599000,1000))

    def test_cost_cleanup_must_finish_before_original_900_second_deadline(self):
        self.reject(lambda b:retime(b['proofs']['source_cost']['supervisor'],8990000,10000))

    def test_legacy_float_and_mixed_receipt_schemas_rejected(self):
        for key,value in (('started_monotonic',10.),('execution_elapsed_seconds',2.005),
            ('cleanup_elapsed_seconds',.005),('elapsed_seconds',2.01)):
            with self.subTest(key=key):self.reject(lambda b:b['proofs']['owned_stop_wall']['supervisor'].update({key:value}))

    def test_raw_tick_counters_reject_bool_float_negative_and_nonfinite(self):
        for value in (True,20050.,-1,float('nan'),float('inf')):
            with self.subTest(value=value):
                self.reject(lambda b:b['proofs']['owned_stop_wall']['supervisor'].update(execution_elapsed_ticks=value))

    def test_descriptor_deadline_is_original_exact_integer_product(self):
        for key,value in (('owner_deadline_tick',10020001),('wall_seconds',3),('owner_start_tick',10000001)):
            with self.subTest(key=key):
                self.reject(lambda b:b['proofs']['owned_stop_wall']['supervisor']['clock_descriptor'].update({key:value}))

    def test_owner_nonce_pid_birth_joins_original_descriptor(self):
        for key,value in (('owner_nonce','9'*32),('owner_pid',9999),('owner_create_time',NOW-30.)):
            with self.subTest(key=key):
                self.reject(lambda b:b['proofs']['target']['supervisor']['clock_descriptor'].update({key:value}))

    def test_cross_process_sample_boot_host_and_frequency_mismatch_rejected(self):
        for key,value in (('boot_id','99999999-9999-9999-9999-999999999999'),('host_id','9'*64),('frequency_hz',10001)):
            with self.subTest(key=key):
                self.reject(lambda b:b['proofs']['owned_stop_wall']['supervisor']['execution_stop_sample'].update({key:value}))

    def test_failed_or_missing_native_clock_never_reconstructs_timing(self):
        for change in ({'native_clock_verified':False},{'clock_failure':{'failure_type':'OSError'}},
            {'execution_stop_sample':None},{'cleanup_end_sample':None}):
            with self.subTest(change=change):
                self.reject(lambda b:b['proofs']['target']['supervisor'].update(change))

    def test_native_attestation_retains_exact_six_returned_api_facts(self):
        for edit in (lambda rows:rows.pop(),lambda rows:rows[1].update(value=True),
            lambda rows:rows[0].update(status='ENTERED'),lambda rows:rows[4].update(value=['9'*64,'bad']),
            lambda rows:rows[5].update(api='counter_before_validation')):
            with self.subTest(edit=edit):
                self.reject(lambda b:edit(b['proofs']['target']['supervisor']['native_clock_receipts'][0]['calls']))

    def test_native_critical_endpoint_missing_or_final_counter_forged_rejected(self):
        self.reject(lambda b:b['proofs']['target']['supervisor']['native_clock_receipts'].pop())
        self.reject(lambda b:b['proofs']['target']['supervisor']['native_clock_receipts'][-1]['calls'][5].update(value=123))

    def test_every_native_member_needs_observed_executable_parent_and_birth(self):
        for edit in (lambda rows:rows.pop(),lambda rows:rows[0].update(exe=''),
            lambda rows:rows[0].update(ppid=999999),lambda rows:rows[0].update(create_time=NOW-1000.),
            lambda rows:rows[0].update(ownership='UNASSIGNED')):
            with self.subTest(edit=edit):
                self.reject(lambda b:edit(b['proofs']['target']['supervisor']['native_member_observations']))

    def test_first_owned_raw_sample_requires_original_native_receipt(self):
        self.reject(lambda b:b['proofs']['target']['supervisor']['native_member_observations'][0]['first_observed_sample'].update(tick=10000999))

    def test_member_parent_cycle_self_parent_or_later_birth_is_rejected(self):
        def cycle(bundle):
            rows=bundle['proofs']['target']['supervisor']['native_member_observations']
            rows[0]['ppid']=rows[1]['pid']; rows[1]['ppid']=rows[0]['pid']
        self.reject(cycle)
        self.reject(lambda b:b['proofs']['target']['supervisor']['native_member_observations'][0].update(
            ppid=b['proofs']['target']['supervisor']['native_member_observations'][0]['pid']))

    def test_unassigned_original_popen_handle_requires_returned_verified_cleanup(self):
        for change in ({'entered':True,'returned':False},{'verified':False},{'errors':['kill failed']}):
            with self.subTest(change=change):
                self.reject(lambda b:b['proofs']['target']['supervisor']['original_popen_cleanup'].update(change))

    def test_hot_sample_scope_is_explicit_and_count_cannot_understate_retained_facts(self):
        for change in ({'native_sample_count':4},{'native_sample_count':True},
            {'native_attestation_scope':'ALL_SUCCESSFUL_NATIVE_API_FACTS'}):
            with self.subTest(change=change):
                self.reject(lambda b:b['proofs']['target']['supervisor'].update(change))

    def test_synchronized_sampling_raw_endpoints_and_ticks_join(self):
        for edit in (lambda o:o.update(sampling_ticks=5001),lambda o:o.update(sampling_ticks=True),
            lambda o:o['sampling_end_sample'].update(tick=40000001),
            lambda o:o['native_clock_receipts'][1]['calls'][5].update(value=40006001)):
            with self.subTest(edit=edit):self.reject(lambda b:edit(b['proofs']['source_cost']['observations']))

    def test_sampling_seconds_is_display_only_and_legacy_field_rejected(self):
        for change in ({'sampling_seconds_display':.5001},{'sampling_seconds_display':True},{'sampling_seconds':.5}):
            with self.subTest(change=change):self.reject(lambda b:b['proofs']['source_cost']['observations'].update(change))

    def test_utc_freshness_is_independent_of_valid_raw_clock(self):
        expires=admission.utc_epoch(self.bundle['proofs']['target']['expires_utc'])
        with self.assertRaises(admission.AdmissionError): self.validate(now=expires)

    def test_unowned_public_admission_refuses_before_context_or_evidence_read(self):
        with mock.patch.dict(admission.os.environ,{},clear=True), \
            mock.patch.object(admission,'make_request',side_effect=AssertionError('Unowned context read')), \
            mock.patch('builtins.__import__',side_effect=AssertionError('Unowned runtime import')):
            with self.assertRaisesRegex(admission.AdmissionError,'ownership'):admission.verify_admission()

    def test_explicit_admission_cli_uses_inherited_guard_before_request_read(self):
        with mock.patch.dict(admission.os.environ,{},clear=True), \
            mock.patch.object(admission,'strict_json',side_effect=AssertionError('Unowned request read')):
            self.assertEqual(admission.main(['--request','logs/unowned_request.json']),2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
