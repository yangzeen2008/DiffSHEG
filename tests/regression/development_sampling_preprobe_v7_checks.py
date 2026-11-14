"""E178 CPU-only staged gate/target controls. No real device or material read."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_preprobe_v7 as probe
gate = probe.gate
NOW = 1790000000
GPU = 'GPU-33333333-3333-3333-3333-333333333333'


def synthetic_authority(phases, **_):
    """Mock only for the unrelated missing-file guard fixture."""
    return {phase:dict(binding=dict(path='synthetic_outcomes/'+phase+'.json',bytes=1,sha256='a'*64),
        seal=dict(fixture_only=True)) for phase in phases}


def synthetic_complete_cluster():
    module=gate.outcome
    return dict(binding=dict(path=module.CLUSTER_PATH,bytes=1,sha256='a'*64),
        manifest=dict(schema=module.CLUSTER_SCHEMA,namespace=module.NAMESPACE,fixture_only=False,
            cluster_id='c'*32,source_bindings=[dict(path=path,bytes=1,sha256='d'*64)
                for path in module.SOURCE_PATHS],admin_caps=copy.deepcopy(module.CAPS),
            automatic_retries=0,budget_extension=False))


def utc(value):
    return datetime.fromtimestamp(value,timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


class StagedProofChecks(unittest.TestCase):
    def setUp(self):
        self.context = gate.fixture_context()
        self.bundle = probe.fixture_bundle(self.context,NOW)

    def test_real_failed_outer_seal_blocks_staged_material_before_any_request_read(self):
        class Guard:
            def check(self,label='check'):return 123
            def guarded_action(self,label,action):self.check(label); return action()
        module=gate.outcome
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/module.OUTCOME_PATHS['target']
            path.parent.mkdir(parents=True)
            seal={key:None for key in module.SEAL_KEYS}
            seal.update(schema=module.SCHEMA,status='FAIL_ADMINISTRATIVE_FINAL_OUTCOME',
                phase='target',fixture_only=False)
            path.write_text(json.dumps(seal),encoding='utf8')
            with mock.patch.object(module,'load_cluster',return_value=synthetic_complete_cluster()), \
                mock.patch.object(module,'_verify_binding',side_effect=AssertionError('Early original capture read')), \
                mock.patch.object(gate,'confined',side_effect=AssertionError('Early staged path IO')), \
                mock.patch.object(probe,'validate_request',side_effect=AssertionError('Early material/request read')):
                with self.assertRaisesRegex(module.OutcomeError,'Successful actual final outcome'):
                    probe.verify_preprobe(root=root,guard=Guard())

    def test_preprobe_requires_three_producers_and_preprobe_review_without_cost_cycle(self):
        self.assertEqual(probe.OUTCOME_PHASES,
            ('target','owned_stop_wall','owned_stop_rss','preprobe_review'))

    def test_authority_failure_precedes_request_material_or_proof_existence(self):
        class Guard:
            def check(self,label='check'):return 123
        original=KeyboardInterrupt('SYNTHETIC RAW DEADLINE')
        with mock.patch.object(gate.outcome,'verify_required',side_effect=original) as verify, \
            mock.patch.object(gate,'confined',side_effect=AssertionError('Early staged path IO')), \
            mock.patch.object(probe,'validate_request',side_effect=AssertionError('Early request/material read')):
            with self.assertRaises(KeyboardInterrupt) as caught:probe.verify_preprobe(guard=Guard())
        self.assertIs(caught.exception,original)
        self.assertEqual(verify.call_args.args[0],probe.OUTCOME_PHASES)

    def reject(self, change, *, now=NOW):
        value = copy.deepcopy(self.bundle); change(value)
        with self.assertRaises(gate.AdmissionError):
            probe.validate_preprobe_bundle(value,self.context,now_epoch=now)

    def test_three_proof_positive_is_structural_only_without_cost(self):
        value = probe.validate_preprobe_bundle(self.bundle,self.context,now_epoch=NOW)
        self.assertEqual(set(self.bundle['proofs']), {'target','owned_stop_wall','owned_stop_rss'})
        self.assertEqual(value['status'],'STRUCTURAL_VALIDATION_ONLY')
        self.assertFalse(value['preprobe_metadata_passed'])
        self.assertFalse(value['execution_ready'])
        self.assertEqual(value['cold_probe_field_calls'],200)
        self.assertFalse(value['source_cost_required'])
        self.assertFalse(value['full_reference_admitted']); self.assertFalse(value['full_timing_admitted'])

    def test_source_cost_cannot_be_inserted_as_a_stage_prerequisite(self):
        self.reject(lambda v:v['proofs'].update(source_cost=copy.deepcopy(v['proofs']['target'])))

    def test_each_required_kind_is_not_optional(self):
        for kind in probe.KINDS:
            with self.subTest(kind=kind): self.reject(lambda v:v['proofs'].pop(kind))

    def test_context_nonce_must_join_all_three_jobs(self):
        self.reject(lambda v:v['proofs']['owned_stop_rss'].update(context_nonce='a'*32))

    def test_fixture_marker_cannot_be_removed_from_one_job(self):
        self.reject(lambda v:v['proofs']['target'].update(fixture_only=False))

    def test_expiry_is_inclusive_and_not_caller_extended(self):
        expires = gate.utc_epoch(self.bundle['proofs']['target']['expires_utc'])
        self.reject(lambda v:None,now=expires)
        self.reject(lambda v:v['proofs']['target'].update(expires_utc=utc(NOW+1000)))

    def test_future_observation_is_rejected(self):
        self.reject(lambda v:v['proofs']['target'].update(issued_utc=utc(NOW+1)))

    def test_cross_host_or_boot_evidence_cannot_join(self):
        for key,value in [('host_id','3'*64),('boot_id','55555555-5555-5555-5555-555555555555')]:
            with self.subTest(key=key): self.reject(lambda v:v['proofs']['owned_stop_wall']['identity'].update({key:value}))

    def test_gpu_uuid_and_software_must_join(self):
        self.reject(lambda v:v['proofs']['owned_stop_rss']['identity'].update(gpu_uuid='GPU-55555555-5555-5555-5555-555555555555'))
        self.reject(lambda v:v['proofs']['owned_stop_rss']['identity']['software'].update(driver='other'))

    def test_deterministic_flags_are_typed_and_complete(self):
        self.reject(lambda v:v['proofs']['target']['identity']['deterministic_flags'].update(grad_enabled=0))

    def test_source_and_bank_bindings_are_fixed(self):
        self.reject(lambda v:v['proofs']['target']['identity']['input_bank'].update(sha256='3'*64))
        self.reject(lambda v:v['proofs']['target']['identity']['source_bindings'].pop(gate.RUNTIME['path']))

    def test_historical_material_is_not_current_checkpoint_verification(self):
        self.reject(lambda v:v['material'].update(checkpoint_bytes_current_verified=True))
        self.reject(lambda v:v['material'].update(encoder_current_verified=True))
        self.reject(lambda v:v['material'].update(requires_worker_material_recheck=False))

    def test_material_config_and_model_source_whitelist_cannot_drift(self):
        self.reject(lambda v:v['material']['checkpoint'].update(sha256='2'*64))
        self.reject(lambda v:v['material']['model_source_hashes'].update({'models/transformer.py':'2'*64}))
        self.reject(lambda v:v['material']['model_source_hashes'].update({'untrusted.py':'2'*64}))

    def test_target_must_be_actual_query_without_checkpoint_or_model(self):
        for change in [{'actual_device_query':False},{'model_calls':1},{'checkpoint_read':True},{'archive_read':True}]:
            with self.subTest(change=change): self.reject(lambda v:v['proofs']['target']['observations'].update(change))

    def test_native_cleanup_and_residual_processes_are_blocking(self):
        for change in [{'cleanup_verified':False},{'native_owned_members_after_cleanup':1},{'remaining_running':[1]}]:
            with self.subTest(change=change): self.reject(lambda v:v['proofs']['target']['supervisor'].update(change))

    def test_pid_create_time_and_nonce_cannot_be_reused_between_jobs(self):
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor'].update(nonce=v['proofs']['target']['supervisor']['nonce']))
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor']['worker'].update(pid=True))

    def test_stop_observation_requires_real_trigger_and_no_cuda(self):
        self.reject(lambda v:v['proofs']['owned_stop_wall']['observations'].update(trigger_observed=False))
        self.reject(lambda v:v['proofs']['owned_stop_rss']['observations'].update(cuda_calls=1))

    def test_wall_stop_cannot_be_fabricated_from_rss_or_early_exit(self):
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor'].update(observed_worker_tree_peak_rss_bytes=(64<<20)+1))
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor'].update(execution_elapsed_seconds=1.9,elapsed_seconds=1.905))

    def test_rss_stop_must_exceed_fixed_cap_before_wall(self):
        self.reject(lambda v:v['proofs']['owned_stop_rss']['supervisor'].update(observed_worker_tree_peak_rss_bytes=64<<20))
        self.reject(lambda v:v['proofs']['owned_stop_rss']['supervisor'].update(execution_elapsed_seconds=2,elapsed_seconds=2.2))

    def test_stop_and_target_caps_cannot_be_changed(self):
        self.reject(lambda v:v['proofs']['target']['supervisor']['resource_caps'].update(wall_seconds=61))
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor']['resource_caps'].update(poll_seconds=.02))

    def test_independent_review_must_not_be_full_cost_review(self):
        self.reject(lambda v:v['independent_review'].update(status='PASS_CURRENT_TARGET_STOP_AND_SOURCE_COST'))

    def test_reviewer_must_be_independent_of_every_owned_job(self):
        self.reject(lambda v:v['independent_review']['reviewer_process'].update(pid=v['proofs']['target']['supervisor']['owner']['pid']))
        self.reject(lambda v:v['independent_review'].update(independent=False))

    def test_review_must_follow_all_observations_and_be_fresh(self):
        self.reject(lambda v:v['independent_review'].update(issued_utc=utc(NOW-11)))
        self.reject(lambda v:v['independent_review']['reviewer_process'].update(create_time=NOW-1000))

    def test_review_binding_sets_exactly_three_current_proofs(self):
        self.reject(lambda v:v['independent_review']['reviewed_proof_bindings'].pop('owned_stop_rss'))
        self.reject(lambda v:v['independent_review']['reviewed_capture_bindings']['target'].update(sha256='b'*64))

    def test_unbounded_or_nonfinite_metadata_cannot_enter(self):
        self.reject(lambda v:v['proofs']['target']['supervisor'].update(elapsed_seconds=float('nan')))
        self.reject(lambda v:v.update(extra=1))


class RawStagedControls(unittest.TestCase):
    setUp=StagedProofChecks.setUp
    reject=StagedProofChecks.reject
    def test_legacy_float_cannot_reenter_the_staged_permission(self):
        self.reject(lambda b:b['proofs']['owned_stop_wall']['supervisor'].update(execution_elapsed_seconds=2.005))

    def test_descriptor_and_target_host_boot_are_joined(self):
        self.reject(lambda b:b['proofs']['target']['supervisor']['clock_descriptor'].update(host_id='8'*64))
        self.reject(lambda b:b['proofs']['target']['supervisor']['clock_descriptor'].update(boot_id='88888888-8888-8888-8888-888888888888'))

    def test_shared_native_frequency_is_required_across_all_jobs(self):
        self.reject(lambda b:b['proofs']['owned_stop_rss']['supervisor']['execution_stop_sample'].update(frequency_hz=10001))

    def test_raw_counter_does_not_extend_utc_expired_target(self):
        self.reject(lambda b:None,now=NOW+200)

    def test_zero_unknown_native_clock_cannot_issue_preprobe_permission(self):
        for change in ({'native_clock_verified':False},{'clock_failure':'interrupted'},
            {'execution_elapsed_ticks':None},{'cleanup_end_sample':None}):
            with self.subTest(change=change):self.reject(lambda b:b['proofs']['target']['supervisor'].update(change))

    def test_native_parent_executable_metadata_is_not_optional_for_preprobe(self):
        self.reject(lambda b:b['proofs']['target']['supervisor']['native_member_observations'].pop())
        self.reject(lambda b:b['proofs']['target']['supervisor']['native_member_observations'][0].update(exe=''))

    def test_original_popen_not_verified_inactive_blocks_preprobe(self):
        self.reject(lambda b:b['proofs']['owned_stop_rss']['supervisor']['original_popen_cleanup'].update(verified=False))

    def test_cold200_structural_pass_keeps_all_training_full_and_promotion_closed(self):
        result=probe.validate_preprobe_bundle(self.bundle,self.context,now_epoch=NOW)
        for name in ('execution_ready','real_backend_admitted','training_authorized','default_promotion_authorized',
            'full_sampling_completion_proven','new_generated_quality_evaluated','full_reference_admitted','full_timing_admitted'):
            self.assertIs(result[name],False)

    def test_unowned_public_preprobe_refuses_before_existence_or_metadata_read(self):
        with mock.patch.dict(gate.os.environ,{},clear=True), \
            mock.patch.object(gate,'confined',side_effect=AssertionError('Unowned path read')):
            with self.assertRaisesRegex(gate.AdmissionError,'ownership'):probe.verify_preprobe()

    def test_injected_original_guard_checks_missing_proofs_and_return(self):
        class Guard:
            def __init__(self):self.events=[]
            def check(self,label='check'):self.events.append(label)
            def guarded_action(self,label,action):
                self.check(label+':before'); result=action(); self.check(label+':after'); return result
        guard=Guard()
        with tempfile.TemporaryDirectory() as directory, \
            mock.patch.object(gate,'verify_outcomes',side_effect=synthetic_authority):
            result=probe.verify_preprobe(root=Path(directory),guard=guard)
        self.assertEqual(result['reason'],'MISSING_CURRENT_PREPROBE_PROOFS')
        self.assertIn('preprobe:entry',guard.events)
        self.assertIn('preprobe:missing-proof-return',guard.events)
        self.assertEqual(sum(label.endswith(':before') for label in guard.events),6)


class BoundedAuthorityExportControls(unittest.TestCase):
    def test_cost_permission_exports_bindings_without_repeating_raw_native_ledgers(self):
        """Exercise export size with explicitly mocked synthetic evidence joins."""
        class Guard:
            def check(self,label='check'):return 123
            def guarded_action(self,label,action):self.check(label); return action()
        def bound(rel):return dict(path=rel,bytes=1,sha256='a'*64)
        authority=synthetic_authority(probe.OUTCOME_PHASES)
        for entry in authority.values():entry['seal']['clock_receipts']=['x'*(1<<20)]
        current=dict(context=gate.fixture_context(),material=probe.material_template(),
            material_binding=bound(probe.MATERIAL_PATH),preprobe_binding=bound(probe.SELF_REL),
            admission_verifier_binding=bound(gate.VERIFIER_REL),
            producer_bindings={kind:bound(rel) for kind,rel in probe.PRODUCERS.items()},
            model_source_bindings={rel:bound(rel) for rel in probe.MODEL_SOURCE_HASHES})
        records={kind:dict(kind=kind,fixture_only=False,context_nonce='c'*32,
            producer=current['producer_bindings'][kind],
            raw_capture=bound(gate.PROOF_ROOT+'/'+kind+'_capture.json'),identity=dict(synthetic=True),
            issued_utc=utc(NOW),expires_utc=utc(NOW+200)) for kind in probe.KINDS}
        reviewed=dict(fixture_only=False,producer=current['producer_bindings']['independent_review'],
            reviewed_proof_bindings={kind:bound(rel) for kind,rel in probe.PROOF_PATHS.items()})
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def read(path,**kwargs):
                rel=Path(path).relative_to(root).as_posix()
                if rel == probe.REQUEST_PATH:return current
                if rel == probe.REVIEW_PATH:return reviewed
                for kind,row in records.items():
                    if rel == probe.PROOF_PATHS[kind]:return row
                    if rel == row['raw_capture']['path']:
                        raw={key:value for key,value in row.items() if key != 'raw_capture'}
                        return dict(raw,schema=gate.RAW_SCHEMA)
                raise AssertionError('Unexpected synthetic read: '+rel)
            with mock.patch.object(Path,'is_file',return_value=True), \
                mock.patch.object(gate,'verify_outcomes',return_value=authority), \
                mock.patch.object(gate.outcome,'match_record',return_value=None), \
                mock.patch.object(probe,'validate_request',return_value=current), \
                mock.patch.object(probe,'validate_preprobe_bundle',return_value=dict(status='SYNTHETIC_ONLY')), \
                mock.patch.object(gate,'strict_json',side_effect=read), \
                mock.patch.object(gate,'metadata_binding',side_effect=lambda rel,*a,**kw:bound(rel)), \
                mock.patch.object(gate,'verify_binding',return_value=None):
                result=probe.verify_preprobe(root=root,guard=Guard())
        self.assertEqual(result['verified_outcome_bindings'],
            {phase:entry['binding'] for phase,entry in authority.items()})
        self.assertNotIn('verified_outcomes',result)
        self.assertNotIn('clock_receipts',json.dumps(result,sort_keys=True))
        self.assertLess(len(json.dumps(result,sort_keys=True)),50000)
        self.assertIs(result['execution_ready'],False)
        self.assertIs(result['training_authorized'],False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
