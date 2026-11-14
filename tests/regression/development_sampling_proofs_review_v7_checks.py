"""E178 independent review CPU controls; all fixtures remain synthetic."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_admission_v7 as gate
from assets import development_sampling_preprobe_v7 as stage
from assets import review_development_sampling_proofs_v7 as review

NOW = 1790000000


def synthetic_authority(phases, **_):
    """Explicit mock for old file/parser fixtures, never an actual outer seal."""
    return {phase:dict(binding=dict(path='synthetic_outcomes/'+phase+'.json',bytes=1,sha256='a'*64),
        seal=dict(fixture_only=True)) for phase in phases}


def synthetic_complete_cluster():
    module=gate.outcome
    return dict(binding=dict(path=module.CLUSTER_PATH,bytes=1,sha256='a'*64),
        manifest=dict(schema=module.CLUSTER_SCHEMA,namespace=module.NAMESPACE,fixture_only=False,
            cluster_id='c'*32,source_bindings=[dict(path=path,bytes=1,sha256='d'*64)
                for path in module.SOURCE_PATHS],admin_caps=copy.deepcopy(module.CAPS),
            automatic_retries=0,budget_extension=False))


def snapshot(phase):
    context = gate.fixture_context()
    bundle = stage.fixture_bundle(context, NOW) if phase == 'preprobe' else gate.fixture_bundle(context, NOW)
    prior = bundle['independent_review']
    args = dict(phase=phase, proof_bindings=prior['reviewed_proof_bindings'],
        producer=prior['producer'], reviewer_process=prior['reviewer_process'],
        now_epoch=NOW, fixture_only=True, material=bundle.get('material'))
    return bundle['proofs'], context, args


class StructuralReviewControls(unittest.TestCase):
    def test_three_proof_stage_does_not_require_cost(self):
        proofs, context, args = snapshot('preprobe')
        result = review.review_snapshot(proofs, context, **args)
        self.assertEqual(result['status'], 'PASS_CURRENT_TARGET_AND_STOPS_FOR_COLD200')
        self.assertEqual(set(result['reviewed_proof_bindings']), set(stage.KINDS))
        self.assertTrue(result['fixture_only'])

    def test_complete_review_requires_exact_four_proofs(self):
        proofs, context, args = snapshot('complete')
        self.assertEqual(review.review_snapshot(proofs, context, **args)['status'],
                         'PASS_CURRENT_TARGET_STOP_AND_SOURCE_COST')
        del proofs['source_cost']
        with self.assertRaises(gate.AdmissionError):
            review.review_snapshot(proofs, context, **args)

    def test_owned_worker_cannot_review_itself(self):
        proofs, context, args = snapshot('preprobe')
        for identity in (proofs['target']['supervisor']['owner'], proofs['target']['supervisor']['worker']):
            args['reviewer_process'] = identity
            with self.subTest(identity=identity), self.assertRaises(gate.AdmissionError):
                review.review_snapshot(proofs, context, **args)

    def test_expired_proofs_and_stale_reviewer_rejected(self):
        proofs, context, args = snapshot('preprobe')
        for change in (dict(now_epoch=NOW+201),
                       dict(reviewer_process=dict(pid=999, create_time=NOW-1000))):
            with self.subTest(change=change), self.assertRaises(gate.AdmissionError):
                review.review_snapshot(proofs, context, **dict(args, **change))

    def test_wrong_uuid_or_shared_owned_job_rejected(self):
        proofs, context, args = snapshot('preprobe')
        altered = copy.deepcopy(proofs)
        altered['owned_stop_rss']['identity']['gpu_uuid'] = 'GPU-77777777-7777-7777-7777-777777777777'
        with self.assertRaises(gate.AdmissionError):
            review.review_snapshot(altered, context, **args)
        altered = copy.deepcopy(proofs)
        altered['owned_stop_rss']['supervisor']['nonce'] = altered['owned_stop_wall']['supervisor']['nonce']
        with self.assertRaises(gate.AdmissionError):
            review.review_snapshot(altered, context, **args)

    def test_wall_deadline_cannot_be_relaxed(self):
        proofs, context, args = snapshot('preprobe')
        proofs['owned_stop_wall']['supervisor']['execution_elapsed_seconds'] = 2.011
        proofs['owned_stop_wall']['supervisor']['elapsed_seconds'] = 2.016
        with self.assertRaises(gate.AdmissionError):
            review.review_snapshot(proofs, context, **args)

    def test_cost_fake_calls_update_or_state_mutation_rejected(self):
        for change in (dict(actual_field_calls=199), dict(optimizer_updates=1),
                       dict(model_hash_after='0'*64), dict(material_rechecked_by_worker=False)):
            proofs, context, args = snapshot('complete')
            proofs['source_cost']['observations'].update(change)
            with self.subTest(change=change), self.assertRaises(gate.AdmissionError):
                review.review_snapshot(proofs, context, **args)

    def test_review_bindings_cannot_use_arbitrary_paths(self):
        proofs, context, args = snapshot('preprobe')
        args['proof_bindings']['target']['path'] = 'elsewhere.json'
        with self.assertRaises(gate.AdmissionError):
            review.review_snapshot(proofs, context, **args)


class FileReviewControls(unittest.TestCase):
    def test_real_failed_outcome_blocks_both_review_phases_before_first_proof_read(self):
        module=gate.outcome
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/module.OUTCOME_PATHS['target']
            path.parent.mkdir(parents=True)
            seal={key:None for key in module.SEAL_KEYS}
            seal.update(schema=module.SCHEMA,status='FAIL_ADMINISTRATIVE_FINAL_OUTCOME',
                phase='target',fixture_only=False)
            path.write_text(json.dumps(seal),encoding='utf8')
            for phase in ('preprobe','complete'):
                with self.subTest(phase=phase), \
                    mock.patch.object(module,'load_cluster',return_value=synthetic_complete_cluster()), \
                    mock.patch.object(module,'_verify_binding',side_effect=AssertionError('Early original capture read')), \
                    mock.patch.object(review,'read_current_proofs',side_effect=AssertionError('Early canonical/raw proof read')):
                    with self.assertRaisesRegex(module.OutcomeError,'Successful actual final outcome'):
                        review.run_review(phase,root=root,guard=FakeGuard())

    def test_success_collector_uses_original_fstat_and_exact_encoded_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'review.json'; custody=[]
            identity=review.publish_review(path,dict(status='SYNTHETIC_PASS_ONLY'),lambda:None,
                root=root,guard=FakeGuard(),publication_custody=custody)
            self.assertEqual(len(custody),1)
            self.assertEqual(set(custody[0]),{'binding','inode'})
            self.assertEqual(custody[0]['binding'],gate.metadata_binding('review.json',root))
            self.assertEqual(custody[0]['inode'],dict(st_dev=identity[0],st_ino=identity[1]))

    def test_collector_capture_failure_revokes_owned_review_preserving_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'review.json'; custody=[]
            original=KeyboardInterrupt('SYNTHETIC CAPTURE DEADLINE')
            with mock.patch.object(gate.outcome,'capture_created',side_effect=original):
                with self.assertRaises(KeyboardInterrupt) as caught:
                    review.publish_review(path,dict(status='SYNTHETIC_PASS_ONLY'),lambda:None,
                        root=root,guard=FakeGuard(),publication_custody=custody)
            self.assertIs(caught.exception,original)
            self.assertFalse(path.exists()); self.assertEqual(custody,[])
            self.assertEqual(len(original.owned_publication_revocation_receipt['revoked']),1)

    def test_same_bytes_foreign_creation_cannot_publish_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'review.json'
            preserved = Path(directory)/'original.json'
            value = dict(status='SYNTHETIC_PASS_ONLY')
            def replace_without_changing_bytes():
                original = path.read_bytes()
                path.rename(preserved)
                path.write_bytes(original)
            with self.assertRaisesRegex(gate.AdmissionError, 'original creation') as caught:
                review.publish_review(path, value, replace_without_changing_bytes)
            self.assertEqual(path.read_bytes(), preserved.read_bytes())
            self.assertEqual(len(caught.exception.owned_publication_revocation_receipt['skipped_foreign']), 1)
            self.assertEqual(caught.exception.owned_publication_revocation_receipt['revoked'], [])

    def test_interrupt_revokes_canonical_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'review.json'
            with mock.patch.object(review.os, 'fsync', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    review.publish_review(path, dict(status='SYNTHETIC_PASS_ONLY'), lambda: None)
            self.assertFalse(path.exists())
            self.assertEqual(len(list(Path(directory).glob('review.rejected.*.json'))), 1)

    def test_replaced_publication_is_not_moved_as_our_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'review.json'; preserved = Path(directory)/'original.json'
            primary = KeyboardInterrupt('SYNTHETIC REPLACEMENT')
            def replace():
                path.rename(preserved)
                path.write_bytes(b'unowned replacement')
                raise primary
            with self.assertRaises(KeyboardInterrupt) as caught:
                review.publish_review(path, dict(status='SYNTHETIC_PASS_ONLY'), replace)
            self.assertIs(caught.exception, primary)
            self.assertEqual(len(primary.owned_publication_revocation_receipt['skipped_foreign']), 1)
            self.assertEqual(primary.owned_publication_revocation_receipt['errors'], [])
            self.assertEqual(path.read_bytes(), b'unowned replacement')
            self.assertEqual(gate.strict_json(preserved), dict(status='SYNTHETIC_PASS_ONLY'))

    def test_fsync_failure_revokes_canonical_pass_and_keeps_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'review.json'
            value = dict(status='SYNTHETIC_PASS_ONLY')
            with mock.patch.object(review.os, 'fsync', side_effect=OSError('injected sync failure')):
                with self.assertRaises(OSError):
                    review.publish_review(path, value, lambda: None)
            self.assertFalse(path.exists())
            rejected = list(Path(directory).glob('review.rejected.*.json'))
            self.assertEqual(len(rejected), 1)
            self.assertEqual(gate.strict_json(rejected[0]), value)

    def test_final_validation_failure_revokes_pass_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'review.json'
            final = mock.Mock(side_effect=gate.AdmissionError('injected source drift'))
            with self.assertRaises(gate.AdmissionError):
                review.publish_review(path, dict(status='SYNTHETIC_PASS_ONLY'), final)
            self.assertFalse(path.exists()); final.assert_called_once()
            self.assertEqual(len(list(Path(directory).glob('review.rejected.*.json'))), 1)

    def test_secondary_rename_failure_preserves_original_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'review.json'
            primary=KeyboardInterrupt('SYNTHETIC PRIMARY')
            def cancel(): raise primary
            with mock.patch.object(Path,'rename',side_effect=OSError('SYNTHETIC SECONDARY')):
                with self.assertRaises(KeyboardInterrupt) as caught:
                    review.publish_review(path,dict(status='SYNTHETIC_PASS_ONLY'),cancel)
            self.assertIs(caught.exception,primary)
            self.assertTrue(path.exists())
            self.assertEqual(primary.owned_publication_revocation_receipt['errors'][0]['type'],'OSError')
            self.assertEqual(primary.owned_publication_revocation_receipt['revoked'],[])

    def test_existing_review_is_preserved_and_not_revalidated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'review.json'; path.write_bytes(b'prior history')
            final = mock.Mock()
            with self.assertRaises(gate.AdmissionError):
                review.publish_review(path, dict(status='SYNTHETIC_PASS_ONLY'), final)
            self.assertEqual(path.read_bytes(), b'prior history'); final.assert_not_called()

    def test_exact_empty_whitelisted_source_is_allowed_but_not_empty_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root/'utils/__init__.py'
            path.parent.mkdir(); path.write_bytes(b'')
            review.verify_review_binding(gate.binding(path, root), root)
            other = root/'empty.json'; other.write_bytes(b'')
            with self.assertRaises(gate.AdmissionError):
                review.verify_review_binding(gate.binding(other, root), root)

    def write_fixture(self, root):
        proofs, context, _ = snapshot('preprobe')
        for kind, record in proofs.items():
            record['fixture_only'] = False  # structural fixture, never production evidence
            producer = gate.confined(gate.PRODUCERS[kind], root)
            producer.parent.mkdir(parents=True, exist_ok=True)
            producer.write_bytes(b'synthetic producer source')
            record['producer'] = gate.metadata_binding(gate.PRODUCERS[kind], root)
            raw_path = gate.confined(gate.PROOF_ROOT+'/'+kind+'_capture.json', root)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw = {k:v for k,v in record.items() if k != 'raw_capture'}
            raw['schema'] = review.RAW_SCHEMA
            raw_path.write_text(json.dumps(raw), encoding='utf8')
            record['raw_capture'] = gate.metadata_binding(raw_path.relative_to(root).as_posix(), root)
            gate.confined(gate.PROOF_PATHS[kind], root).write_text(json.dumps(record), encoding='utf8')
        return context, proofs

    def test_exact_raw_byte_binding_and_join(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); context, proofs = self.write_fixture(root)
            with mock.patch.object(gate, 'verify_outcomes', side_effect=synthetic_authority), \
                 mock.patch.object(gate.outcome, 'match_record', return_value=None), \
                 mock.patch.object(gate, 'load_context', return_value=context):
                result = review.read_current_proofs('preprobe', root=root)
                self.assertEqual(result[1], proofs)
                path = gate.confined(proofs['target']['raw_capture']['path'], root)
                path.write_text('{}', encoding='utf8')
                with self.assertRaises(gate.AdmissionError):
                    review.read_current_proofs('preprobe', root=root)

    def test_rehashed_forged_raw_still_fails_semantic_join(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); context, proofs = self.write_fixture(root)
            row = proofs['target']; path = gate.confined(row['raw_capture']['path'], root)
            raw = gate.strict_json(path); raw['observations']['actual_device_query'] = False
            path.write_text(json.dumps(raw), encoding='utf8')
            row['raw_capture'] = gate.metadata_binding(path.relative_to(root).as_posix(), root)
            gate.confined(gate.PROOF_PATHS['target'], root).write_text(json.dumps(row), encoding='utf8')
            with mock.patch.object(gate, 'verify_outcomes', side_effect=synthetic_authority), \
                 mock.patch.object(gate.outcome, 'match_record', return_value=None), \
                 mock.patch.object(gate, 'load_context', return_value=context), self.assertRaises(gate.AdmissionError):
                review.read_current_proofs('preprobe', root=root)

    def test_source_drift_and_fixture_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); context, proofs = self.write_fixture(root)
            path = gate.confined(gate.PRODUCERS['target'], root)
            path.write_bytes(b'changed source')
            with mock.patch.object(gate, 'verify_outcomes', side_effect=synthetic_authority), \
                 mock.patch.object(gate.outcome, 'match_record', return_value=None), \
                 mock.patch.object(gate, 'load_context', return_value=context), self.assertRaises(gate.AdmissionError):
                review.read_current_proofs('preprobe', root=root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); context, proofs = self.write_fixture(root)
            row = proofs['target']; row['fixture_only'] = True
            gate.confined(gate.PROOF_PATHS['target'], root).write_text(json.dumps(row), encoding='utf8')
            with mock.patch.object(gate, 'verify_outcomes', side_effect=synthetic_authority), \
                 mock.patch.object(gate.outcome, 'match_record', return_value=None), \
                 mock.patch.object(gate, 'load_context', return_value=context), self.assertRaises(gate.AdmissionError):
                review.read_current_proofs('preprobe', root=root)

    def test_default_has_no_evidence_or_process_access(self):
        with mock.patch.object(review, 'run_review', side_effect=AssertionError('execution forbidden')), \
             mock.patch.object(gate, 'load_context', side_effect=AssertionError('metadata read forbidden')):
            self.assertEqual(review.main([]), 0)
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('numpy', sys.modules)


class FakeGuard:
    def __init__(self, cancel=None):
        self.cancel=cancel; self.events=[]
    def check(self,label='check'):
        self.events.append(('check',label))
        if label == self.cancel: raise KeyboardInterrupt('original deadline injected')
        return 123
    def guarded_action(self,label,action):
        self.check(label+':before')
        self.events.append(('entered',label))
        result=action()
        self.events.append(('returned',label))
        self.check(label+':after')
        return result


class RawReviewControls(unittest.TestCase):
    def test_standalone_review_refuses_before_proof_reads_or_runtime_import(self):
        import os
        with mock.patch.dict(os.environ,{},clear=True), \
            mock.patch.object(review,'read_current_proofs',side_effect=AssertionError('Unowned proof read')), \
            mock.patch('builtins.__import__',side_effect=AssertionError('Unowned runtime import')):
            with self.assertRaisesRegex(gate.AdmissionError,'ownership'):review.run_review('complete')

    def test_same_injected_guard_surrounds_each_individual_json_read_and_hash(self):
        guard=FakeGuard()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'source.json'; path.write_text('{"value":1}',encoding='utf8')
            self.assertEqual(gate.strict_json(path,guard=guard),{'value':1})
            item=gate.binding(path,root,guard=guard)
            gate.verify_binding(item,root,guard=guard)
        actions=[row for row in guard.events if row[0]=='returned']
        self.assertEqual(len(actions),3)
        self.assertTrue(actions[0][1].startswith('metadata-json-read:'))

    def test_original_guard_cancellation_prevents_file_read(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'source.json'; path.write_bytes(b'{}')
            guard=FakeGuard('metadata-json-read:'+str(path)+':before')
            with mock.patch.object(Path,'open',side_effect=AssertionError('Read past original deadline')):
                with self.assertRaises(KeyboardInterrupt):gate.strict_json(path,guard=guard)

    def test_publication_post_fsync_cancel_retains_returned_fact_and_revokes_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'review.json'
            guard=FakeGuard('review-publication:fsync:after')
            with self.assertRaises(KeyboardInterrupt):
                review.publish_review(path,dict(status='SYNTHETIC_PASS_ONLY'),lambda:None,guard=guard)
            self.assertFalse(path.exists())
            self.assertIn(('returned','review-publication:fsync'),guard.events)
            self.assertEqual(len(list(Path(directory).glob('review.rejected.*.json'))),1)

    def test_publication_after_close_cancel_still_revokes_created_owned_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'review.json'; guard=FakeGuard('review-publication:after-close')
            with self.assertRaises(KeyboardInterrupt):
                review.publish_review(path,dict(status='SYNTHETIC_PASS_ONLY'),lambda:None,guard=guard)
            self.assertFalse(path.exists())
            self.assertEqual(len(list(Path(directory).glob('review.rejected.*.json'))),1)

    def test_source_cost_native_endpoint_counter_must_attest_exact_sample(self):
        proofs,context,args=snapshot('complete')
        proofs['source_cost']['observations']['native_clock_receipts'][1]['calls'][5]['value']+=1
        with self.assertRaises(gate.AdmissionError):review.review_snapshot(proofs,context,**args)

    def test_missing_owned_member_executable_or_original_clock_blocks_independent_pass(self):
        for edit in (lambda p:p['target']['supervisor']['native_member_observations'][0].pop('exe'),
            lambda p:p['target']['supervisor'].update(native_clock_verified=False)):
            proofs,context,args=snapshot('preprobe'); edit(proofs)
            with self.assertRaises(gate.AdmissionError):review.review_snapshot(proofs,context,**args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
