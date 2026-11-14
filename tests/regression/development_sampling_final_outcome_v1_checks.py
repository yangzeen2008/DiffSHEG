"""CPU-only metadata adversaries; original QPC/Job/GPU APIs are never called."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from assets import development_sampling_final_outcome_v1 as outcome
from assets import development_sampling_qpc_contract_v1 as qpc


class FakeGuard:
    def guarded_action(self, label, action): return action()
    def check(self, label=''): return 0


def encoded(value): return (json.dumps(value, sort_keys=True, indent=2)+'\n').encode('utf8')


def write(root, rel, value):
    path = root/rel; path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value)); raw = path.read_bytes()
    return dict(path=rel, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def fixture_cluster():
    sources = [dict(path=rel,bytes=0 if rel == 'utils/__init__.py' else 1,
        sha256=hashlib.sha256(b'' if rel == 'utils/__init__.py' else b'x').hexdigest()) for rel in outcome.SOURCE_PATHS]
    return dict(binding=dict(path=outcome.CLUSTER_PATH,bytes=123,sha256='a'*64),
        manifest=dict(schema=outcome.CLUSTER_SCHEMA,namespace=outcome.NAMESPACE,fixture_only=False,
            cluster_id='a'*32,source_bindings=sources,admin_caps=copy.deepcopy(outcome.CAPS),
            automatic_retries=0,budget_extension=False))


def fixture_seal(root, phase='target'):
    """Synthetic claimed native facts for pure negative controls, never execution."""
    cluster = fixture_cluster(); caps=outcome.CAPS['cold200' if phase == 'source_cost' else 'metadata']
    descriptor = dict(schema=qpc.SCHEMA,backend=qpc.BACKEND,host_id='1'*64,
        boot_id='12345678-1234-1234-1234-123456789abc',frequency_hz=1000,
        owner_nonce='2'*32,owner_pid=123,owner_create_time=1.0,
        owner_start_tick=100,owner_deadline_tick=100+caps['wall_seconds']*1000,wall_seconds=caps['wall_seconds'])
    def sample(tick): return {key:descriptor[key] for key in ('backend','host_id','boot_id','frequency_hz')} | dict(tick=tick)
    child=dict(pid=124,create_time=2.0,exe=str(Path(__file__).absolute()),ppid=123,
        first_observed_sample=sample(200),ownership='OWNED_POPEN_HANDLE')
    publications=[]
    for rel in outcome.PUBLICATION_PATHS[phase]:
        bound=write(root,rel,dict(synthetic_metadata=True));info=(root/rel).stat()
        publications.append(dict(binding=bound,inode=dict(st_dev=info.st_dev,st_ino=info.st_ino)))
    terminal=dict(schema=outcome.TERMINAL_SCHEMA,phase=phase,
        child={key:child[key] for key in ('pid','create_time','exe')},cluster_manifest=cluster['binding'],
        publications=publications,revocation_errors=[])
    cleanup=dict(cleanup_verified=True,remaining_running=[],remaining_zombie=[],
        native_owned_members_after_cleanup=0,cleanup_errors=[],
        cleanup_descriptor=dict(schema=qpc.CLEANUP_SCHEMA,descriptor=descriptor,stop_tick=500,
            cleanup_deadline_tick=2500,cleanup_grace_seconds=2),cleanup_end_sample=sample(600),
        cleanup_elapsed_ticks=100,original_popen_cleanup=dict(entered=False,returned=False,verified=True,errors=[]),
        clock_failure=None)
    facts=[]
    names=('identity_before','frequency_before','counter_before_validation','frequency_after',
        'identity_after','counter_after_validation')
    for tick in (100,200,500,600,700):
        values=([descriptor['host_id'],descriptor['boot_id']],1000,tick,1000,
            [descriptor['host_id'],descriptor['boot_id']],tick)
        facts.append(dict(status='VALIDATED',sample=sample(tick),native_receipt=dict(status='NATIVE_SAMPLE_VALIDATED',
            calls=[dict(api=name,status='RETURNED',value=value) for name,value in zip(names,values)])))
    operations={name:dict(entered=True,returned=True) for name in
        ('job_create','process_launch','original_birth_observation','attach_and_resume')}
    receipt=dict(schema='development_sampling_qpc_admin_capture_v1',status='PASS_ADMINISTRATIVE_GUARD_ONLY',
        fixture_only=False,phase=phase,cluster_manifest=cluster['binding'],original_child=child,
        operations=operations,publication_terminal=terminal,descriptor=descriptor,execution_stop_sample=sample(500),
        cleanup=cleanup,resource_caps=caps,observed_tree_peak_rss_bytes=100,errors=[],
        observed_process_returncode=0,clock_failure=False,automatic_retries=0,budget_extension=False,
        clock_receipts=facts[:4],owned_member_observations=[child],successful_hot_samples_not_exported=3,
        hot_poll_count=1,last_hot_poll_fact={},stop_reason=None,native_execution_admitted=False,
        gpu_evidence_admitted=False,training_authorized=False,terminal_postpublication_seal_required=True,
        status_scope='EXECUTION_CLEANUP_CAPTURE_REQUIRES_POSTPUBLICATION_SEAL')
    bound=write(root,outcome.RECEIPT_PATHS[phase],receipt)
    seal=dict(schema=outcome.SCHEMA,status='PASS_ADMINISTRATIVE_FINAL_OUTCOME',fixture_only=False,
        phase=phase,cluster_manifest=cluster['binding'],administrative_receipt=bound,
        original_child=child,operations=operations,terminal_returncode=0,original_handle_returncode=0,
        descriptor=descriptor,execution_stop_sample=sample(500),cleanup=cleanup,final_sample=sample(700),
        clock_receipts=facts,successful_hot_samples_not_exported=5,resource_caps=caps,
        observed_tree_peak_rss_bytes=100,observed_encoded_bytes=10000,publication_terminal=terminal,
        errors=[],final_seal_write_excluded=True,automatic_retries=0,budget_extension=False)
    write(root,outcome.OUTCOME_PATHS[phase],seal)
    return cluster,seal,receipt


class FinalOutcomeControls(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.addCleanup(self.temp.cleanup);self.cluster,self.seal,self.receipt=fixture_seal(self.root)

    def reject(self, mutate):
        value=copy.deepcopy(self.seal);mutate(value)
        with self.assertRaises((outcome.OutcomeError,qpc.QPCContractError)):
            outcome.validate_outcome(value,'target',self.cluster)

    def verify(self):
        with patch.object(outcome,'load_cluster',return_value=self.cluster),patch.object(outcome,'verify_cluster'):
            return outcome.verify_required(('target',),self.root,FakeGuard())

    def test_valid_synthetic_structure_and_byte_join(self):
        self.assertEqual(outcome.validate_outcome(self.seal,'target',self.cluster),self.seal)
        self.assertEqual(self.verify()['target']['seal'],self.seal)

    def test_fixture_never_actual_authority(self): self.reject(lambda s:s.update(fixture_only=True))
    def test_failed_outer_never_authority(self): self.reject(lambda s:s.update(status='FAIL_ADMINISTRATIVE_FINAL_OUTCOME'))
    def test_nonzero_original_exit(self): self.reject(lambda s:s.update(terminal_returncode=2))
    def test_boolean_exit_is_not_zero(self): self.reject(lambda s:s.update(original_handle_returncode=False))
    def test_missing_birth_operation(self): self.reject(lambda s:s['operations']['original_birth_observation'].update(returned=False))
    def test_missing_attach_operation(self): self.reject(lambda s:s['operations']['attach_and_resume'].update(entered=False))
    def test_original_birth_terminal_mismatch(self): self.reject(lambda s:s['publication_terminal']['child'].update(create_time=9.0))
    def test_original_exe_terminal_mismatch(self): self.reject(lambda s:s['publication_terminal']['child'].update(exe=str(self.root/'other.exe')))
    def test_wrong_original_parent(self): self.reject(lambda s:s['original_child'].update(ppid=999))
    def test_job_residual(self): self.reject(lambda s:s['cleanup'].update(native_owned_members_after_cleanup=1))
    def test_cleanup_error(self): self.reject(lambda s:s['cleanup'].update(cleanup_errors=['error']))
    def test_cleanup_handle_unverified(self): self.reject(lambda s:s['cleanup']['original_popen_cleanup'].update(verified=False))
    def test_deadline_not_renewed(self): self.reject(lambda s:s['descriptor'].update(owner_deadline_tick=999999))
    def test_cleanup_not_extended(self): self.reject(lambda s:s['cleanup']['cleanup_descriptor'].update(cleanup_deadline_tick=999999))
    def test_missing_final_native_fact(self): self.reject(lambda s:s['clock_receipts'].pop())
    def test_native_frequency_changed(self): self.reject(lambda s:s['clock_receipts'][-1]['native_receipt']['calls'][3].update(value=2000))
    def test_native_identity_changed(self): self.reject(lambda s:s['clock_receipts'][-1]['native_receipt']['calls'][4].update(value=['f'*64,'bad']))
    def test_live_native_tuple_identity_matches_json_list(self):
        value=copy.deepcopy(self.seal)
        for row in value['clock_receipts']:
            for index in (0,4):row['native_receipt']['calls'][index]['value']=tuple(row['native_receipt']['calls'][index]['value'])
        self.assertEqual(outcome.validate_outcome(value,'target',self.cluster),value)
    def test_native_counter_changed(self): self.reject(lambda s:s['clock_receipts'][-1]['native_receipt']['calls'][5].update(value=701))
    def test_clock_row_failed(self): self.reject(lambda s:s['clock_receipts'][-1].update(status='FAILED'))
    def test_budget_widened(self): self.reject(lambda s:s['resource_caps'].update(wall_seconds=901))
    def test_rss_cap(self): self.reject(lambda s:s.update(observed_tree_peak_rss_bytes=1<<31))
    def test_export_cap(self): self.reject(lambda s:s.update(observed_encoded_bytes=1<<21))
    def test_retry_refused(self): self.reject(lambda s:s.update(automatic_retries=1))
    def test_error_refused(self): self.reject(lambda s:s.update(errors=['error']))
    def test_unknown_schema_field_refused(self): self.reject(lambda s:s.update(unknown=True))
    def test_source_subset_refused(self):
        cluster=copy.deepcopy(self.cluster);cluster['manifest']['source_bindings'].pop()
        with self.assertRaises(outcome.OutcomeError):outcome.validate_outcome(self.seal,'target',cluster)
    def test_source_reorder_refused(self):
        cluster=copy.deepcopy(self.cluster);cluster['manifest']['source_bindings'].reverse()
        with self.assertRaises(outcome.OutcomeError):outcome.validate_outcome(self.seal,'target',cluster)
    def test_residual_pass_missing_seal_refused(self):
        (self.root/outcome.OUTCOME_PATHS['target']).unlink()
        with self.assertRaises(FileNotFoundError):self.verify()
    def test_same_bytes_foreign_inode_refused(self):
        path=self.root/outcome.PUBLICATION_PATHS['target'][0];raw=path.read_bytes()
        path.rename(path.with_suffix('.owned'));path.write_bytes(raw)
        with self.assertRaises(outcome.OutcomeError):self.verify()
    def test_primary_receipt_mutation_refused(self):
        path=self.root/outcome.RECEIPT_PATHS['target'];path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaises(outcome.OutcomeError):self.verify()
    def test_primary_capture_disagrees_refused(self):
        changed=copy.deepcopy(self.receipt);changed['original_child']['create_time']=99.0
        self.seal['administrative_receipt']=write(self.root,outcome.RECEIPT_PATHS['target'],changed)
        write(self.root,outcome.OUTCOME_PATHS['target'],self.seal)
        with self.assertRaises(outcome.OutcomeError):self.verify()
    def test_duplicate_final_json_key_refused(self):
        path=self.root/outcome.OUTCOME_PATHS['target'];path.write_bytes(b'{"schema":1,"schema":2}')
        with self.assertRaises(outcome.OutcomeError):self.verify()
    def test_original_baseexception_preserved(self):
        original=KeyboardInterrupt('original')
        class Interrupted:
            def guarded_action(self,*args):raise original
        with self.assertRaises(KeyboardInterrupt) as raised:outcome._read(outcome.OUTCOME_PATHS['target'],self.root,Interrupted())
        self.assertIs(raised.exception,original)
    def test_capture_created_rejects_foreign_original(self):
        path=self.root/outcome.PUBLICATION_PATHS['target'][0];info=path.stat();path.rename(path.with_suffix('.owned'))
        path.write_bytes(b'{}')
        with self.assertRaises(outcome.OutcomeError):outcome.capture_created(path,(info.st_dev,info.st_ino),self.root,FakeGuard())
    def test_cluster_real_source_drift_refused(self):
        cluster=fixture_cluster()
        for item in cluster['manifest']['source_bindings']:
            path=self.root/item['path'];path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'' if item['bytes']==0 else b'x')
        cluster['binding']=write(self.root,outcome.CLUSTER_PATH,cluster['manifest'])
        outcome.verify_cluster(cluster,self.root,FakeGuard())
        (self.root/outcome.SOURCE_PATHS[0]).write_bytes(b'y')
        with self.assertRaises(outcome.OutcomeError):outcome.verify_cluster(cluster,self.root,FakeGuard())
    def test_nested_worker_cannot_replace_original_owner(self):
        record=dict(fixture_only=False,identity=dict(host_id='1'*64,boot_id=self.seal['descriptor']['boot_id']),
            supervisor=dict(owner=dict(pid=999,create_time=2.0)))
        with self.assertRaises(outcome.OutcomeError):outcome.match_record('target',record,
            dict(binding=dict(path=outcome.OUTCOME_PATHS['target'],bytes=1,sha256='a'*64),seal=self.seal))


if __name__ == '__main__':unittest.main()
