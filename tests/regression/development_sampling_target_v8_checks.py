"""E182 v7 fake target controls of production v6; no native/GPU launch."""
import builtins
import copy
import io
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from assets import probe_development_sampling_target_v7 as target
from assets import development_sampling_qpc_contract_v1 as qpc


def descriptor():
    return dict(schema=qpc.SCHEMA,backend=qpc.BACKEND,host_id='a'*64,
        boot_id='01234567-0123-4123-8123-0123456789ab',frequency_hz=1000,
        owner_nonce='a'*32,owner_pid=101,owner_create_time=900.,owner_start_tick=1000,
        owner_deadline_tick=61000,wall_seconds=60)


class Controls(unittest.TestCase):
    def test_physical_nvidia_selection_is_exact_uuid(self):
        raw=('0, GPU-01234567-0123-4123-8123-0123456789ab, cardA, driverA\n'
            '1, GPU-11234567-0123-4123-8123-0123456789ab, cardB, driverB\n')
        self.assertEqual(target.parse_nvidia_rows(raw,1)['name'],'cardB')
        self.assertEqual(target.parse_nvidia_rows(raw,1)['uuid'],'GPU-11234567-0123-4123-8123-0123456789ab')

    def test_nvidia_missing_duplicate_wrong_uuid_or_bool_index_reject(self):
        good='0, GPU-01234567-0123-4123-8123-0123456789ab, card, driver\n'
        for raw,index in [(good,1),(good+good,0),(good.replace('GPU-','GPU-short-'),0),(good,True)]:
            with self.assertRaises(target.gate.AdmissionError): target.parse_nvidia_rows(raw,index)

    def test_query_timeout_only_derived_api_request_original_stop_after_query(self):
        calls=[]; imported=[]
        def check():
            calls.append(1)
            if len(calls)>=3: raise target.gate.AdmissionError('ORIGINAL DEADLINE EXHAUSTED')
            return .125
        actual_import=builtins.__import__
        def importer(name,*args,**kwargs):
            if name=='torch': imported.append(name); raise AssertionError('LATE TORCH IMPORT')
            return actual_import(name,*args,**kwargs)
        with mock.patch.dict(sys.modules,{}),mock.patch.object(subprocess,'run',return_value=SimpleNamespace(stdout='',stderr='')) as run,\
            mock.patch.object(builtins,'__import__',side_effect=importer),self.assertRaises(target.gate.AdmissionError):
            target.query_device({'physical_device_index':0},check=check,current_identity=lambda:('a'*64,descriptor()['boot_id']))
        self.assertEqual(run.call_count,1); self.assertEqual(run.call_args.kwargs['timeout'],.125)
        self.assertFalse(imported)

    def test_no_query_when_original_guard_rejects(self):
        with mock.patch.object(subprocess,'run') as run,self.assertRaises(KeyboardInterrupt):
            target.query_device({},check=lambda:(_ for _ in ()).throw(KeyboardInterrupt()),current_identity=lambda:None)
        run.assert_not_called()

    def worker_fixture(self):
        desc=descriptor(); owner=dict(pid=101,create_time=900.); worker=dict(pid=303,create_time=1001.)
        observations=dict(actual_device_query=True,model_calls=0,checkpoint_read=False,archive_read=False)
        value=dict(schema=target.WORKER_SCHEMA,status='CURRENT_DEVICE_QUERIED_PARENT_CLEANUP_PENDING',fixture_only=False,
            nonce='a'*32,owner=owner,worker=worker,clock_descriptor=desc,dispatch_binding={},context_nonce='b'*32,
            identity={'session_id':'session'},observations=observations)
        return value,dict(context_nonce='b'*32,context={},session_id='session'),dict(nonce='a'*32,
            supervisor=dict(owner=owner,worker=worker,clock_descriptor=desc))

    def test_target_worker_custody_original_descriptor_join(self):
        value,dispatch,capture=self.worker_fixture()
        with mock.patch.object(target.gate,'identity_shape'): target.validate_worker_capture(value,dispatch,capture)
        for key,changed in [('nonce','c'*32),('context_nonce','c'*32),('worker',dict(pid=202,create_time=1001.)),
            ('clock_descriptor',dict(descriptor(),owner_start_tick=1001,owner_deadline_tick=61001)),('fixture_only',True)]:
            bad=copy.deepcopy(value); bad[key]=changed
            with mock.patch.object(target.gate,'identity_shape'),self.assertRaises((ValueError,target.gate.AdmissionError)):
                target.validate_worker_capture(bad,dispatch,capture)

    def test_target_worker_legacy_or_extra_clock_field_reject(self):
        value,dispatch,capture=self.worker_fixture()
        for change in ('legacy','extra'):
            bad=copy.deepcopy(value)
            if change=='legacy': bad.pop('clock_descriptor'); bad['started_monotonic']=100.
            else: bad['clock_descriptor']['started_monotonic']=100.
            with mock.patch.object(target.gate,'identity_shape'),self.assertRaises((ValueError,target.gate.AdmissionError)):
                target.validate_worker_capture(bad,dispatch,capture)

    def test_target_worker_no_model_checkpoint_archive_and_typed_counts(self):
        value,dispatch,capture=self.worker_fixture()
        for key,changed in [('model_calls',True),('model_calls',1),('checkpoint_read',True),('archive_read',True)]:
            bad=copy.deepcopy(value); bad['observations'][key]=changed
            with mock.patch.object(target.gate,'identity_shape'),self.assertRaises(target.gate.AdmissionError):
                target.validate_worker_capture(bad,dispatch,capture)

    def publication(self, base, check):
        proofdir=target.gate.confined(target.gate.PROOF_ROOT,base); proofdir.mkdir(parents=True)
        record=dict(fixture_only=True); capture=dict(nonce='a'*32,supervisor={'aggregate_encoded_bytes':0})
        return target._publish_target(record,dict(fixture_only=True),capture,final_check=check,root=base)

    def test_parent_target_exclusive_bound_raw_and_proof(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_target_v7_') as directory:
            base=Path(directory); result=self.publication(base,lambda:None)
            self.assertEqual(result['path'],target.gate.PROOF_PATHS['target'])
            value=target.gate.strict_json(target.gate.confined(result['path'],base))
            target.gate.verify_binding(value['raw_capture'],base)

    def test_target_original_publication_custody_bound(self):
        class FakeGuard:
            def guarded_action(self,label,action):return action()
            def check(self,*args):return 0
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);proofdir=target.gate.confined(target.gate.PROOF_ROOT,base);proofdir.mkdir(parents=True)
            custody=[];capture=dict(nonce='a'*32,supervisor={'aggregate_encoded_bytes':0})
            target._publish_target({'fixture_only':True},{'fixture_only':True},capture,
                final_check=lambda:None,root=base,guard=FakeGuard(),publication_custody=custody)
            self.assertEqual([entry['binding']['path'] for entry in custody],
                [target.gate.PROOF_PATHS['target'],target.gate.PROOF_ROOT+'/target_capture.json'])
            for entry in custody:
                info=(base/entry['binding']['path']).stat()
                self.assertEqual(entry['inode'],dict(st_dev=info.st_dev,st_ino=info.st_ino))

    def test_target_postwrite_stop_retains_rejected_raw(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_target_v7_') as directory:
            base=Path(directory); calls=[]
            def check():
                calls.append(1)
                if len(calls)==2: raise KeyboardInterrupt('SYNTHETIC STOP')
            with self.assertRaises(KeyboardInterrupt): self.publication(base,check)
            proofdir=target.gate.confined(target.gate.PROOF_ROOT,base)
            self.assertFalse((proofdir/'target_capture.json').exists()); self.assertFalse((proofdir/'target.json').exists())
            self.assertEqual(len(list(proofdir.glob('*.rejected.*'))),1)

    def test_target_existing_canonical_never_overwritten(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_target_v7_') as directory:
            base=Path(directory); proofdir=target.gate.confined(target.gate.PROOF_ROOT,base); proofdir.mkdir(parents=True)
            proof=target.gate.confined(target.gate.PROOF_PATHS['target'],base); proof.write_text('previous',encoding='utf8')
            capture=dict(nonce='a'*32,supervisor={'aggregate_encoded_bytes':0})
            with self.assertRaises(target.gate.AdmissionError): target._publish_target({}, {}, capture,final_check=lambda:None,root=base)
            self.assertEqual(proof.read_text(),'previous'); self.assertFalse(list(proofdir.glob('*.rejected.*')))

    def test_target_replaced_inode_not_moved_by_failure_cleanup(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_target_v7_') as directory:
            base=Path(directory); calls=[]; foreign=base/'foreign.json'; foreign.write_text('foreign',encoding='utf8')
            before=foreign.stat(); foreign_identity=(before.st_dev,before.st_ino)
            raw=target.gate.confined(target.gate.PROOF_ROOT+'/target_capture.json',base)
            original=KeyboardInterrupt('SYNTHETIC REPLACEMENT'); owned_identity=[]
            def check():
                calls.append(1)
                # Raw writing has ended and its Windows handle is closed;
                # the fifth callback precedes the first proof-file open.
                if len(calls)==5:
                    owned=raw.stat()
                    self.assertNotEqual((owned.st_dev,owned.st_ino),foreign_identity)
                    owned_identity.append((owned.st_dev,owned.st_ino))
                    os.replace(foreign,raw); raise original
            with self.assertRaises(KeyboardInterrupt) as caught: self.publication(base,check)
            self.assertIs(caught.exception,original)
            errors=original.owned_publication_revocation_errors
            self.assertEqual(len(errors),1)
            self.assertEqual(errors[0]['failure_facts']['failure_type'],'AdmissionError')
            self.assertIn('Never move a replaced/unowned publication',errors[0]['failure_facts']['message'])
            receipt=original.owned_publication_revocation_receipt
            self.assertEqual(receipt['errors'],errors); self.assertEqual(receipt['revoked'],[])
            self.assertEqual(receipt['failure_facts']['failure_type'],'AdmissionError')
            self.assertEqual(receipt['skipped_foreign'],[dict(path=str(raw),reason='REPLACED_INODE',
                owned_identity=dict(device=owned_identity[0][0],inode=owned_identity[0][1]),
                observed_identity=dict(device=foreign_identity[0],inode=foreign_identity[1]))])
            self.assertEqual(len(calls),5)
            after=raw.stat(); self.assertEqual((after.st_dev,after.st_ino),foreign_identity)
            self.assertEqual(raw.read_text(),'foreign'); self.assertFalse(list(raw.parent.glob('*.rejected.*')))
            self.assertFalse(foreign.exists())
            self.assertFalse(target.gate.confined(target.gate.PROOF_PATHS['target'],base).exists())

    def test_target_default_has_no_runtime_native_or_metadata_read(self):
        original=builtins.__import__
        def importer(name,*args,**kwargs):
            if name.split('.')[0] in ('torch','numpy','psutil','ctypes'):
                raise AssertionError('RUNTIME IMPORT: '+name)
            return original(name,*args,**kwargs)
        with mock.patch.object(builtins,'__import__',side_effect=importer),mock.patch.object(Path,'open',side_effect=AssertionError('FILE IO')),\
            mock.patch.object(sys,'stdout',io.StringIO()) as output:
            result=target.main([])
        self.assertEqual(result,0); value=json.loads(output.getvalue())
        self.assertEqual(value['process_launches'],0); self.assertEqual(value['model_calls'],0); self.assertFalse(value['output_written'])

    def test_target_native_failure_facts_retained_without_admission(self):
        failure=KeyboardInterrupt('SYNTHETIC NATIVE INTERRUPTION')
        failure.owned_clock_native_receipt={'status':'NATIVE_SAMPLE_FAILED_OR_INTERRUPTED','calls':[{'api':'counter_after_validation','status':'ENTERED'}]}
        failure.owned_clock_receipt={'descriptor':descriptor(),'events':[{'operation':'ACTION','label':'write','status':'RETURNED','failure_type':'KeyboardInterrupt'}]}
        with mock.patch.object(sys,'stderr',io.StringIO()) as stream: target.emit_failed_target_fact(failure)
        value=json.loads(stream.getvalue()); self.assertEqual(value['native_clock_failure'],failure.owned_clock_native_receipt)
        self.assertEqual(value['entered_action_facts'][0]['status'],'RETURNED'); self.assertEqual(value['model_calls'],0)
        self.assertEqual(value['status'],'INTERRUPTED_NOT_ADMITTED')

    def test_target_worker_cancel_emits_failure_and_retains_original_type(self):
        failure=KeyboardInterrupt('SYNTHETIC CANCEL')
        with mock.patch.object(target,'_worker',side_effect=failure),mock.patch.object(target,'emit_failed_target_fact') as emit,\
            self.assertRaises(KeyboardInterrupt) as caught: target.worker()
        self.assertIs(caught.exception,failure); emit.assert_called_once_with(failure)

    def test_target_cuda_setup_return_after_deadline_blocks_next_query(self):
        tick=[1100]; desc=descriptor(); clock=qpc.clock_module()
        def sample(): return {key:desc[key] for key in ('backend','host_id','boot_id','frequency_hz')}|{'tick':tick[0]}
        guard=clock.Guard(desc,sample_reader=sample,owned_stop_reader=lambda:False)
        def check(): return (desc['owner_deadline_tick']-guard.check('target_deadline'))/desc['frequency_hz']
        def available(): tick[0]=desc['owner_deadline_tick']; return True
        count=mock.Mock(return_value=1); fake=SimpleNamespace(cuda=SimpleNamespace(is_available=available,device_count=count))
        raw='0, GPU-01234567-0123-4123-8123-0123456789ab, card, driver\n'
        with mock.patch.object(subprocess,'run',return_value=SimpleNamespace(stdout=raw,stderr='')),\
            mock.patch.object(importlib,'import_module',return_value=fake),mock.patch.dict(os.environ,{}),\
            self.assertRaises(ValueError) as caught:
            target.query_device({'physical_device_index':0},check=check,current_identity=lambda:('a'*64,desc['boot_id']),
                action=guard.guarded_action)
        count.assert_not_called()
        self.assertTrue(any(row.get('label')=='target_cuda_availability' and row['status']=='RETURNED'
            for row in caught.exception.owned_clock_receipt['events']))


if __name__=='__main__': unittest.main(verbosity=2)
