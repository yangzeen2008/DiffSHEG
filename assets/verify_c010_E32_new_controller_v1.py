"""Only NEW E32 accounting, replay barriers and Adam artifact-reader checks.

Integer fixtures never run fields/AD. One CPU-only artificial tensor Adam chain
checks the new readback equations; it is explicitly not real model training.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import copy
import json
import os
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_e32_runtime_v1 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require

P=None
TEST_OUT=None


class FakePorts:
    origin='synthetic_fixture'
    def __init__(self,mode=None):self.mode=mode;self.closed=None;self.cleanup_calls=0;self.steps=[]
    def begin(self,ledger):self.ledger=ledger
    def snapshot(self,step):
        return dict(step=step,Adam_empty=step==0,head_sha256=P['initial_head_sha256'] if step==0 else 'synthetic_only_'+str(step))
    def replay_E8(self,s):return self.mode!='wrong_E8'
    def pair(self,t,ledger):
        self.steps.append(t['step'])
        for _ in range(3200):ledger.field()
        if t['kind']=='endpoint_update':
            ledger.before_AD()
            if self.mode=='AD_did_not_return':raise RuntimeError('Artificial AD boundary failure')
            for _ in range(1600):ledger.field()
            ledger.after_AD()
        return dict(attraction=.2,repulsion=.1,full_ES=.1),object()
    def update(self,g,updated):
        if self.mode=='step_did_not_return':raise RuntimeError('Artificial unknown optimizer return')
        updated()
        if self.mode=='failure_after_step':raise RuntimeError('Artificial failure after actual step callback')
        return .1
    def original_monitor(self,t):
        for _ in range(8):self.ledger.field()
        return dict(final_loss=1.),None
    def parents_unchanged(self):return True
    def close(self,state):self.closed=copy.deepcopy(state);self.cleanup_calls+=1


class NewController(unittest.TestCase):
    def test_complete_new_schedule(self):
        f=FakePorts();w=C.drive(P,f,lambda:None)
        self.assertEqual((w['fields'],w['AD_completed'],w['updates'],len(w['snapshots']),len(w['monitors'])),(166432,32,32,33,8))
        self.assertEqual(w['status'],'SYNTHETIC_TEST_ONLY');self.assertEqual(w['actual_updates'],0)
        self.assertEqual(f.cleanup_calls,1)
    def test_E8_mismatch_prevents_step9(self):
        f=FakePorts('wrong_E8')
        with self.assertRaises(ValueError):C.drive(P,f,lambda:None)
        self.assertEqual(f.closed['updates'],8);self.assertNotIn(9,f.steps);self.assertEqual(f.cleanup_calls,1)
    def test_unknown_AD_is_not_completed(self):
        f=FakePorts('AD_did_not_return')
        with self.assertRaises(RuntimeError):C.drive(P,f,lambda:None)
        self.assertEqual((f.closed['AD_attempts'],f.closed['AD_completed'],f.closed['possible_AD_completed_upper'],f.closed['updates']),(1,0,1,0))
    def test_unknown_step_is_not_completed(self):
        f=FakePorts('step_did_not_return')
        with self.assertRaises(RuntimeError):C.drive(P,f,lambda:None)
        self.assertEqual((f.closed['updates'],f.closed['possible_updates_upper'],f.closed['pending_update']),(0,1,1))
    def test_returned_step_count_survives_later_error(self):
        f=FakePorts('failure_after_step')
        with self.assertRaises(RuntimeError):C.drive(P,f,lambda:None)
        self.assertEqual((f.closed['updates'],f.closed['pending_update'],f.closed['possible_updates_upper']),(1,None,1))
    def test_field_and_order_limits(self):
        l=C.Ledger(lambda:None,lambda row:None)
        with self.assertRaises(ValueError):l.field()
        l.begin(C.tasks()[0])
        with self.assertRaises(ValueError):l.field()
        l.finish()
        with self.assertRaises(ValueError):l.begin(C.tasks()[3])
    def test_AD_before_both_draws_rejected(self):
        l=C.Ledger(lambda:None,lambda row:None);l.begin(C.tasks()[0]);l.finish();l.begin(C.tasks()[1])
        with self.assertRaises(ValueError):l.before_AD()
        self.assertEqual(l.AD_attempts,0)
    def test_default_refusal_precedes_scope_IO(self):
        self.assertNotIn('torch',sys.modules)
        with self.assertRaisesRegex(ValueError,'disabled before'):C.admit(P,{'path':'missing_scope_never_read'})
        self.assertNotIn('torch',sys.modules)

    def test_new_label_boundary_lookup_and_single_use(self):
        from utils.c010_e32_real_ports_v1 import endpoint_labels
        row=P['data']['train'][0];t=C.tasks()[1];l=SimpleNamespace(active=t,within=3199);calls=[]
        inputs=SimpleNamespace(_label=lambda r,i:calls.append(i) or {'synthetic':True})
        load=endpoint_labels(inputs,row,t,l,lambda e:None)
        with self.assertRaises(ValueError):load()
        self.assertEqual(calls,[]);l.within=3200;load()
        self.assertEqual(calls[0]['seed'],row['noise_seed'])
        self.assertNotEqual(calls[0]['seed'],t['seeds'][0])
        with self.assertRaises(ValueError):load()

    def test_native_exit_journal_interval_and_partial_tail(self):
        with tempfile.TemporaryDirectory(prefix='e32_journal_',dir=TEST_OUT) as d:
            self.assertTrue(Path(d).resolve().is_relative_to(TEST_OUT.resolve()))
            p=Path(d)/'progress.jsonl'
            rows=[dict(event='field',total=1),dict(event='AD_begin',step=1),dict(event='AD_return',step=1),dict(event='update_begin',step=1)]
            p.write_bytes(('\n'.join(json.dumps(x) for x in rows)+'\n'+ '{"event":').encode())
            r=C.journal_accounting(p)
            self.assertEqual((r['updates_lower'],r['updates_upper'],r['AD_completed_lower'],r['AD_completed_upper']),(0,1,1,1))
            self.assertTrue(r['truncated_final_line'])


def numeric_reader_test(out,p):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import torch
    from utils.c010_e32_real_ports_v1 import RealPorts,audit_saved
    require(not torch.cuda.is_initialized(),'CPU-only new numerical fixture')
    with tempfile.TemporaryDirectory(prefix='new_E32_numeric_',dir=out) as directory:
        root=Path(directory).resolve();require(root.is_relative_to(out.resolve()),'Fixture cleanup contained in test workspace')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(321032)
            head=torch.nn.Module();head.add_module('layers',torch.nn.Sequential(torch.nn.Linear(512,64),torch.nn.SiLU(),torch.nn.Linear(64,24)))
        # No parent or head forward, backward or autograd call exists here.
        o=p['optimizer'];optimizer=torch.optim.Adam(head.parameters(),lr=o['learning_rate'],betas=tuple(o['betas']),eps=o['eps'],weight_decay=0,foreach=False)
        shim=SimpleNamespace(torch=torch,e=SimpleNamespace(residual=head,_unchanged_parents=lambda:None),optimizer=optimizer,p=p,root=root,check=lambda:None)
        snaps=[RealPorts.snapshot(shim,0)];traces=[]
        for step in range(1,33):
            grads=[torch.sin(torch.arange(q.numel(),dtype=torch.float32).reshape(q.shape)*.003+step*.17+i)*.01 for i,q in enumerate(head.parameters())]
            filename=root/('gradient_step_'+str(step)+'.pt')
            with filename.open('xb') as stream:torch.save(dict(step=step,gradients=grads),stream)
            traces.append(dict(step=step,binding=file_binding(filename)))
            grad=dict(gradients=grads,gradient_L2=float(torch.sqrt(sum(torch.sum(g*g) for g in grads))))
            RealPorts.update(shim,grad,lambda:None);snaps.append(RealPorts.snapshot(shim,step))
        pp=dict(p,initial_head_sha256=snaps[0]['head_sha256'])
        w=dict(origin='synthetic_fixture',failure=None,fields=166432,AD_attempts=32,AD_completed=32,updates=32,pending_AD=None,pending_update=None,snapshots=snaps,gradient_traces=traces,ES_label_payload_reads=36)
        bounded_json(root/'E8_replay_v1.json',dict(status='EXACT_E8_HEAD_REPLAY_PASS',old_binding=pp['E8_binding'],new_snapshot=snaps[8],fixture_only=True))
        r=audit_saved(pp,root,w,lambda:None)
        require(r['status']=='SYNTHETIC_ADAM_READBACK_TEST_ONLY' and r['independent_block_steps']==128,'New numerical audit marked synthetic')
        bad=copy.deepcopy(w);bad['snapshots'][5]['head_sha256']='corrupt'
        try:audit_saved(pp,root,bad,lambda:None)
        except ValueError:pass
        else:raise AssertionError('Changed snapshot digest accepted')
        bad=copy.deepcopy(w);bad['gradient_traces']=bad['gradient_traces'][:-1]
        try:audit_saved(pp,root,bad,lambda:None)
        except ValueError:pass
        else:raise AssertionError('Missing E32 gradient trace accepted')
        require(not torch.cuda.is_initialized(),'No CUDA initialization in numerical fixture')
        return dict(status='NEW_CPU_ADAM_READER_AND_TWO_CORRUPTION_CASES_PASS',synthetic_tensor_updates=32,synthetic_optimizer_instances=1,
            real_model_calls=0,AD=0,maximum_relative_error=r['maximum_relative_error'])


def main():
    global P,TEST_OUT
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);TEST_OUT=a.out;started=time.monotonic();P=C.build(a.out/'never_enabled_protocol.json')
    with (a.out/'test_report.txt').open('x',encoding='utf8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NewController))
    require(result.wasSuccessful(),'New E32 controller checks failed;report retained')
    numeric=numeric_reader_test(a.out,P)
    r=dict(status='NEW_E32_CONTROLLER_AND_CPU_ARTIFACT_READER_PASS_NOT_GPU_ACCEPTANCE',controller_tests=result.testsRun,
        numeric=numeric,CPU_seconds=time.monotonic()-started,actual_parent_fields=0,actual_model_training_updates=0,actual_AD=0,
        old_interface_suites_rerun=0,real_checkpoint_or_label_payload_reads=0,CUDA_initialized=False,
        bindings=[file_binding(ROOT/f) for f in C.FILES]+[file_binding(__file__)],queued_actions=[])
    bounded_json(a.out/'CPU_result_v1.json',r);print(json.dumps(r))


if __name__=='__main__':main()
