"""Only new ownership/provenance/telemetry seams; no torch import or model call."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
from assets import c010_antithetic_provenance_v1 as P
from assets import c010_antithetic_resources_v1 as R
from assets import c010_antithetic_supervisor_v1 as S
from assets import c010_antithetic_owned_worker_v1 as W
from assets import c010_antithetic_observer_v1 as O


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_role_identity_contract_and_root_are_current(self):
        actual=dict(owner_pid=1,owner_create_time=1.,worker_pid=2,worker_create_time=2.,owner_alive=True,parent_pid=1)
        grant=dict(schema='c010_antithetic_role_v1',scope='ZERO_UPDATE_OBSERVATION_ONLY',nonce='a'*64,
            contract_sha256='b'*64,output_root=str(self.root),**{k:actual[k] for k in
            ('owner_pid','owner_create_time','worker_pid','worker_create_time')})
        guard=P.RoleGuard(grant,'b'*64,self.root,identity=lambda:actual)
        self.assertEqual(guard()['role_scope'],'ZERO_UPDATE_OBSERVATION_ONLY')
        for field,value in [('worker_create_time',99.),('owner_pid',4),('contract_sha256','c'*64),
                            ('output_root',str(self.root/'other')),('scope','TRAINING'),('nonce','short')]:
            changed=copy.deepcopy(grant);changed[field]=value
            with self.subTest(field=field),self.assertRaises(O.ObservationStop):
                P.RoleGuard(changed,'b'*64,self.root,identity=lambda:actual)()

    def test_registered_launcher_chain_is_exact_and_cannot_substitute_pid(self):
        ancestry=[dict(pid=7,create_time=7.),dict(pid=1,create_time=1.)]
        actual=dict(owner_pid=1,owner_create_time=1.,worker_pid=2,worker_create_time=2.,
                    owner_alive=True,parent_pid=7,ancestry=copy.deepcopy(ancestry))
        grant=dict(schema='c010_antithetic_role_v1',scope='ZERO_UPDATE_OBSERVATION_ONLY',nonce='a'*64,
            contract_sha256='b'*64,output_root=str(self.root),ancestry=ancestry,
            **{k:actual[k] for k in ('owner_pid','owner_create_time','worker_pid','worker_create_time')})
        guard=P.RoleGuard(grant,'b'*64,self.root,identity=lambda:actual)
        self.assertEqual(guard()['worker_pid'],2)
        actual['ancestry'][0]['create_time']=8.
        with self.assertRaises(O.ObservationStop):guard()
        actual['ancestry']=copy.deepcopy(ancestry);actual['worker_pid']=7
        with self.assertRaises(O.ObservationStop):guard()

    def test_bank_content_and_fields_verified_without_pickle(self):
        file=self.root/'bank.npz'
        data=dict(motion=np.zeros((17,34,192),np.float32),aud_feat=np.zeros((17,34,2),np.float32),
            pretrain_aud_feat=np.zeros((17,34,3),np.float32),id=np.zeros((17,),np.int64),
            sem=np.zeros((17,34),np.float32),indices=np.arange(664,681))
        np.savez(file,**data)
        binding=dict(path=str(file),bytes=file.stat().st_size,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        reader=P.BoundPayloads({'training_bank':binding},lambda:None)
        batch=reader.read_bank(np)
        self.assertEqual(batch['motion'].shape,(16,34,192))
        self.assertEqual(batch['indices'].tolist(),list(range(664,680)))
        self.assertIn('training_bank',reader.verified)
        with file.open('ab') as f:f.write(b'x')
        with self.assertRaises(O.ObservationStop):reader.read_bank(np)

    def test_role_denied_before_payload_access_and_midread_mutation(self):
        def deny():raise PermissionError('current role denied')
        reader=P.BoundPayloads({'parent':{'path':str(self.root/'absent.tar')}},deny)
        with self.assertRaisesRegex(PermissionError,'current role'):
            with reader.open('parent'):pass
        file=self.root/'small.bin';file.write_bytes(b'abc')
        binding=dict(path=str(file),bytes=3,sha256=hashlib.sha256(b'abc').hexdigest())
        reader=P.BoundPayloads({'parent':binding},lambda:None)
        with self.assertRaises(O.ObservationStop):
            with reader.open('parent') as f:
                self.assertEqual(f.read(),b'abc')
                file.write_bytes(b'xyz')
        self.assertNotIn('parent',reader.verified)

    def fake_parent(self):
        # Plain objects only; class origins point to three temporary synthetic source files.
        modules=[]
        def obj(label,relative):
            module='c010_owned_fixture_'+label
            path=self.root/(label+'.py');path.write_text('# synthetic '+label)
            sys.modules[module]=types.SimpleNamespace(__file__=str(path));modules.append(module)
            return type(label,(),{'__module__':module})(),(relative,path)
        model,mp=obj('Model','models/transformer.py')
        trainer,tp=obj('Trainer','trainers/ddpm_beat_trainer.py')
        diffusion,fp=obj('Flow','models/flow_matching.py')
        for module in modules:self.addCleanup(sys.modules.pop,module,None)
        param=types.SimpleNamespace(shape=(2,),dtype='fp32',requires_grad=True,grad=None)
        model.state_dict=lambda:{'weight':[1.,2.]}
        model.named_parameters=lambda:[('p',param)]
        model.named_modules=lambda:[('',types.SimpleNamespace(training=True))]
        state={'state':{0:{'step':1510,'m':[1.,2.],'v':[3.,4.]}}}
        group=dict(params=[param],lr=2e-5,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False)
        optimizer=types.SimpleNamespace(state_dict=lambda:state,param_groups=[group])
        trainer.encoder=model;trainer.diffusion=diffusion;trainer.opt_encoder=optimizer
        trainer.opt=types.SimpleNamespace(flow_matching=True,c010_backward_terms=O.TERMS,c010_auxiliary_bundle_arm='A_nine')
        trainer.axis_angle_mean=np.array([0.]);trainer.axis_angle_std=np.array([.1])
        torch=types.SimpleNamespace(float32='fp32',as_tensor=lambda x,**k:np.asarray(x),equal=np.array_equal)
        backend=types.SimpleNamespace(trainer=trainer,torch=torch,np=np,device='cpu',nested_hash=O.digest,
            dataset=types.SimpleNamespace(mean_pose_axis_angle=np.array([0.]),std_pose_axis_angle=np.array([.1])))
        paths=dict([mp,tp,fp])
        payloads={label:{'path':label,'sha256':'a'*64,'bytes':1} for label in
                  ('parent','training_bank','axis_mean','axis_std')}
        refs=dict(config={'flow_matching':True},payloads=payloads,
            archived_source_hashes={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in paths.items()},
            expected=dict(model=O.digest(model.state_dict()),adam_state=O.digest(state['state']),
                trainable_layout=O.digest([('p',[2],'fp32')])))
        reader=types.SimpleNamespace(verified=copy.deepcopy(payloads))
        batch={'verified_synthetic_rows':16}
        auth=P.ParentAuthenticator(backend,refs,reader,paths,batch,O.digest(batch),lambda:None)
        return auth,backend,reader,state

    def test_actual_state_checks_reject_stale_model_moments_options_and_input(self):
        auth,b,reader,state=self.fake_parent()
        self.assertEqual(auth()['Adam_step'],1510)
        b.trainer.encoder.state_dict=lambda:{'weight':[2.,2.]}
        with self.assertRaisesRegex(O.ObservationStop,'model mismatch'):auth()
        b.trainer.encoder.state_dict=lambda:{'weight':[1.,2.]}
        state['state'][0]['m'][0]=99
        with self.assertRaisesRegex(O.ObservationStop,'moments mismatch'):auth()
        state['state'][0]['m'][0]=1.
        b.trainer.opt.flow_matching=False
        with self.assertRaisesRegex(O.ObservationStop,'scientific option'):auth()
        b.trainer.opt.flow_matching=True
        auth.batch['verified_synthetic_rows']=15
        with self.assertRaisesRegex(O.ObservationStop,'batch differs'):auth()

    def test_parent_receipt_cannot_replace_verified_payloads_or_class_origin(self):
        auth,b,reader,state=self.fake_parent()
        reader.verified.pop('parent')
        with self.assertRaisesRegex(O.ObservationStop,'content checks'):auth()
        reader.verified['parent']=auth.refs['payloads']['parent']
        type(b.trainer.encoder).__module__='types'
        with self.assertRaises(O.ObservationStop):auth()


class ResourceAndBindingTests(unittest.TestCase):
    def test_supervisor_keeps_pre_registration_identities_in_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'worker_stdout.txt').write_bytes(b'')
            grant=dict(worker_pid=2,worker_create_time=2.,launcher_create_time=1.,nonce='a'*64,contract_sha256='b'*64)
            S.save(root/'hello_v1.json',{k:grant[k] for k in ('worker_pid','worker_create_time','nonce','contract_sha256')})
            S.save(root/'worker_completion_v1.json',dict(status='SYNTHETIC_CONTROL_COMPLETE',nonce='a'*64,
                contract_sha256='b'*64,research_model_calls=0,VJPs=0,updates=0))
            known={99:99.}
            def observe(child,registry,**kwargs):
                self.assertIs(registry,known)
                self.assertEqual(registry[99],99.)
                return 1
            def exits(registry):
                return dict(all_recorded_owned_identities_exited=True,recorded_identities=len(registry),rows=[])
            controls=dict(observe_tree=observe,stop_known=lambda registry,deadline:self.assertIn(99,registry),
                          _owned_exit_observation=exits)
            child=types.SimpleNamespace(pid=1,poll=lambda:0,wait=lambda **kwargs:0)
            result=S._supervise(child,root,grant,controls,total_seconds=8,active_seconds=1,
                cleanup_seconds=2,startup_seconds=3,registered=known)
            self.assertEqual(result['status'],'PASS_SYNTHETIC_CONTROL_ONLY')
            self.assertEqual(set(known),{1,2,99})

    def test_os_telemetry_uses_only_injected_GPU_probe_and_accounts_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'metadata.json').write_text('{}')
            called=[]
            metrics=R.ReadonlyResources(root,gpu_free_reader=lambda:(called.append(True) or 11 << 30))()
            self.assertEqual(called,[True])
            self.assertEqual(metrics['output_bytes'],2)
            self.assertGreater(metrics['host_RSS_bytes'],0)
            self.assertGreater(metrics['host_available_bytes'],0)
            self.assertEqual(metrics['cuda_allocated_bytes'],0)
            self.assertNotIn('torch',sys.modules)

    def test_json_quota_and_device_ambiguity_fail_closed(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'too_big.json'
            with path.open('wb') as f:f.truncate((1 << 20)+1)
            with self.assertRaises(O.ObservationStop):R.output_usage(temp)
        with patch.object(R.subprocess,'run',return_value=types.SimpleNamespace(stdout='10240\n10240\n')):
            with self.assertRaises(O.ObservationStop):R.nvidia_free_bytes()

    def test_new_owned_body_changes_only_named_seams_without_execution(self):
        func=W.compile_owned_body(lambda:{'role_scope':'ZERO_UPDATE_OBSERVATION_ONLY'})
        self.assertTrue(callable(func))
        self.assertNotIn('torch',sys.modules)
        self.assertIn('ACTUAL_PARENT_AND_EXPOSED_BANK_AUTHENTICATED',W.validate_real_handoff.__code__.co_consts)

    def test_public_owner_and_restorer_reject_before_IO_or_factory(self):
        for entry in (S.owner_main,S.child_main,W.child_main):
            with self.assertRaisesRegex(RuntimeError,'DISABLED'):entry(factory=lambda:1/0)
        self.assertNotIn('torch',sys.modules)


if __name__=='__main__':unittest.main()
