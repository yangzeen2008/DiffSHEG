"""Only new activation/claim/registration seams. No process/model factory runs."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from assets import c010_antithetic_one_shot_bridge_v1 as B


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def package(paths):
    refs={'synthetic_provenance_only':True}
    paths.prep.mkdir()
    save(paths.prep/'provenance_v1.json',refs)
    contract=dict(schema='c010_antithetic_one_shot_contract_v1',run_id=paths.run_id,
        output_root=str(paths.output.resolve()),numerical_contract=B.O.disabled_contract(),
        numerical_contract_sha256=B.O.digest(B.O.disabled_contract()),single_attempt=True,
        automatic_retry=False,automatic_resume=False,training_authorized=False,evaluation_authorized=False,
        queue=[],execution_enabled=False,current_request=dict(action='PREPARE_BRIDGE_ONLY'),
        provenance_binding=B.binding(paths.prep/'provenance_v1.json'),provenance_sha256=B.O.digest(refs),
        runtime_source_bindings=[B.binding(p) for p in B.RUNTIME_SOURCES],
        prior_evidence_bindings=[B.binding(p) for p in B.PRIOR_EVIDENCE],
        entry_binding=B.binding(B.ROOT/'assets/c010_antithetic_one_shot_entry_v1.py'))
    save(paths.prep/'execution_contract_v1.json',contract)
    save(paths.prep/'completion_v1.json',dict(status='PASS_ONE_SHOT_BRIDGE_PREPARED_NOT_ACTIVATED',
        contract_binding=B.binding(paths.prep/'execution_contract_v1.json')))
    now=time.time()
    activation=dict(activation_enabled=True,scope='EXECUTE_THIS_ZERO_UPDATE_OBSERVATION_ONCE',run_id=paths.run_id,
        training_authorized=False,contract_binding=B.binding(paths.prep/'execution_contract_v1.json'),
        provenance_sha256=B.O.digest(refs),output_root=str(paths.output.resolve()),single_attempt=True,
        automatic_retry=False,issued_at_unix=now-1,expires_at_unix=now+60,
        context=dict(scoped_action='EXECUTE_THIS_ZERO_UPDATE_OBSERVATION_ONCE',
            user_instruction_verbatim='synthetic fixture instruction',scope_explanation='synthetic bounded execution only',
            expected_counts=dict(model_calls=8,VJPs=8,updates=0),training_authorized=False))
    save(paths.activation/'activation_v1.json',activation)
    return contract,activation


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name)
        self.paths=B.Paths(root/'prep',root/'activation',root/'output')

    def test_absent_activation_stops_before_launch_or_source_factories(self):
        touched=[]
        with self.assertRaisesRegex(B.O.ObservationStop,'NOT_ACTIVATED'):
            B.dispatch_owner(self.paths,launch=lambda *a:touched.append(True))
        self.assertFalse(touched)
        self.assertFalse(self.paths.output.exists())
        self.assertFalse(self.paths.activation.exists())
        self.assertNotIn('torch',sys.modules)

    def test_changed_numerical_science_or_budget_cannot_project_to_template(self):
        contract,_=package(self.paths)
        for key,value in [('updates',1),('VJPs',9),('batch_shape',[8,34,192]),('private_random_streams',{}),
                          ('limits',{'owner_seconds':2400}),('loss_terms',['loss_model_pred'])]:
            c=copy.deepcopy(contract);c['numerical_contract'][key]=value
            with self.subTest(key=key),self.assertRaises(B.O.ObservationStop):B.validate_contract(c,self.paths)
        c=copy.deepcopy(contract);c['numerical_contract']['updates']=False
        with self.assertRaises(B.O.ObservationStop):B.validate_contract(c,self.paths)

    def test_training_or_other_scope_activation_rejected_before_dispatch(self):
        _,active=package(self.paths)
        for key,value in [('training_authorized',True),('scope','TRAIN_C7'),('run_id','old_C7'),('activation_enabled',False)]:
            a=copy.deepcopy(active);a[key]=value;save(self.paths.activation/'activation_v1.json',a)
            with self.subTest(key=key),self.assertRaises(B.O.ObservationStop):B.load_activation(self.paths)

    def test_expired_start_and_unscoped_context_are_rejected(self):
        _,active=package(self.paths)
        with self.assertRaisesRegex(B.O.ObservationStop,'Fresh'):
            B.load_activation(self.paths,starting=True,wall_clock=lambda:active['expires_at_unix']+1)
        active['context']['expected_counts']['updates']=1
        save(self.paths.activation/'activation_v1.json',active)
        with self.assertRaises(B.O.ObservationStop):B.load_activation(self.paths)

    def test_current_package_sources_and_entry_are_bound(self):
        contract,_=package(self.paths)
        B.load_activation(self.paths,starting=True)
        # Changing the underlying refs cannot be hidden by an unchanged old binding.
        save(self.paths.prep/'provenance_v1.json',{'substituted_parent':True})
        with self.assertRaises(B.O.ObservationStop):B.load_activation(self.paths)

    def test_claim_consumed_once_even_when_startup_stub_fails(self):
        package(self.paths)
        calls=[]
        def launch(*args):
            calls.append(args)
            raise LookupError('synthetic startup STOP')
        with self.assertRaisesRegex(LookupError,'synthetic startup'):B.dispatch_owner(self.paths,launch=launch)
        self.assertEqual(len(calls),1)
        self.assertTrue((self.paths.activation/'exclusive_owner_claim_v1.json').exists())
        self.assertTrue((self.paths.activation/'owner_dispatch_closed_v1.json').exists())
        with self.assertRaises(FileExistsError):B.dispatch_owner(self.paths,launch=launch)
        self.assertEqual(len(calls),1)
        self.assertFalse(self.paths.output.exists())

    def test_claim_uses_live_identity_and_original_absolute_clock(self):
        _,active=package(self.paths)
        claim=dict(run_id=self.paths.run_id,activation_sha256=B.O.digest(active),
            output_root=str(self.paths.output.resolve()),owner_pid=1,owner_create_time=2.,started_monotonic=10.,
            absolute_seconds=1200,owner_launches_allowed=1,automatic_retry=False)
        save(self.paths.activation/'exclusive_owner_claim_v1.json',claim)
        identity=dict(owner_alive=True,owner_pid=1,owner_create_time=2.,current_pid=3,ancestors=[(1,2.)])
        self.assertEqual(B.live_claim(self.paths,active,identity=identity,clock=lambda:11)['started_monotonic'],10.)
        with self.assertRaises(B.O.ObservationStop):B.live_claim(self.paths,active,identity=identity,clock=lambda:1210.)
        identity['owner_create_time']=3.
        with self.assertRaises(B.O.ObservationStop):B.live_claim(self.paths,active,identity=identity,clock=lambda:11)

    def test_launcher_only_changes_clock_rhs_without_running_body(self):
        fn=B.owned_launcher({'started_monotonic':1.},B.binding(B.S.__file__))
        self.assertTrue(callable(fn))
        self.assertNotIn('torch',sys.modules)

    def test_child_packets_cannot_reuse_other_owner_source_or_training_scope(self):
        contract,_=package(self.paths)
        claim=dict(owner_pid=1,owner_create_time=2.)
        packet=dict(scope='ZERO_UPDATE_OBSERVATION_ONLY',output_root=str(self.paths.output.resolve()),
            contract_sha256=contract['numerical_contract_sha256'],provenance_sha256=contract['provenance_sha256'],**claim)
        B.validate_child_packet(packet,self.paths,contract,claim)
        for key,value in [('scope','SYNTHETIC_CONTROL_ONLY'),('owner_create_time',3.),
                          ('contract_sha256','0'*64),('provenance_sha256','0'*64),('output_root','old')]:
            changed=copy.deepcopy(packet);changed[key]=value
            with self.subTest(key=key),self.assertRaises(B.O.ObservationStop):
                B.validate_child_packet(changed,self.paths,contract,claim)

    def test_active_metadata_cannot_relax_no_retry_or_no_training_template(self):
        contract,_=package(self.paths)
        for key,value in [('automatic_retry',True),('automatic_resume',True),('queue',['next']),
                          ('evaluation_authorized',True),('execution_enabled',True)]:
            c=copy.deepcopy(contract);c[key]=value
            with self.subTest(key=key),self.assertRaises(B.O.ObservationStop):B.validate_contract(c,self.paths)


if __name__=='__main__':unittest.main()
