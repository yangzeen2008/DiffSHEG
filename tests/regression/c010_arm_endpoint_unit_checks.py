"""New assembly only, no actual dual sampler or real model is executed.

Frozen allowed identities exercise selection only; labels and motion are tiny
mathematical fixtures. This is not real-source training or a quality result.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from utils import c010_arm_endpoint_unit as endpoint
from utils import c010_arm_screen_gate as gate
from utils.c010_arm_dual_executor import arm_coordinates

IDENTITY=dict(clip='1_wayne_0_16_16',seed=241101,source_speaker_id=1,window_indices=[2120,2121,2122,2123])
OUT=ROOT/'logs/c010_arm_endpoint_unit_20261025/attempt2'


class ArithmeticExecutor:
    arithmetic_runs=0
    def __init__(self,events):
        self.events=events
        self.device=torch.device('cpu')
        self.residual=torch.nn.Linear(1,24,bias=False)
        with torch.no_grad(): self.residual.weight.fill_(.02)
    def _unchanged_parents(self): pass
    def run(self,features,noises,**kwargs):
        ArithmeticExecutor.arithmetic_runs+=1
        assert kwargs['build_graph'] is True
        self.events.append('generation_return')
        value=torch.sin(torch.arange(60,dtype=torch.float32).reshape(1,60,1)/8)
        with torch.enable_grad():
            arms=self.residual(value)
            pred=torch.zeros(1,60,192).index_copy(-1,torch.tensor(arm_coordinates()),arms)
        return dict(candidate_committed=pred,counts={'reference':0,'candidate':0})


def labels():
    return dict(schema='c010_arm_zero_update_labels_v1',origin='prospective_capture',identity=copy.deepcopy(IDENTITY),
        target=torch.zeros(60,192,requires_grad=True),
        statistics=dict(aa_mean=torch.zeros(141),aa_std=torch.ones(141)*.1,
                        face_mean=torch.zeros(51),face_std=torch.ones(51)),source={})


class EndpointUnitChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)
    def execute(self,executor,provider,identity=None):
        with patch('utils.c010_arm_dual_executor.ArmDualTrajectoryExecutor',ArithmeticExecutor):
            return endpoint.generate_arm_endpoint_unit(executor,[],identity=IDENTITY if identity is None else identity,
                load_labels=provider,deadline_monotonic=time.monotonic()+20)

    def test_label_order_detached_target_and_no_update_derivative_readout(self):
        events=[]; executor=ArithmeticExecutor(events); lab=labels()
        original=executor.residual.weight.detach().clone()
        def provider():
            self.assertEqual(events,['generation_return'])
            events.append('labels_read')
            return lab
        result=self.execute(executor,provider)
        self.assertEqual(events,['generation_return','labels_read'])
        self.assertEqual(set(result.components),set(endpoint.FIELDS))
        self.assertAlmostEqual(float(result.loss),.125*sum(float(v) for v in result.components.values()),places=8)
        gradient=result.head_gradients()
        self.assertGreater(gradient['gradient_L2'],0)
        self.assertTrue(torch.equal(executor.residual.weight,original))
        self.assertIsNone(executor.residual.weight.grad)
        self.assertIsNone(lab['target'].grad)
        with self.assertRaisesRegex(gate.EvidenceError,'once only'): result.head_gradients()

    def test_development_source_rejected_before_generation_or_labels(self):
        events=[]; executor=ArithmeticExecutor(events)
        dev=dict(clip='1_wayne_0_111_111',seed=1234,source_speaker_id=1,window_indices=[966,967,968,969])
        with self.assertRaisesRegex(gate.EvidenceError,'Frozen train source'):
            self.execute(executor,lambda: self.fail('labels must not open'),dev)
        self.assertEqual(events,[])

    def test_wrong_label_identity_and_nonfinite_target_stop(self):
        for failure in ('identity','nonfinite'):
            with self.subTest(failure=failure):
                events=[]; executor=ArithmeticExecutor(events); lab=labels()
                if failure=='identity': lab['identity']['seed']+=1
                else: lab['target']=torch.full((60,192),float('nan'))
                with self.assertRaises(gate.EvidenceError): self.execute(executor,lambda:lab)
                self.assertEqual(events,['generation_return'])
                self.assertIsNone(executor.residual.weight.grad)

    def test_lazy_bound_label_reader_then_stale_head_refusal(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp); lab=labels()
            lab['target']=lab['target'].detach().tolist()
            lab['statistics']={k:v.tolist() for k,v in lab['statistics'].items()}
            raw=json.dumps(lab,allow_nan=False).encode('utf8')
            (folder/'labels.json').write_bytes(raw)
            manifest=dict(schema='c010_arm_opened_labels_manifest_v1',cases=[dict(identity=IDENTITY,role='residual_training',
                path='labels.json',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())])
            # Factory construction happens while the manifest does not exist.
            provider=endpoint.training_label_loader(folder,IDENTITY)
            (folder/'manifest_v1.json').write_text(json.dumps(manifest),encoding='utf8')
            events=[]; executor=ArithmeticExecutor(events)
            result=self.execute(executor,provider)
            with torch.no_grad(): executor.residual.weight.add_(.01) # Deliberate math fixture violation, not learning.
            with self.assertRaisesRegex(gate.EvidenceError,'Residual changed'): result.head_gradients()
            self.assertIsNone(executor.residual.weight.grad)


if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    with (OUT/'assembly_checks_v1.txt').open('x',encoding='utf8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(EndpointUnitChecks))
    receipt=dict(status='PASS_NEW_ENDPOINT_ASSEMBLY_ONLY' if result.wasSuccessful() else 'STOP_NEW_ENDPOINT_ASSEMBLY',
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        synthetic_residual_affine_forwards=ArithmeticExecutor.arithmetic_runs,real_E9_calls=0,dual_sampler_field_calls=0,
        optimizer_updates=0,real_data_reads=0,quality_scores=0,CUDA_initialized=torch.cuda.is_initialized(),
        fixture_identity_note='Allowed protocol identity used for selection tests; target/motion/affine are synthetic arithmetic',
        implementation_sha256=hashlib.sha256((ROOT/'utils/c010_arm_endpoint_unit.py').read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'assembly_receipt_v1.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(json.dumps(receipt))
    sys.exit(not result.wasSuccessful())
