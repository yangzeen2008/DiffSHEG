"""New integration paths only: synthetic trainer, fake guard/moments/telemetry.

CPU autograd is exercised on a two-scalar toy network; no research model,
checkpoint, optimizer instance, training bank or CUDA payload is loaded.
"""
import ast
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import types
import unittest

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
import torch.nn.functional as F

from assets import c010_antithetic_components_v1 as C
from assets import c010_antithetic_observer_v1 as O
from assets import c010_antithetic_nine_term_adapter_v1 as A

ROOT = Path(__file__).resolve().parents[2]
FLOW_PATH = ROOT/'logs/c010_C7_real_20261107_single_v1/bound_sources/models/flow_matching.py'
FLOW_SOURCE = FLOW_PATH.read_text(encoding='utf-8')
FLOW_SHA = hashlib.sha256(FLOW_SOURCE.encode()).hexdigest()
TRAINER = '''class DDPMTrainer_beat:
    def forward(self, batch_data, add_cond, inpaint_dict):
        audio, motion, person = batch_data
        self.outputs = self.diffusion.training_losses(self.encoder, motion, None, {})
    def backward_G(self):
        base = F.mse_loss(self.outputs['pred'], self.outputs['target'])
        self.loss_terms = {name: base*(i+1) for i,name in enumerate(TERMS)}
        self.final_loss = sum(self.loss_terms.values())
'''


def synthetic_metrics():
    return dict(host_RSS_bytes=100, cuda_allocated_bytes=0, cuda_reserved_bytes=0,
                output_bytes=0, GPU_free_bytes=11 << 30,
                host_available_bytes=17 << 30, disk_free_bytes=9 << 30)


def nested_hash(value):
    def encode(x):
        if torch.is_tensor(x): x = x.detach().cpu().contiguous().numpy()
        if isinstance(x, np.ndarray):
            return {'shape': list(x.shape), 'dtype': x.dtype.str, 'sha256':hashlib.sha256(x.tobytes()).hexdigest()}
        if isinstance(x, dict): return {str(k):encode(v) for k,v in sorted(x.items())}
        if isinstance(x, (list, tuple)): return [encode(v) for v in x]
        return x
    return O.digest(encode(value))


class SyntheticNetwork(torch.nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.25))
        self.unused = torch.nn.Parameter(torch.tensor(.75))
        self.register_buffer('counter', torch.tensor(0))
        self.opt, self.random_hashes = opt, []
    def forward(self, value, timesteps, **kwargs):
        self.counter += 1
        self.opt.expression_only = True
        draw = torch.rand_like(value)
        self.random_hashes.append(nested_hash(draw))  # strings only, no external graph refs
        return self.weight*value + draw


class FakeOptimizer:
    def state_dict(self): return {'synthetic_moment_marker':1510, 'lr':2e-5}
    def step(self): raise AssertionError('Fake optimizer step must be intercepted')


class SyntheticGuard:
    def __init__(self, model, torch, hash_value, **kwargs):
        self.model, self.saved = model, model.counter.clone()
    def finish(self):
        self.model.counter.copy_(self.saved)
        return {'synthetic_guard_only':True}


def adapter(source=TRAINER, authenticate=None):
    scope = dict(torch=torch, F=F)
    tree = ast.parse(FLOW_SOURCE)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlowMatching')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'training_losses')
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<synthetic-flow-method>', 'exec'), scope)
    diffuser = type('FlowMatching', (), {'training_losses':scope['training_losses']})()
    diffuser.prefix_condition = False
    opt = types.SimpleNamespace(speaker_dim=1, expression_only=False, expCondition_gesture_only=False)
    diffuser.opt = opt
    model = SyntheticNetwork(opt)
    trainer = types.SimpleNamespace(encoder=model, diffusion=diffuser, opt=opt,
        opt_encoder=FakeOptimizer(), one_hot=lambda x,n:x,
        backward_G=lambda: (_ for _ in ()).throw(AssertionError('Do not call patched seven-term selector')),
        update=lambda: (_ for _ in ()).throw(AssertionError('Do not update')))
    def capture():
        return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state())
    def restore(state):
        random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['cpu'])
    entry = capture()
    try:
        random.seed(O.SEEDS['other_randomness']); np.random.seed(O.SEEDS['other_randomness'])
        torch.manual_seed(O.SEEDS['other_randomness'])
        branch_rng = capture()
    finally: restore(entry)
    backend = types.SimpleNamespace(trainer=trainer, torch=torch, np=np, device=torch.device('cpu'),
        nested_hash=nested_hash, _rng=capture, _restore_rng=restore)
    batch = dict(motion=torch.arange(16*34*192, dtype=torch.float32).reshape(16,34,192)/100000,
        aud_feat=torch.zeros(16,34,2), pretrain_aud_feat=torch.zeros(16,34,2),
        id=torch.zeros(16,1), sem=torch.zeros(16,34), indices=torch.arange(664,680))
    def moments(name, start, count):
        if name != 'weight': raise AssertionError('None parameter requested moments')
        return np.full(count, .1), np.full(count, .2), 1510
    return A.RestoredNineTermAdapter(backend=backend, trainer_source=source,
        trainer_sha256=hashlib.sha256(source.encode()).hexdigest(),
        trainer_namespace=dict(F=F, TERMS=O.TERMS), flow_source=FLOW_SOURCE,
        flow_sha256=FLOW_SHA, flow_namespace=dict(torch=torch, F=F), batch=batch,
        branch_rng=branch_rng, branch_rng_seed=O.SEEDS['other_randomness'], guard_type=SyntheticGuard,
        parent_moment_reader=moments, adam=C.AdamReadout(2e-5, .9, .999, 1e-8, 1510),
        authenticate_parent=authenticate or (lambda:None), synthetic_only=True)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        base = os.environ.get('C010_OBSERVER_FIXTURE_TEMP')
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)/'worker'
        self.budget = O.Budget(sample=synthetic_metrics, stop_requested=lambda:False)

    def run_adapter(self, a):
        return O._execute_bound(a, self.output, self.budget, O.disabled_contract())

    def worker(self):
        return json.loads((self.output/'worker_result_v1.json').read_text())

    def test_eight_branch_nine_term_composition_and_complete_handoff(self):
        a = adapter()
        before = nested_hash(a.backend._rng())
        receipt, readout = self.run_adapter(a)
        self.assertEqual(receipt['status'], 'PASS_SYNTHETIC_INTEGRATION_ONLY')
        self.assertEqual(receipt['counts']['model_call_attempts'], 8)
        self.assertEqual(receipt['counts']['VJP_attempts'], 8)
        self.assertEqual(receipt['counts']['completed_branches'], list(C.LABELS))
        self.assertTrue((self.output/'completion_v1.json').is_file())
        self.assertEqual(readout['None_parameter_names'], ['unused'])
        self.assertEqual(readout['coordinates'], 2)
        self.assertEqual(readout['Adam_formula']['source_step_unchanged'], 1510)
        self.assertEqual(nested_hash(a.backend._rng()), before)
        self.assertEqual(len(set(a.trainer.encoder.random_hashes)), 1)
        self.assertFalse(a.trainer.opt.expression_only)
        self.assertFalse(hasattr(a.trainer, 'outputs'))
        self.assertTrue(all(p.grad is None for _,p in a.parameters))
        self.assertEqual(int(a.trainer.encoder.counter), 0)
        self.assertEqual(len(receipt['branches']), 8)
        for branch in receipt['branches']:
            self.assertTrue(branch['transaction']['inputs_unchanged'])
            self.assertTrue(branch['transaction']['optimizer_unchanged'])

    def test_missing_ninth_term_stops_before_vjp_and_restores(self):
        source = TRAINER.replace('enumerate(TERMS)', 'enumerate(TERMS[:-1])')
        with self.assertRaises(O.ObservationStop): self.run_adapter(adapter(source))
        r = self.worker()
        self.assertEqual(r['counts']['model_call_attempts'], 1)
        self.assertEqual(r['counts']['VJP_attempts'], 0)
        self.assertIsNone(r['cleanup_failure'])
        self.assertEqual(len(r['branches']), 1)
        self.assertTrue(r['branches'][0]['transaction']['RNG_restored'])
        self.assertFalse((self.output/'completion_v1.json').exists())

    def test_nine_names_but_dropped_objective_term_fails_adjoint(self):
        source = TRAINER.replace('sum(self.loss_terms.values())', 'sum(list(self.loss_terms.values())[:-1])')
        with self.assertRaises(O.ObservationStop): self.run_adapter(adapter(source))
        r = self.worker()
        self.assertIn('adjoint', r['failure']['message'])
        self.assertEqual(r['counts']['VJP_attempts'], 1)
        self.assertIsNone(r['cleanup_failure'])

    def test_second_root_forward_denied_and_not_retried(self):
        source = TRAINER.replace('    def backward_G(self):',
            "        self.encoder(motion, timesteps=torch.zeros(16))\n    def backward_G(self):")
        a = adapter(source)
        a.methods['forward'].__globals__['torch'] = torch
        with self.assertRaises(O.ObservationStop): self.run_adapter(a)
        r = self.worker()
        self.assertEqual(r['counts']['model_call_attempts'], 1)
        self.assertEqual(r['counts']['VJP_attempts'], 0)
        self.assertEqual(len(a.trainer.encoder.random_hashes), 1)
        self.assertFalse(r['automatic_retry'])

    def test_forbidden_trainer_update_stops_before_any_forward(self):
        source = TRAINER.replace('        audio, motion, person = batch_data',
                                 '        self.update()\n        audio, motion, person = batch_data')
        with self.assertRaises(O.ObservationStop): self.run_adapter(adapter(source))
        r = self.worker()
        self.assertEqual(r['counts']['model_call_attempts'], 0)
        self.assertEqual(r['counts']['forbidden_attempts'], ['trainer_update'])
        self.assertIsNone(r['cleanup_failure'])

    def test_stop_after_first_forward_still_restores_transaction(self):
        a = adapter()
        self.budget.stop_requested = lambda: bool(a.trainer.encoder.random_hashes)
        with self.assertRaises(O.ObservationStop): self.run_adapter(a)
        r = self.worker()
        self.assertEqual(r['counts']['model_call_attempts'], 1)
        self.assertEqual(r['counts']['VJP_attempts'], 0)
        self.assertIsNone(r['cleanup_failure'])
        self.assertTrue(r['branches'][0]['transaction']['options_restored'])
        self.assertFalse((self.output/'completion_v1.json').exists())

    def test_parent_authentication_failure_never_calls_network(self):
        def reject(): raise ValueError('untrusted actual parent')
        with self.assertRaisesRegex(ValueError, 'untrusted actual parent'):
            self.run_adapter(adapter(authenticate=reject))
        self.assertEqual(self.worker()['counts']['model_call_attempts'], 0)
        self.assertEqual(self.worker()['failure']['type'], 'ValueError')

    def test_output_exclusivity_and_single_attempt_before_graph(self):
        a = adapter()
        self.output.mkdir()
        with self.assertRaises(FileExistsError): self.run_adapter(a)
        self.assertFalse(a.used)
        self.output.rmdir()
        a.used = True
        with self.assertRaises(O.ObservationStop): self.run_adapter(a)
        self.assertEqual(self.worker()['counts']['model_call_attempts'], 0)

    def test_source_binding_rejects_before_methods_can_run(self):
        with self.assertRaises(O.ObservationStop):
            A._original_methods(TRAINER, '0'*64, {})


class ContractAndBudgetTests(unittest.TestCase):
    def test_public_entries_reject_before_callbacks_or_telemetry(self):
        def poison(): raise AssertionError('Callback must not be touched')
        for entry in (O.run_real_observation, O.owner_main, O.child_main):
            with self.assertRaisesRegex(O.ObservationStop, 'DISABLED'):
                entry(factory=poison, sample=poison, permit={'explicit_current_plan_start':True})
        self.assertFalse(O.disabled_contract()['execution_enabled'])
        self.assertEqual(O.disabled_contract()['updates'], 0)

    def test_modified_contract_and_real_adapter_dispatch_rejected_first(self):
        class Poison:
            synthetic_only = False
        plan = O.disabled_contract(); plan['updates'] = 1
        with self.assertRaises(O.ObservationStop): O._execute_bound(Poison(), None, None, plan)
        with self.assertRaisesRegex(O.ObservationStop, 'No real-model dispatch'):
            O._execute_bound(Poison(), None, None, O.disabled_contract())

    def test_resource_floor_and_each_cap_fail_closed(self):
        fields = ['host_RSS_bytes', 'cuda_allocated_bytes', 'cuda_reserved_bytes', 'output_bytes']
        for field in fields:
            metrics = synthetic_metrics(); metrics[field] = getattr(O.Limits(), field)+1
            with self.subTest(field=field), self.assertRaises(O.ObservationStop):
                O.Budget(sample=lambda:metrics, stop_requested=lambda:False).check()
        for field in ['GPU_free_bytes', 'host_available_bytes', 'disk_free_bytes']:
            metrics = synthetic_metrics(); metrics[field] = 0
            with self.subTest(field=field), self.assertRaises(O.ObservationStop):
                O.Budget(sample=lambda:metrics, stop_requested=lambda:False).check(preflight=True)
        metrics = synthetic_metrics(); del metrics['host_RSS_bytes']
        with self.assertRaises(O.ObservationStop):
            O.Budget(sample=lambda:metrics, stop_requested=lambda:False).check()

    def test_active_total_and_cleanup_deadlines_with_fake_clock(self):
        now = [0.]
        b = O.Budget(sample=synthetic_metrics, stop_requested=lambda:False, clock=lambda:now[0])
        b.begin_active(); now[0] = 960
        with self.assertRaisesRegex(O.ObservationStop, 'Active deadline'): b.check()
        b.begin_cleanup(); now[0] = 1080
        with self.assertRaisesRegex(O.ObservationStop, 'Cleanup deadline'): b.check()
        now[0] = 1200
        with self.assertRaisesRegex(O.ObservationStop, 'Owner total'): b.check()

    def test_ledger_rejects_reordering_second_vjp_and_forbidden_step(self):
        b = O.Budget(sample=synthetic_metrics, stop_requested=lambda:False)
        l = O.Ledger(b)
        with self.assertRaises(O.ObservationStop): l.begin('z1_minus')
        l.begin('z1_plus')
        with self.assertRaises(O.ObservationStop): l.vjp()
        l.model(); l.vjp()
        with self.assertRaises(O.ObservationStop): l.vjp()
        with self.assertRaises(O.ObservationStop): l.forbid('optimizer_step')
        self.assertEqual(l.forbidden_attempts, ['optimizer_step'])

    def test_private_generators_pair_order_and_global_rng_preservation(self):
        before = torch.get_rng_state().clone()
        s = O.PrivateBridgeSchedule(torch, (2,3,2), torch.device('cpu'))
        t = O.PrivateBridgeSchedule(torch, (2,3,2), torch.device('cpu'))
        tapes = [s.next(label) for label in C.LABELS]
        for label, tape in zip(C.LABELS, tapes):
            self.assertTrue(torch.equal(tape.noise, t.next(label).noise))
            self.assertTrue(torch.equal(tape.times, tapes[0].times))
        for i in range(4): self.assertTrue(torch.equal(tapes[2*i].noise, -tapes[2*i+1].noise))
        self.assertFalse(torch.equal(tapes[0].noise, tapes[2].noise))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with self.assertRaises(O.ObservationStop): s.next('z1_plus')


if __name__ == '__main__': unittest.main()
