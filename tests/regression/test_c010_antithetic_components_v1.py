"""Synthetic CPU fixtures only; never instantiate the research model/optimizer."""
import ast
import hashlib
import json
import math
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

from assets import c010_antithetic_components_v1 as c

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'logs/c010_C7_real_20261107_single_v1/bound_sources/models/flow_matching.py'
SOURCE_TEXT = SOURCE.read_text(encoding='utf-8')
SOURCE_SHA = hashlib.sha256(SOURCE_TEXT.encode('utf-8')).hexdigest()


class RecordingTorch:
    def __getattr__(self, name):
        return getattr(torch, name)

    def randn_like(self, value):
        self.noise = torch.randn_like(value)
        return self.noise

    def rand(self, *args, **kwargs):
        self.times = torch.rand(*args, **kwargs)
        return self.times


def namespace(proxy):
    return dict(torch=proxy, F=F, normalize_prefix_condition=lambda x, y: y)


def synthetic_diffuser(proxy, prefix=False):
    tree = ast.parse(SOURCE_TEXT)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlowMatching')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'training_losses')
    scope = namespace(proxy)
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<synthetic-original-method>', 'exec'), scope)
    kind = type('SyntheticDiffuser', (), dict(training_losses=scope['training_losses']))
    obj = kind()
    obj.prefix_condition = prefix
    return obj


class InjectionTests(unittest.TestCase):
    def test_original_method_replay_and_antithetic_prefix_order(self):
        proxy = RecordingTorch()
        obj = synthetic_diffuser(proxy, prefix=True)
        x0 = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)/8
        mask = torch.zeros_like(x0, dtype=torch.bool)
        mask[:, 0] = True
        gt = x0 + 2
        y = dict(outpainting_mask=mask, gt=gt)
        observations = []

        def callback(x, timesteps, **kwargs):
            state = torch.get_rng_state().clone()
            stochastic = torch.rand_like(x)
            observations.append((x.clone(), timesteps.clone(), state, stochastic.clone()))
            return .25*x + stochastic

        old_rng = torch.get_rng_state().clone()
        try:
            torch.manual_seed(7341)
            baseline = obj.training_losses(callback, x0, None, {'y': y})
            baseline_end = torch.get_rng_state().clone()
            z, t = proxy.noise.clone(), proxy.times.clone()
            torch.set_rng_state(observations[0][2])
            tape = c.FixedBridgeInputs(z, t, torch, expected_shape=x0.shape)
            global_rand, global_randn = torch.rand, torch.randn_like
            with c.installed_fixed_training_loss(obj, SOURCE_TEXT, SOURCE_SHA, namespace(proxy), tape):
                replay = obj.training_losses(callback, x0, None, {'y': y})
            self.assertNotIn('training_losses', vars(obj))
            for key in baseline:
                self.assertTrue(torch.equal(baseline[key], replay[key]), key)
            self.assertTrue(torch.equal(torch.get_rng_state(), baseline_end))
            self.assertIs(torch.rand, global_rand)
            self.assertIs(torch.randn_like, global_randn)
            # Fixed injection bypassed both draw sites and kept the prefix endpoint.
            self.assertTrue(torch.equal(proxy.noise, z))
            self.assertTrue(torch.equal(replay['target_x0'], torch.where(mask, gt, x0)))
            torch.set_rng_state(observations[0][2])
            negative = c.FixedBridgeInputs(-z, t, torch, expected_shape=x0.shape)
            with c.installed_fixed_training_loss(obj, SOURCE_TEXT, SOURCE_SHA, namespace(proxy), negative):
                minus = obj.training_losses(callback, x0, None, {'y': y})
            self.assertTrue(torch.equal(minus['target'], -z-baseline['target_x0']))
            self.assertTrue(torch.equal(minus['flow_time'], baseline['flow_time']))
            self.assertTrue(torch.equal(observations[0][3], observations[2][3]))
        finally:
            torch.set_rng_state(old_rng)

    def test_tape_clones_order_and_reuse(self):
        z = torch.ones(2, 3, 2)
        t = torch.tensor([.25, .75])
        tape = c.FixedBridgeInputs(z, t, torch, expected_shape=z.shape)
        z.zero_(); t.zero_()
        with self.assertRaises(RuntimeError): tape.take_time(z)
        got = tape.take_noise(z)
        got.zero_()
        self.assertEqual(tape.noise.sum().item(), 12)
        with self.assertRaises(RuntimeError): tape.take_noise(z)
        self.assertEqual(tape.take_time(z).tolist(), [.25, .75])
        tape.verify_complete()
        with self.assertRaises(RuntimeError): tape.take_time(z)

    def test_invalid_tapes_and_actual_input(self):
        z, t = torch.zeros(2, 3, 2), torch.tensor([.2, .8])
        bad = [(z.double(), t), (z, t.double()), (z, torch.tensor([0., 1.])),
               (z+float('nan'), t), (z.clone().requires_grad_(), t)]
        for noise, times in bad:
            with self.subTest(dtype=noise.dtype, times=str(times)):
                with self.assertRaises(ValueError):
                    c.FixedBridgeInputs(noise, times, torch, expected_shape=(2, 3, 2))
        tape = c.FixedBridgeInputs(z.detach(), t, torch, expected_shape=(2, 3, 2))
        with self.assertRaises(ValueError): tape.take_noise(torch.zeros(2, 4, 2))
        with self.assertRaises(ValueError): tape.take_noise(z.double())

    def test_source_binding_changed_draw_and_private_collision(self):
        z, t = torch.zeros(2, 3, 2), torch.zeros(2)
        tape = c.FixedBridgeInputs(z, t, torch, expected_shape=z.shape)
        with self.assertRaises(ValueError):
            c.compile_fixed_training_loss(SOURCE_TEXT, '0'*64, namespace(torch), tape)
        changed = SOURCE_TEXT.replace('x1 = torch.randn_like(x0)', 'x1 = torch.zeros_like(x0)')
        with self.assertRaises(ValueError):
            c.compile_fixed_training_loss(changed, hashlib.sha256(changed.encode()).hexdigest(), namespace(torch), tape)
        scope = namespace(torch)
        scope['__c010_private_fixed_bridge_inputs'] = None
        with self.assertRaises(ValueError): c.compile_fixed_training_loss(SOURCE_TEXT, SOURCE_SHA, scope, tape)

    def test_context_missing_reads_nested_and_exception_restore(self):
        obj = synthetic_diffuser(torch)
        def tape(): return c.FixedBridgeInputs(torch.zeros(2, 3, 2), torch.zeros(2), torch, expected_shape=(2, 3, 2))
        original = obj.training_losses.__func__
        with self.assertRaises(RuntimeError):
            with c.installed_fixed_training_loss(obj, SOURCE_TEXT, SOURCE_SHA, namespace(torch), tape()): pass
        self.assertIs(obj.training_losses.__func__, original)
        sentinel = RuntimeError('primary callback failure')
        with self.assertRaises(RuntimeError) as caught:
            with c.installed_fixed_training_loss(obj, SOURCE_TEXT, SOURCE_SHA, namespace(torch), tape()):
                with self.assertRaises(RuntimeError):
                    with c.installed_fixed_training_loss(obj, SOURCE_TEXT, SOURCE_SHA, namespace(torch), tape()): pass
                raise sentinel
        self.assertIs(caught.exception, sentinel)
        self.assertIs(obj.training_losses.__func__, original)


class FakeGuard:
    def __init__(self, marker, fail=False):
        self.marker, self.original, self.fail = marker, marker[:], fail
        self.calls = 0
    def finish(self):
        self.calls += 1
        self.marker[:] = self.original
        if self.fail: raise RuntimeError('synthetic guard failure')
        return {'synthetic_guard': True}


class BranchTests(unittest.TestCase):
    def make(self, fail=False):
        nested = [1, {'flag': True}]
        nested.append(nested)
        opt = types.SimpleNamespace(expression_only=False, shared=nested, alias=nested)
        first, second = types.SimpleNamespace(opt=opt), types.SimpleNamespace(opt=opt)
        graph = types.SimpleNamespace(opt=opt, retained=object())
        marker = ['buffer', 'mode', 'hook']
        guard = FakeGuard(marker, fail)
        private = random.Random(81).getstate()
        txn = c.BranchTransaction(option_bindings=[(first, 'opt'), (second, 'opt')],
            graph_owner=graph, capture_rng=random.getstate, restore_rng=random.setstate,
            branch_rng=private, guard_factory=lambda: guard,
            rng_digest=lambda x: hashlib.sha256(repr(x).encode()).hexdigest())
        return txn, opt, first, second, graph, marker, guard

    def test_alias_flags_graph_and_rng_restore(self):
        txn, opt, first, second, graph, marker, guard = self.make()
        old_rng, retained, nested = random.getstate(), graph.retained, opt.shared
        with txn:
            self.assertEqual(random.random(), random.Random(81).random())
            opt.expression_only = True
            nested[1]['flag'] = False
            nested.append('new')
            opt.alias = []
            first.opt = types.SimpleNamespace(replaced=True)
            graph.retained = object(); graph.new_graph = object()
            marker[:] = ['changed']
        self.assertIs(first.opt, opt); self.assertIs(second.opt, opt)
        self.assertIs(opt.shared, nested); self.assertIs(opt.alias, nested)
        self.assertIs(nested[2], nested)
        self.assertEqual(len(nested), 3)
        self.assertFalse(opt.expression_only); self.assertTrue(nested[1]['flag'])
        self.assertIs(graph.retained, retained); self.assertFalse(hasattr(graph, 'new_graph'))
        self.assertEqual(random.getstate(), old_rng)
        self.assertEqual(marker, ['buffer', 'mode', 'hook']); self.assertEqual(guard.calls, 1)
        self.assertEqual(txn.receipt['cleanup_errors'], [])
        self.assertFalse(txn.receipt['tensor_content_rollback_claimed'])
        with self.assertRaises(RuntimeError): txn.__enter__()

    def test_primary_error_preserved_while_all_cleanup_attempted(self):
        txn, opt, first, second, graph, marker, guard = self.make(fail=True)
        original = random.getstate()
        sentinel = KeyError('body')
        with self.assertRaises(KeyError) as caught:
            with txn:
                opt.expression_only = True
                first.opt = None
                graph.new_graph = object()
                random.random()
                raise sentinel
        self.assertIs(caught.exception, sentinel)
        self.assertIs(first.opt, opt); self.assertFalse(opt.expression_only)
        self.assertFalse(hasattr(graph, 'new_graph'))
        self.assertEqual(random.getstate(), original)
        self.assertEqual([e['stage'] for e in txn.receipt['cleanup_errors']], ['buffer_guard'])

    def test_normal_exit_cleanup_failure_and_enter_failure(self):
        txn, *_ = self.make(fail=True)
        with self.assertRaises(c.BranchCleanupError):
            with txn: pass
        txn, opt, first, second, graph, marker, guard = self.make()
        original = random.getstate()
        def fail_factory():
            opt.expression_only = True
            random.random()
            raise LookupError('enter')
        txn.guard_factory = fail_factory
        with self.assertRaises(LookupError): txn.__enter__()
        self.assertFalse(opt.expression_only)
        self.assertEqual(random.getstate(), original)

    def test_unowned_mutable_options_rejected(self):
        with self.assertRaises(TypeError):
            c.PlainOptionState([types.SimpleNamespace(unsafe=object())])


PARAMETERS = [('p', (5,)), ('q', (2, 3)), ('unused', (3,)), ('tail', ())]


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'store'
        self.g = (np.arange(8*15).reshape(8, 15)%17-8).astype(np.float32)/8
        self.g[:, 0] = 0  # active zero gradient still gets the existing momentum
        self.g[:, 11:14] = 0  # true None parameters must instead be skipped
        self.m = np.linspace(-.3, .4, 15, dtype=np.float64)
        self.v = np.linspace(.1, .8, 15, dtype=np.float64)
        self.adam = c.AdamReadout(.03125, .5, .75, .125, 2)

    def parts(self, row):
        return [row[:5].copy(), row[5:11].reshape(2, 3).copy(), None, row[14:].reshape(()).copy()]

    def writer(self, root=None, **kwargs):
        return c.GradientStoreWriter(root or self.root, PARAMETERS,
            max_vector_bytes=1000, max_total_bytes=30000, **kwargs)

    def fill(self):
        w = self.writer(block_coordinates=2)
        for name, row in zip(c.LABELS, self.g): w.write(name, self.parts(row))
        return w

    def reader(self, name, start, count):
        self.assertNotEqual(name, 'unused')
        offset = {'p': 0, 'q': 5, 'tail': 14}[name]+start
        return self.m[offset:offset+count], self.v[offset:offset+count], 2

    def reference(self):
        # Full small matrix and scalar math.fsum; separate from the chunk reducer.
        g = self.g.astype(np.float64)
        estimates = np.stack([(g[2*k]+g[2*k+1])/2 for k in range(4)] +
                             [(g[0]+g[2])/2, (g[4]+g[6])/2])
        norm = [math.sqrt(math.fsum(float(x*x) for x in row)) for row in estimates]
        scales = [min(1., .5/(n+1e-6)) for n in norm]
        ve = math.fsum(math.fsum((estimates[k,j]-math.fsum(estimates[:4,j])/4)**2
                                for k in range(4))/3 for j in range(15))
        vo = math.fsum(((g[2*k,j]-g[2*k+1,j])/2)**2/4 for j in range(15) for k in range(4))
        directions = np.zeros_like(estimates)
        for k in range(6):
            for j in list(range(11))+[14]:
                x = float(estimates[k,j])*scales[k]
                m = .5*float(self.m[j])+.5*x
                v = .75*float(self.v[j])+.25*x*x
                directions[k,j] = -.03125*(m/(1-.5**3))/(math.sqrt(v/(1-.75**3))+.125)
        av = math.fsum(math.fsum((directions[k,j]-math.fsum(directions[:4,j])/4)**2
                                for k in range(4))/3 for j in range(15))
        iv = math.fsum((directions[4,j]-directions[5,j])**2/2 for j in range(15))
        unorm = [math.sqrt(math.fsum(x*x for x in row)) for row in directions]
        self.assertTrue(np.any(directions[:,0] != 0))
        self.assertTrue(np.all(directions[:,11:14] == 0))
        return ve, vo, norm, scales, av, iv, unorm

    def test_stream_matches_independent_reference_and_chunk_boundaries(self):
        w = self.fill()
        m_before, v_before = self.m.copy(), self.v.copy()
        ve, vo, norms, scales, av, iv, unorms = self.reference()
        for block in (2, 4, 262144):
            with self.subTest(block=block):
                result = c.streamed_readout(self.root, w.layout_digest, self.reader, self.adam, block_coordinates=block)
                self.assertAlmostEqual(result['raw']['V_even_sample'], ve, places=12)
                self.assertAlmostEqual(result['raw']['V_odd_sample'], vo, places=12)
                for field, expected in [('averaged_gradient_L2', norms), ('clipping_scales', scales)]:
                    np.testing.assert_allclose(list(result[field].values()), expected, rtol=1e-13)
                self.assertAlmostEqual(result['Adam_formula']['candidate_sample_trace_variance'], av, places=15)
                self.assertAlmostEqual(result['Adam_formula']['independent_control_sample_trace_variance'], iv, places=15)
                np.testing.assert_allclose(list(result['Adam_formula']['L2'].values()), unorms, rtol=1e-13)
                self.assertEqual(result['verified_gradient_content_passes'], 2)
                self.assertEqual(result['None_parameter_names'], ['unused'])
                self.assertEqual(result['optimizer_updates'], 0)
                self.assertFalse(result['quality_admission'])
                self.assertFalse(result['direction_vectors_exported'])
        np.testing.assert_array_equal(self.m, m_before); np.testing.assert_array_equal(self.v, v_before)

    def test_zero_vectors_ratios_are_undefined(self):
        self.g[:] = 0; self.m[:] = 0
        w = self.fill()
        result = c.streamed_readout(self.root, w.layout_digest, self.reader, self.adam)
        self.assertIsNone(result['raw']['antithetic_over_independent'])
        self.assertIsNone(result['Adam_formula']['candidate_over_control'])

    def test_no_overwrite_or_path_labels(self):
        w = self.writer()
        w.write(c.LABELS[0], self.parts(self.g[0]))
        with self.assertRaises(FileExistsError): w.write(c.LABELS[0], self.parts(self.g[0]))
        with self.assertRaises(ValueError): w.write('../escape', self.parts(self.g[0]))
        with self.assertRaises(FileExistsError): self.writer()

    def test_partial_bad_gradient_never_gets_completion_index(self):
        cases = []
        value = self.parts(self.g[0]); value[0] = value[0].astype(np.float64); cases.append(value)
        value = self.parts(self.g[0]); value[1] = value[1].reshape(6); cases.append(value)
        value = self.parts(self.g[0]); value[0][1] = np.nan; cases.append(value)
        cases += [self.parts(self.g[0])[:2], self.parts(self.g[0])+[None], [None]*4]
        for i, parts in enumerate(cases):
            with self.subTest(case=i):
                w = self.writer(Path(self.temp.name)/f'bad{i}')
                with self.assertRaises(ValueError): w.write(c.LABELS[0], parts)
                self.assertFalse((w.root/(c.LABELS[0]+'.json')).exists())

    def test_none_mask_drift_and_quota(self):
        w = self.writer()
        w.write(c.LABELS[0], self.parts(self.g[0]))
        drift = self.parts(self.g[1]); drift[2] = np.zeros(3, np.float32)
        with self.assertRaises(ValueError): w.write(c.LABELS[1], drift)
        self.assertFalse((w.root/(c.LABELS[1]+'.json')).exists())
        with self.assertRaises(ValueError):
            c.GradientStoreWriter(Path(self.temp.name)/'quota', PARAMETERS, max_vector_bytes=59, max_total_bytes=1000)
        other = self.writer(Path(self.temp.name)/'total')
        other.max_total = other.written+12
        with self.assertRaises(ValueError): other.write(c.LABELS[0], self.parts(self.g[0]))
        self.assertFalse((other.root/(c.LABELS[0]+'.json')).exists())

    def test_truncated_or_tampered_content_is_rejected(self):
        w = self.fill()
        path = self.root/(c.LABELS[0]+'.fp32.bin')
        original = path.read_bytes()
        path.write_bytes(original[:-4])
        with self.assertRaises(ValueError): c.streamed_readout(self.root, w.layout_digest, self.reader, self.adam)
        changed = bytearray(original); changed[7] ^= 1
        path.write_bytes(changed)
        with self.assertRaises(ValueError): c.streamed_readout(self.root, w.layout_digest, self.reader, self.adam)

    def test_second_pass_tampering_is_rejected(self):
        w = self.fill()
        mutated = False
        def mutate(name, start, count):
            nonlocal mutated
            if not mutated:
                mutated = True
                path = self.root/(c.LABELS[-1]+'.fp32.bin')
                raw = bytearray(path.read_bytes()); raw[-2] ^= 1; path.write_bytes(raw)
            return self.reader(name, start, count)
        with self.assertRaises(ValueError):
            c.streamed_readout(self.root, w.layout_digest, mutate, self.adam, block_coordinates=2)

    def test_bad_moments_layout_and_config_rejected(self):
        w = self.fill()
        with self.assertRaises(ValueError): c.streamed_readout(self.root, '0'*64, self.reader, self.adam)
        for bad in ('step', 'negative', 'shape', 'nan'):
            def reader(name, start, count):
                m, v, step = self.reader(name, start, count)
                if bad == 'step': step = 1
                if bad == 'negative': v = -v
                if bad == 'shape': m = m[:, None]
                if bad == 'nan': m = m+np.nan
                return m, v, step
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                c.streamed_readout(self.root, w.layout_digest, reader, self.adam)
        with self.assertRaises(ValueError): c.AdamReadout(.1, .9, .999, 1e-8, 2, weight_decay=.01).validate()

    def test_real_launcher_remains_unavailable(self):
        with self.assertRaises(RuntimeError): c.run_real_observation()


if __name__ == '__main__':
    unittest.main()
