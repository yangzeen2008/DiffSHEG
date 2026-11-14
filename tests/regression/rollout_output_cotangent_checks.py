"""CPU controls for exact frozen output gradients; no model/CUDA/checkpoint."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from assets import audit_v5_rollout_output_cotangents as audit


ROOT = Path(__file__).resolve().parents[2]


class OutputCotangentChecks(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch('torch.load', side_effect=AssertionError('Checkpoint forbidden')))
        self.stack.enter_context(patch('torch.cuda.init', side_effect=AssertionError('CUDA forbidden')))
        self.stack.enter_context(patch('torch.cuda._lazy_init', side_effect=AssertionError('CUDA forbidden')))
        self.old_threads = torch.get_num_threads()
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertEqual(torch.get_num_threads(), self.old_threads)

    def formula(self):
        original = json.loads((ROOT / audit.PROTOCOL_REL).parent.joinpath('base_e162/base_e161/protocol.json').read_text())
        return audit.private_formula(ROOT, original['source_bindings'], lambda: None)[0]

    def arrays(self):
        rng = np.random.default_rng(531)
        prediction = rng.normal(0, .02, (1, 60, 192)).astype('float32')
        target = rng.normal(0, .02, (1, 60, 192)).astype('float32')
        stats = {'aa_mean': np.zeros(141, 'float32'), 'aa_std': np.ones(141, 'float32'),
                 'face_mean': np.zeros(51, 'float32'), 'face_std': np.ones(51, 'float32')}
        return prediction, target, stats

    def copied_inputs_root(self):
        temporary = tempfile.TemporaryDirectory(prefix='e163_output_identity_')
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        destination = root / audit.PROTOCOL_REL
        destination.parent.mkdir(parents=True)
        for rel in ('protocol.json', 'base_e162/protocol.json', 'base_e162/base_e161/protocol.json'):
            target = destination.parent / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile((ROOT / audit.PROTOCOL_REL).parent / rel, target)
        return root, destination.parent / 'base_e162/base_e161/inputs.npz'

    def test_exact_formula_uses_private_dependencies_without_shared_package_changes(self):
        before = {key: value for key, value in sys.modules.items() if key == 'datasets' or key.startswith('datasets.')}
        compute = self.formula()
        self.assertEqual(compute.__name__, 'compute_rollout_objectives')
        after = {key: value for key, value in sys.modules.items() if key == 'datasets' or key.startswith('datasets.')}
        self.assertEqual(after, before)
        self.assertFalse(any(key == 'models' or key.startswith('models.') for key in sys.modules))

    def test_ten_existing_output_vjps_preserve_leaf_and_lifecycle_and_reference_direction(self):
        compute = self.formula()
        real_grad = torch.autograd.grad
        captured = []
        def observed(loss, inputs, **kwargs):
            captured.append((inputs, kwargs))
            return real_grad(loss, inputs, **kwargs)
        with patch('torch.autograd.grad', side_effect=observed):
            result, arrays = audit.output_vjps(*self.arrays(), compute, lambda: None)
        self.assertEqual(result['counts'], {'output_vjps': 10, 'parameter_vjps': 0, 'field_calls': 0})
        self.assertEqual([kwargs['retain_graph'] for _, kwargs in captured], [True] * 9 + [False])
        leaf = captured[0][0][0]
        self.assertTrue(leaf.is_leaf)
        self.assertIsNone(leaf.grad)
        self.assertTrue(all(inputs == (leaf,) and not kwargs['create_graph'] for inputs, kwargs in captured))
        self.assertTrue(result['combined_repeat']['bitwise_equal'])
        self.assertEqual(result['reference_ordered_sum_vs_combined']['reference_direction'], 'first_argument')
        reconstructed = torch.from_numpy(arrays['endpoint_' + audit.COMPONENTS[0]]).clone().mul_(.125)
        for name in audit.COMPONENTS[1:]:
            reconstructed.add_(torch.from_numpy(arrays['endpoint_' + name]), alpha=.125)
        self.assertTrue(np.array_equal(reconstructed.numpy().view('uint8'), arrays['reference_ordered_sum'].view('uint8')))
        self.assertLess(sum(value.nbytes for value in arrays.values()), 1 << 20)

    def test_input_npz_sha_rejects_before_array_loading_or_vjp(self):
        root, inputs = self.copied_inputs_root()
        inputs.write_bytes(b'CHANGED_INPUT')
        with patch.object(audit.np, 'load', side_effect=AssertionError('Unbound array must not load')) as load:
            with self.assertRaisesRegex(ValueError, 'Input NPZ SHA'):
                audit.audit(root)
        load.assert_not_called()

    def test_manifest_sha_rejects_before_paired_array_loading(self):
        root, inputs = self.copied_inputs_root()
        shutil.copyfile((ROOT / audit.PROTOCOL_REL).parent / 'base_e162/base_e161/inputs.npz', inputs)
        manifest = root / audit.MANIFEST_REL
        manifest.parent.mkdir(parents=True)
        manifest.write_text('{}', encoding='utf-8')
        with patch.object(audit.np, 'load', side_effect=AssertionError('Unbound array must not load')) as load:
            with self.assertRaisesRegex(ValueError, 'SHA differs'):
                audit.audit(root)
        load.assert_not_called()

    def test_shape_dtype_or_nonfinite_prediction_is_rejected(self):
        for array in (np.zeros((1, 59, 192), 'float32'), np.zeros((1, 60, 192), 'float64'),
                      np.full((1, 60, 192), np.nan, 'float32')):
            with self.subTest(shape=array.shape, dtype=str(array.dtype)), self.assertRaises(ValueError):
                audit.validate_prediction(array)

    def test_original_reference_directed_gate_is_not_symmetrized(self):
        small = torch.tensor([0.], dtype=torch.float32)
        big = torch.tensor([1.00005e-6], dtype=torch.float32)
        self.assertFalse(audit.compare(small, big)['matches'])
        self.assertTrue(audit.compare(big, small)['matches'])

    def test_resource_stop_prevents_remaining_vjps_and_export(self):
        compute = self.formula()
        count = 0
        failure = MemoryError('synthetic RSS stop')
        def check():
            nonlocal count
            count += 1
            if count >= 3:
                raise failure
        with patch('torch.autograd.grad', wraps=torch.autograd.grad) as grad:
            with self.assertRaises(MemoryError) as caught:
                audit.output_vjps(*self.arrays(), compute, check)
        self.assertIs(caught.exception, failure)
        self.assertEqual(grad.call_count, 1)
        with tempfile.TemporaryDirectory() as directory, patch.object(audit, 'audit', side_effect=failure):
            out = Path(directory) / 'not_complete.json'
            with self.assertRaises(MemoryError):
                audit.worker(out, Path(directory))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_no_overwrite_or_automatic_retry_before_parent_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / 'result.json'
            out.write_bytes(b'KEEP')
            with patch.object(audit.subprocess, 'Popen') as process:
                with self.assertRaisesRegex(ValueError, 'Fresh confined'):
                    audit.main(['--root', str(root), '--out', str(out)])
            process.assert_not_called()
            self.assertEqual(out.read_bytes(), b'KEEP')

    def test_project_model_import_is_rejected(self):
        with patch.dict(sys.modules, {'models.fake': ModuleType('models.fake')}):
            with self.assertRaisesRegex(ValueError, 'model/trainer import'):
                audit.assert_cpu_only()

    def test_bound_metadata_sha_rejects_without_reading_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bound.json'
            path.write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'SHA differs'):
                audit.read_bound(path, 'f' * 64, lambda: None)
            self.assertEqual(audit.read_bound(path, hashlib.sha256(b'{}').hexdigest(), lambda: None), {})


if __name__ == '__main__':
    unittest.main(verbosity=2)
