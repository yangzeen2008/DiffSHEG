"""New paired-learning CPU semantics only. No Torch, model, optimizer or data."""
import copy
import random
import sys
import unittest
from unittest.mock import patch

import numpy as np

from utils import c010_antithetic_learning_cpu_v1 as C


class Fixture:
    synthetic_only = True
    buffer_shapes = {'running_mean': (1,), 'num_batches_tracked': ()}
    aux_names = ('options', 'graph')

    def __init__(self, fail_on=None, parameter_change=False, undeclared=False):
        self.buffers = dict(running_mean=np.zeros(1, np.float32),
                            num_batches_tracked=np.array(0, np.int64))
        self.aux = dict(options={'flag': 'entry'}, graph=None)
        self.rng = np.random.Generator(np.random.PCG64(9))
        self.parameter = 7
        self.calls, self.fail_on = [], fail_on
        self.parameter_change, self.undeclared = parameter_change, undeclared
        self.restored_keys = []

    def seed_other(self, seed):
        self.rng = np.random.Generator(np.random.PCG64(seed))

    def snapshot_mutable(self):
        return dict(buffers=self.buffers, other_rng=self.rng.bit_generator.state, aux=self.aux)

    def restore_mutable(self, snapshot):
        self.restored_keys.append(set(snapshot))
        self.buffers = copy.deepcopy(snapshot['buffers'])
        self.rng.bit_generator.state = copy.deepcopy(snapshot['other_rng'])
        self.aux = copy.deepcopy(snapshot['aux'])

    def parameter_token(self):
        return self.parameter

    def evaluate(self, noise, times):
        dropout = float(self.rng.random())
        self.calls.append(dict(start_count=int(self.buffers['num_batches_tracked']),
            start_mean=self.buffers['running_mean'].copy(), dropout=dropout,
            noise=noise.copy(), times=times.copy()))
        self.buffers['running_mean'][:] = np.float32(noise.mean())
        self.buffers['num_batches_tracked'][...] += 1
        self.aux['graph'] = 'fixture temporary'
        self.aux['options']['flag'] = 'branch'
        if self.undeclared:
            self.buffers['extra'] = np.ones(1, np.float32)
        if self.parameter_change:
            self.parameter += 1
        if self.fail_on == len(self.calls):
            raise RuntimeError('injected branch failure')
        return {'p': np.array([noise.mean()+dropout], np.float32)}


class LearningCPUTests(unittest.TestCase):
    def test_schedule_common_streams_exact_opposites_and_no_global_rng(self):
        before_np, before_py = np.random.get_state(), random.getstate()
        plan = C.BatchPlan(samples=5, batch_size=3, epochs=(10,))
        independent = C.PairSchedule('I', plan, frames=2, channels=3)
        antithetic = C.PairSchedule('AT', plan, frames=2, channels=3)
        control_start = C._digest(antithetic.streams['independent_second_endpoint'].bit_generator.state)
        previous = None
        for index in range(2):
            a, b = independent.next(10, index), antithetic.next(10, index)
            np.testing.assert_array_equal(a.first, b.first)
            np.testing.assert_array_equal(b.second, -b.first)
            np.testing.assert_array_equal(a.times, b.times)
            self.assertEqual(a.other_seed, b.other_seed)
            self.assertFalse(np.array_equal(a.second, b.second))
            self.assertFalse(b.first.flags.writeable)
            self.assertTrue(((b.times >= 0) & (b.times < 1)).all())
            self.assertNotEqual(previous, b.receipt['times_sha256'])
            previous = b.receipt['times_sha256']
        self.assertEqual(control_start, C._digest(antithetic.streams['independent_second_endpoint'].bit_generator.state))
        self.assertNotEqual(control_start, C._digest(independent.streams['independent_second_endpoint'].bit_generator.state))
        after_np = np.random.get_state()
        np.testing.assert_array_equal(before_np[1], after_np[1])
        self.assertEqual(before_np[0], after_np[0])
        self.assertEqual(before_np[2:], after_np[2:])
        self.assertEqual(before_py, random.getstate())
        with self.assertRaises(C.CPUStop):
            antithetic.next(10, 1)
        self.assertTrue(antithetic.failed)

    def test_default_1505_microbatch_schedule_emits_exact_755_slots(self):
        plan = C.BatchPlan()
        schedule = C.PairSchedule('AT', plan, frames=1, channels=1)
        accumulator = C.PairAccumulator({'p': (1,)}, plan)
        visits = 0
        for epoch in plan.epochs:
            for micro in range(plan.batches):
                draw = schedule.next(epoch, micro)
                size, div, boundary = plan.micro(epoch, micro)
                self.assertEqual(len(draw.times), size)
                visits += size
                accumulator.begin(epoch, micro, size)
                accumulator.add_branch(0, {'p': np.array([2.], np.float32)})
                accumulator.add_branch(1, {'p': np.array([6.], np.float32)})
                if boundary:
                    result, receipt = accumulator.take_update()
                    self.assertAlmostEqual(receipt['norm_before_clip'], 4.)
                    self.assertAlmostEqual(float(result['p'][0]), .5, places=6)
                if micro == 300:
                    self.assertEqual((size, div, boundary), (68, 1., True))
        receipt = accumulator.verify_complete()
        self.assertEqual(visits, 192340)
        self.assertEqual(receipt['synthetic_gradient_returns'], 3010)
        self.assertEqual(receipt['emitted_update_slots'], 755)
        self.assertEqual(receipt['clip_calls'], 755)
        self.assertEqual(receipt['real_optimizer_updates'], 0)
        self.assertNotIn('torch', sys.modules)

    def test_partial_group_is_sample_weighted_not_mean_of_microbatches(self):
        plan = C.BatchPlan(samples=5, batch_size=3, accumulation=2, epochs=(10,))
        accumulator = C.PairAccumulator({'p': (1,)}, plan)
        accumulator.begin(10, 0, 3)
        accumulator.add_branch(0, {'p': np.array([2.], np.float32)})
        accumulator.add_branch(1, {'p': np.array([4.], np.float32)})
        self.assertEqual(accumulator.phase, 'IDLE')
        accumulator.begin(10, 1, 2)
        accumulator.add_branch(0, {'p': np.array([10.], np.float32)})
        accumulator.add_branch(1, {'p': np.array([14.], np.float32)})
        _, receipt = accumulator.take_update()
        self.assertAlmostEqual(receipt['norm_before_clip'], (3*3+2*12)/5, places=5)
        accumulator.verify_complete()

    def test_large_opposite_gradients_cancel_before_any_clipping(self):
        plan = C.BatchPlan(samples=1, batch_size=1, epochs=(10,))
        accumulator = C.PairAccumulator({'p': (2,)}, plan)
        accumulator.begin(10, 0, 1)
        accumulator.add_branch(0, {'p': np.array([100., 0.], np.float32)})
        accumulator.add_branch(1, {'p': np.array([-100., 2.], np.float32)})
        result, receipt = accumulator.take_update()
        self.assertEqual(receipt['norm_before_clip'], 1.)
        np.testing.assert_allclose(result['p'], [0., .5/(1+1e-6)], atol=1e-7)

    def test_early_clipping_wrong_order_and_invalid_returns_stop(self):
        plan = C.BatchPlan(samples=1, batch_size=1, epochs=(10,))
        invalid = [({}, 0), ({'p': np.array([np.nan], np.float32)}, 0),
            ({'p': np.zeros(2, np.float32)}, 0), ({'p': np.zeros(1)}, 0),
            ({'p': None}, 0), ({'p': np.zeros(1, np.float32)}, 1)]
        for gradients, branch in invalid:
            with self.subTest(gradients=gradients, branch=branch):
                a = C.PairAccumulator({'p': (1,)}, plan)
                a.begin(10, 0, 1)
                with self.assertRaises(C.CPUStop): a.add_branch(branch, gradients)
                self.assertEqual(a.phase, 'STOPPED')
                with self.assertRaises(C.CPUStop): a.begin(10, 0, 1)
        a = C.PairAccumulator({'p': (1,)}, plan)
        a.begin(10, 0, 1)
        a.add_branch(0, {'p': np.zeros(1, np.float32)})
        with self.assertRaises(C.CPUStop): a.take_update()
        self.assertEqual(a.clip_calls, 0)

    def test_first_buffer_and_rng_commit_once_aux_graph_restored(self):
        plan = C.BatchPlan(samples=2, batch_size=1, accumulation=2, epochs=(10,))
        schedule = C.PairSchedule('AT', plan, frames=2, channels=3)
        fixture, accumulator = Fixture(), C.PairAccumulator({'p': (1,)}, plan)
        for micro in range(2):
            draw = schedule.next(10, micro)
            receipt = C.run_synthetic_microbatch(fixture, draw, accumulator)
            first, second = fixture.calls[-2:]
            self.assertEqual(first['start_count'], micro)
            self.assertEqual(second['start_count'], micro)
            np.testing.assert_array_equal(first['start_mean'], second['start_mean'])
            self.assertEqual(first['dropout'], second['dropout'])
            self.assertEqual(int(fixture.buffers['num_batches_tracked']), micro+1)
            np.testing.assert_array_equal(fixture.buffers['running_mean'], [draw.first.mean()])
            expected_rng = np.random.Generator(np.random.PCG64(draw.other_seed))
            expected_rng.random()
            self.assertEqual(fixture.rng.bit_generator.state, expected_rng.bit_generator.state)
            self.assertEqual(fixture.aux, dict(options={'flag': 'entry'}, graph=None))
            self.assertEqual(fixture.parameter, 7)
            self.assertTrue(receipt['first_buffers_committed'])
        self.assertTrue(all(keys == {'buffers', 'other_rng', 'aux'} for keys in fixture.restored_keys))
        accumulator.take_update()
        accumulator.verify_complete()

    def test_second_branch_failure_rolls_back_mutable_state_and_poisons_accumulator(self):
        plan = C.BatchPlan(samples=1, batch_size=1, epochs=(10,))
        fixture, accumulator = Fixture(fail_on=2), C.PairAccumulator({'p': (1,)}, plan)
        draw = C.PairSchedule('AT', plan, frames=1, channels=2).next(10, 0)
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            C.run_synthetic_microbatch(fixture, draw, accumulator)
        self.assertEqual(int(fixture.buffers['num_batches_tracked']), 0)
        self.assertEqual(fixture.aux['graph'], None)
        expected_rng = np.random.Generator(np.random.PCG64(draw.other_seed))
        self.assertEqual(fixture.rng.bit_generator.state, expected_rng.bit_generator.state)
        self.assertEqual(accumulator.phase, 'STOPPED')
        self.assertFalse(fixture.last_receipt['first_buffers_committed'])
        self.assertEqual(fixture.last_receipt['synthetic_branch_calls'], 2)
        self.assertEqual(fixture.last_receipt['synthetic_branches_completed'], 1)
        self.assertEqual(accumulator.clip_calls, 0)
        self.assertEqual(accumulator.branch_calls, 1)

    def test_parameter_mutation_is_detected_and_never_rolled_back(self):
        plan = C.BatchPlan(samples=1, batch_size=1, epochs=(10,))
        fixture, accumulator = Fixture(parameter_change=True), C.PairAccumulator({'p': (1,)}, plan)
        draw = C.PairSchedule('I', plan, frames=1, channels=2).next(10, 0)
        with self.assertRaisesRegex(C.CPUStop, 'Parameters changed'):
            C.run_synthetic_microbatch(fixture, draw, accumulator)
        self.assertEqual(fixture.parameter, 8)  # Synthetic token; no model parameter exists.
        self.assertEqual(int(fixture.buffers['num_batches_tracked']), 0)
        self.assertEqual(accumulator.phase, 'STOPPED')

    def test_unregistered_buffer_stops_and_real_adapter_cannot_dispatch(self):
        plan = C.BatchPlan(samples=1, batch_size=1, epochs=(10,))
        fixture, accumulator = Fixture(undeclared=True), C.PairAccumulator({'p': (1,)}, plan)
        draw = C.PairSchedule('AT', plan, frames=1, channels=2).next(10, 0)
        with self.assertRaisesRegex(C.CPUStop, 'Unregistered'):
            C.run_synthetic_microbatch(fixture, draw, accumulator)
        self.assertNotIn('extra', fixture.buffers)
        fixture.synthetic_only = False
        with self.assertRaisesRegex(C.CPUStop, 'not implemented'):
            C.run_synthetic_microbatch(fixture, draw, accumulator)

    def test_static_lifecycle_uses_metadata_and_never_allocates_arrays(self):
        with patch.object(C, '_np', side_effect=AssertionError('No array allocation')):
            result = C.static_lifecycle(156042224, 4194304, 1878148394)
        self.assertEqual(result['parameter_FP32_bytes'], 624168896)
        self.assertEqual(result['known_training_tensor_floor_bytes'], 3120844480)
        self.assertEqual(result['five_clean_epochs_two_arms_file_scenario_bytes'], 18781483940)
        self.assertFalse(result['certified_upper_bound'])
        self.assertIsNone(result['runtime_caps'])
        self.assertNotIn('torch', sys.modules)

    def test_silent_buffer_restore_failure_is_detected(self):
        class Broken(Fixture):
            def restore_mutable(self, snapshot):
                super().restore_mutable(snapshot)
                self.buffers['running_mean'][:] = 999
        plan = C.BatchPlan(samples=1, batch_size=1, epochs=(10,))
        fixture, accumulator = Broken(), C.PairAccumulator({'p': (1,)}, plan)
        draw = C.PairSchedule('I', plan, frames=1, channels=2).next(10, 0)
        with self.assertRaisesRegex(C.CPUStop, 'restoration mismatch'):
            C.run_synthetic_microbatch(fixture, draw, accumulator)
        self.assertEqual(len(fixture.calls), 1)
        self.assertEqual(accumulator.phase, 'STOPPED')
        self.assertTrue(fixture.last_receipt['cleanup_errors'])


if __name__ == '__main__':
    unittest.main()
