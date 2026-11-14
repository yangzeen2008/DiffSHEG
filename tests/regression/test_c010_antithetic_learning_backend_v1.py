"""New dormant learning control/IO only, not a rerun of prior CPU semantics."""
from dataclasses import replace
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from assets import c010_antithetic_learning_backend_v1 as B
from utils.c010_antithetic_learning_cpu_v1 import BatchPlan


class Clock:
    def __init__(self): self.now = 0.
    def __call__(self): return self.now


class Runtime:
    synthetic_only = True

    def __init__(self, fail_vjp=None, fail_step=False, fail_close=False):
        self.fail_vjp, self.fail_step, self.fail_close = fail_vjp, fail_step, fail_close
        self.closed, self.positions = False, []
        self.live_graphs = self.max_live_graphs = 0

    def attach_counter(self, counter): self.counter = counter
    def begin_epoch(self, epoch): self.epoch = epoch
    def prepare_batch(self, positions): self.positions.append(list(positions))

    def paired_microbatch(self, draw, div, budget):
        for i in range(2):
            self.counter.begin_branch(i)
            self.live_graphs += 1
            self.max_live_graphs = max(self.max_live_graphs, self.live_graphs)
            try:
                self.counter.root()
                self.counter.vjp_start()
                if self.counter.vjp_attempts == self.fail_vjp:
                    raise RuntimeError('injected VJP failure')
                self.counter.vjp_end()
            finally:
                self.live_graphs -= 1
            self.counter.end_branch()
        self.counter.commit_pair()

    def optimizer_boundary(self, budget):
        self.counter.clip_start()
        self.counter.step_start()
        if self.fail_step:
            raise RuntimeError('injected step failure')
        self.counter.step_end()  # Pure counter transition; no optimizer exists.

    def checkpoint(self, arm, epoch, schedule, output):
        return output.json(arm+'/e%03d.stub.json'%epoch,
            dict(counter=self.counter.receipt(), cursor=schedule.cursor, synthetic=True))

    def close(self):
        self.closed = True
        if self.fail_close:
            raise RuntimeError('injected cleanup failure')


class BackendTests(unittest.TestCase):
    def make_budget(self, limits=None):
        clock = Clock()
        probe = lambda: dict(host_rss_bytes=0, cuda_allocated_bytes=0, cuda_reserved_bytes=0)
        return B.Budget(limits or B.Limits(), probe, started=0., clock=clock), clock

    def exercise(self, runtime, root):
        budget, _ = self.make_budget()
        output = B.OwnedOutput(root, budget)
        plan = BatchPlan(samples=7, batch_size=3, accumulation=2, epochs=(10,))
        return B.DisabledLearningBackend().exercise_cpu_fixture(runtime,
            arm='AT', plan=plan, orders=[list(range(7))], budget=budget, output=output)

    def test_new_driver_has_six_branch_slots_two_boundaries_and_one_clean_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Runtime()
            result = self.exercise(runtime, Path(tmp)/'owned')
            self.assertEqual(result['status'], 'PASS_CPU_FIXTURE_ONLY')
            c = result['counters']
            self.assertEqual((c['root_calls'], c['VJP_attempts'], c['VJPs_completed']), (6, 6, 6))
            self.assertEqual((c['clip_calls'], c['step_attempts'], c['steps_completed']), (2, 2, 2))
            self.assertEqual(c['actual_research_updates'], 0)
            self.assertEqual(c['counter_origin'], 'CPU_FIXTURE_ONLY')
            self.assertEqual(runtime.positions, [[0, 1, 2], [3, 4, 5], [6]])
            self.assertEqual(runtime.max_live_graphs, 1)
            self.assertEqual(runtime.live_graphs, 0)
            self.assertTrue(runtime.closed)
            self.assertEqual(len(result['clean_checkpoints']), 1)
            self.assertTrue(Path(result['clean_checkpoints'][0]['path']).exists())

    def test_failed_vjp_preserves_attempt_count_and_never_steps_or_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Runtime(fail_vjp=2)
            result = self.exercise(runtime, Path(tmp)/'owned')
            self.assertEqual(result['status'], 'STOP')
            c = result['counters']
            self.assertEqual((c['root_calls'], c['VJP_attempts'], c['VJPs_completed']), (2, 2, 1))
            self.assertEqual(c['step_attempts'], 0)
            self.assertEqual(result['clean_checkpoints'], [])
            self.assertFalse(result['automatic_retry'])
            self.assertTrue(runtime.closed)

    def test_partial_optimizer_failure_and_cleanup_error_both_remain_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.exercise(Runtime(fail_step=True, fail_close=True), Path(tmp)/'owned')
            self.assertEqual(result['status'], 'STOP')
            self.assertIn('step failure', result['error']['message'])
            self.assertIn('cleanup failure', result['cleanup_error']['message'])
            self.assertTrue(result['counters']['possible_partial_step'])
            self.assertEqual(result['counters']['steps_completed'], 0)
            self.assertEqual(result['clean_checkpoints'], [])
            self.assertEqual(result['queue'], [])

    def test_counter_rejects_clipping_live_graph_double_roots_and_checkpoint_before_clean_epoch(self):
        plan = BatchPlan(samples=2, batch_size=1, epochs=(10,))
        c = B.Counters(plan, synthetic=True)
        c.begin_pair(10, 0)
        c.begin_branch(0)
        with self.assertRaises(B.LearningStop): c.clip_start()
        c.root()
        with self.assertRaises(B.LearningStop): c.root()
        with self.assertRaises(B.LearningStop): c.clean_epoch(10)
        self.assertEqual(c.step_attempts, 0)

    def test_budget_stage_changes_never_extend_original_total_deadline(self):
        budget, clock = self.make_budget(replace(B.Limits(), total_seconds=10))
        budget.stage_start('I', 9)
        clock.now = 8
        budget.stage_start('AT', 9)
        self.assertEqual(budget.deadline, 10)
        self.assertEqual(budget.stage_deadline, 10)
        clock.now = 10
        with self.assertRaisesRegex(B.LearningStop, 'deadline'): budget.check()

    def test_budget_requires_actual_samples_and_stops_each_resource_cap(self):
        for key in ('host_rss_bytes', 'cuda_allocated_bytes', 'cuda_reserved_bytes'):
            with self.subTest(resource=key):
                limits = B.Limits()
                values = dict(host_rss_bytes=0, cuda_allocated_bytes=0, cuda_reserved_bytes=0)
                values[key] = getattr(limits, key)+1
                budget = B.Budget(limits, lambda: values, started=0., clock=Clock())
                with self.assertRaisesRegex(B.LearningStop, key): budget.check()

    def test_bounded_writer_rejects_before_excess_bytes_and_preserves_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget, _ = self.make_budget(replace(B.Limits(), checkpoint_bytes=5))
            output = B.OwnedOutput(Path(tmp)/'owned', budget)
            def serialize(stream):
                stream.write(b'1234')
                stream.write(b'56')
            with self.assertRaisesRegex(B.LearningStop, 'Per-file'):
                output.publish('AT/e010.tar', serialize, checkpoint=True)
            self.assertEqual((output.root/'AT/e010.tar.partial').read_bytes(), b'1234')
            self.assertFalse((output.root/'AT/e010.tar').exists())
            self.assertEqual(output.written, 4)
            self.assertTrue(output.failed)
            with self.assertRaisesRegex(B.LearningStop, 'no retry'):
                output.json('retry.json', {})

    def test_aggregate_quota_no_overwrite_and_no_path_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget, _ = self.make_budget(replace(B.Limits(), output_bytes=7))
            output = B.OwnedOutput(Path(tmp)/'owned', budget)
            output.publish('one.bin', lambda stream: stream.write(b'1234'))
            with self.assertRaisesRegex(B.LearningStop, 'overwrite'):
                output.publish('one.bin', lambda stream: stream.write(b'bad'))
            self.assertEqual((output.root/'one.bin').read_bytes(), b'1234')
            with self.assertRaisesRegex(B.LearningStop, 'outside'):
                output.publish('../escape.bin', lambda stream: stream.write(b'bad'))
            with self.assertRaisesRegex(B.LearningStop, 'Owned output'):
                output.publish('two.bin', lambda stream: stream.write(b'5678'))
            self.assertEqual(output.written, 4)
            self.assertFalse((Path(tmp)/'escape.bin').exists())

    def test_public_real_entry_stops_before_model_or_io_and_fixture_entry_rejects_real_runtime(self):
        backend = B.DisabledLearningBackend()
        with patch.object(B, 'PairSchedule', side_effect=AssertionError('Must not create schedule')):
            with self.assertRaisesRegex(B.LearningStop, 'DISABLED'):
                backend.run(training_authorized=True)
            runtime = Runtime()
            runtime.synthetic_only = False
            with self.assertRaisesRegex(B.LearningStop, 'CPU fixtures only'):
                backend.exercise_cpu_fixture(runtime, arm='I', plan=None, orders=None, budget=None, output=None)
        self.assertFalse(backend.describe()['execution_enabled'])
        self.assertNotIn('torch', sys.modules)

    def test_bound_original_clip_preserves_call_and_rejects_wrong_source(self):
        source = ('class DDPMTrainer_beat:\n @staticmethod\n def clip_norm(network_list):\n'
                  '  for network in network_list:\n'
                  '   clip_grad_norm_(network.parameters(), 0.5, error_if_nonfinite=True)\n')
        calls = []
        fn = B.compile_original_clip(source, hashlib.sha256(source.encode()).hexdigest(),
            {'clip_grad_norm_': lambda params, norm, **kw: calls.append((params, norm, kw))})
        class Network:
            def parameters(self): return ('synthetic_p',)
        fn([Network()])
        self.assertEqual(calls, [(('synthetic_p',), .5, {'error_if_nonfinite': True})])
        with self.assertRaisesRegex(B.LearningStop, 'source SHA'):
            B.compile_original_clip(source+'\n', hashlib.sha256(source.encode()).hexdigest(), {})


if __name__ == '__main__':
    unittest.main()
