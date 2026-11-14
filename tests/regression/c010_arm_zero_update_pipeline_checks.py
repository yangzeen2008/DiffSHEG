"""New zero-update wiring tests on synthetic fields and synthetic labels only."""
from pathlib import Path
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from utils import c010_arm_zero_update_pipeline as pipeline
from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor, make_noise_schedule


def load_fixture(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'tests/regression'/filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXECUTOR = load_fixture('c010_arm_dual_executor_checks.py', 'synthetic_executor_fixture')
METRICS = load_fixture('c010_arm_screen_metrics_checks.py', 'synthetic_metric_fixture')
IDENTITY = dict(clip='SYNTHETIC_LOCAL_ONLY', seed=701, source_speaker_id=0, window_indices=[0, 1, 2, 3])


class PipelineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        a, b = EXECUTOR.parents()
        cls.executor = ArmDualTrajectoryExecutor(a, b)
        cls.capture = cls.folder/'capture'
        cls.receipt = pipeline.capture_zero_update_case(cls.executor, EXECUTOR.inputs(), make_noise_schedule(1, 701),
            identity=IDENTITY, origin='synthetic_fixture', output_dir=cls.capture,
            deadline_monotonic=time.monotonic()+60)
        unused, target, statistics, source = METRICS.synthetic()
        cls.np = METRICS.producer._dependencies()['np']
        labels = dict(schema=pipeline.LABEL_SCHEMA, origin='synthetic_fixture', identity=IDENTITY,
                      target=target.tolist(), statistics={k: v.tolist() for k, v in statistics.items()}, source=source)
        cls.labels = cls.folder/'labels.json'
        cls.labels.write_text(json.dumps(labels), encoding='utf8')
        cls.score_dir = cls.folder/'scored'
        command = [sys.executable, '-B', '-X', 'utf8', str(ROOT/'utils/c010_arm_zero_update_pipeline.py'),
                   '--capture', str(cls.capture), '--labels', str(cls.labels), '--out', str(cls.score_dir)]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=40)
        if completed.returncode:
            raise RuntimeError(completed.stderr)
        cls.score = json.loads((cls.score_dir/'pipeline_receipt_v1.json').read_text('utf8'))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_complete_actual_synthetic_capture_is_honestly_zero_update(self):
        self.assertEqual(self.receipt['status'], 'COMPLETE_ZERO_UPDATE_CAPTURE')
        self.assertEqual(self.receipt['attempted_field_calls'], dict(reference=800, candidate=800))
        self.assertEqual(self.receipt['optimizer_updates'], 0)
        self.assertIsNone(self.receipt['endpoint_update'])
        self.assertFalse(self.receipt['actual_parent_checkpoint_verified'])
        self.assertEqual(self.receipt['executor_counts']['stage_protected_values'], 4569600)
        self.assertEqual(self.receipt['recomputed_protection']['history_values_recomputed'], 10080)
        self.assertFalse(self.receipt['recomputed_protection']['stage_comparisons_independently_recomputed'])

    def test_actual_capture_to_fresh_CPU_metrics_to_gate_never_passes(self):
        self.assertEqual(self.score['status'], 'SYNTHETIC_ZERO_UPDATE_PIPELINE_ONLY')
        self.assertEqual(self.score['strict_gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')
        self.assertEqual(self.score['scoring_model_calls'], 0)
        self.assertFalse(self.score['training_enabled'])
        metrics = json.loads((self.score_dir/'paired_metrics_v1.json').read_text('utf8'))
        self.assertEqual(metrics['actual_case_count'], 1)
        self.assertEqual(metrics['actual_optimizer_updates'], 0)
        for name in ('baseline', 'candidate'):
            case = metrics['cases'][0][name]
            self.assertEqual(tuple(len(case[k]) for k in ('native173', 'self_motion', 'segment_errors', 'world_hand_errors')),
                             (173, 72, 64, 52))
        payload = json.loads((self.score_dir/'non_admission_gate_input_v1.json').read_text('utf8'))
        self.assertIsNone(payload['parent_checkpoint_sha256'])
        self.assertIsNone(payload['motion_cache_id'])
        self.assertIsNone(payload['runtime']['endpoint_update'])
        self.assertFalse(payload['runtime']['candidate_full_history_gradient'])

    def test_tampered_raw_capture_rejected_before_scoring(self):
        folder = self.folder/'tampered_bytes'
        shutil.copytree(self.capture, folder)
        path = folder/'capture_arrays_v1.npz'
        raw = bytearray(path.read_bytes()); raw[-1] ^= 1; path.write_bytes(raw)
        with self.assertRaises(pipeline.gate.EvidenceError):
            pipeline.score_zero_update_capture(folder, self.labels, self.folder/'should_not_score')
        self.assertFalse((self.folder/'should_not_score').exists())

    def test_hash_updated_but_protected_value_corrupted_is_still_rejected(self):
        folder = self.folder/'bad_protected'
        shutil.copytree(self.capture, folder)
        arrays = pipeline._read_capture_arrays(folder/'capture_arrays_v1.npz', self.np)
        arrays['candidate_committed'][0, 0, 0] += 1
        # Keep stitch internally consistent, so this specifically tests
        # protected equality rather than merely a mismatched commit/window.
        arrays['candidate_window_0'][0, 0, 0] += 1
        self.np.savez(folder/'capture_arrays_v1.npz', **arrays)
        manifest = json.loads((folder/'capture_manifest_v1.json').read_text('utf8'))
        manifest['arrays_binding'] = pipeline._file_binding(folder/'capture_arrays_v1.npz')
        (folder/'capture_manifest_v1.json').write_text(json.dumps(manifest), encoding='utf8')
        with self.assertRaises(pipeline.gate.EvidenceError):
            pipeline.score_zero_update_capture(folder, self.labels, self.folder/'no_protection_score')

    def test_cannot_relabel_capture_as_eight_updates(self):
        folder = self.folder/'wrong_endpoint'
        shutil.copytree(self.capture, folder)
        path = folder/'capture_manifest_v1.json'
        manifest = json.loads(path.read_text('utf8')); manifest['endpoint_update'] = 8
        path.write_text(json.dumps(manifest), encoding='utf8')
        with self.assertRaises(pipeline.gate.EvidenceError):
            pipeline.score_zero_update_capture(folder, self.labels, self.folder/'no_step8_score')

    def test_live_stage_counter_mismatch_is_not_accepted_as_evidence(self):
        folder = self.folder/'wrong_live_counter'
        shutil.copytree(self.capture, folder)
        path = folder/'capture_manifest_v1.json'
        manifest = json.loads(path.read_text('utf8'))
        manifest['executor_counts']['stage_protected_values'] = 1
        path.write_text(json.dumps(manifest), encoding='utf8')
        with self.assertRaises(pipeline.gate.EvidenceError):
            pipeline.score_zero_update_capture(folder, self.labels, self.folder/'no_counter_score')

    def test_label_identity_and_origin_must_match(self):
        for name in ('identity', 'origin'):
            labels = json.loads(self.labels.read_text('utf8'))
            if name == 'identity': labels[name]['seed'] += 1
            else: labels[name] = 'prospective_capture'
            path = self.folder/('wrong_'+name+'.json'); path.write_text(json.dumps(labels), encoding='utf8')
            with self.assertRaises(pipeline.gate.EvidenceError):
                pipeline.score_zero_update_capture(self.capture, path, self.folder/('no_'+name+'_score'))

    def test_partial_failure_counts_real_attempts_and_cleans_hooks(self):
        a, b = EXECUTOR.parents(); b.damage = 'buffer'
        executor = ArmDualTrajectoryExecutor(a, b)
        folder = self.folder/'partial_failure'
        with self.assertRaises((ValueError, RuntimeError)):
            pipeline.capture_zero_update_case(executor, EXECUTOR.inputs(), make_noise_schedule(1, 701),
                identity=IDENTITY, origin='synthetic_fixture', output_dir=folder,
                deadline_monotonic=time.monotonic()+60)
        failed = json.loads((folder/'capture_failure_v1.json').read_text('utf8'))
        self.assertEqual(failed['attempted_field_calls'], dict(reference=4, candidate=1))
        self.assertFalse((folder/'capture_manifest_v1.json').exists())
        self.assertFalse(a._forward_pre_hooks or b._forward_pre_hooks or b.encoder_ges.out._forward_hooks)
        with self.assertRaises(FileNotFoundError):
            pipeline.score_zero_update_capture(folder, self.labels, self.folder/'partial_score')

    def test_wrong_noise_seed_rejected_before_any_field(self):
        a, b = EXECUTOR.parents(); executor = ArmDualTrajectoryExecutor(a, b)
        folder = self.folder/'wrong_noise'
        with self.assertRaises(pipeline.gate.EvidenceError):
            pipeline.capture_zero_update_case(executor, EXECUTOR.inputs(), make_noise_schedule(1, 702),
                identity=IDENTITY, origin='synthetic_fixture', output_dir=folder,
                deadline_monotonic=time.monotonic()+60)
        failed = json.loads((folder/'capture_failure_v1.json').read_text('utf8'))
        self.assertEqual(failed['attempted_field_calls'], dict(reference=0, candidate=0))

    def test_exclusive_outputs_and_no_GT_capture_argument(self):
        with self.assertRaises(FileExistsError):
            pipeline.capture_zero_update_case(self.executor, EXECUTOR.inputs(), make_noise_schedule(1, 701),
                identity=IDENTITY, origin='synthetic_fixture', output_dir=self.capture,
                deadline_monotonic=time.monotonic()+60)
        with self.assertRaises(TypeError):
            pipeline.capture_zero_update_case(self.executor, EXECUTOR.inputs(), make_noise_schedule(1, 701),
                identity=IDENTITY, origin='synthetic_fixture', output_dir=self.folder/'gt_sidechannel',
                deadline_monotonic=time.monotonic()+60, target=torch.zeros(1, 60, 192))


if __name__ == '__main__':
    program = unittest.main(verbosity=2, exit=False)
    print(json.dumps(dict(status='SYNTHETIC_ZERO_UPDATE_WIRING_TESTS', tests=program.result.testsRun,
        synthetic_field_calls=EXECUTOR.TinyJoint.total_calls, real_E9_model_calls=0, optimizer_steps=0, backward_calls=0)))
    sys.exit(0 if program.result.wasSuccessful() else 1)
