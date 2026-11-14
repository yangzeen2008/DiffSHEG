"""Synthetic geometry/math tests for the new CPU metric producer, no inference."""
from pathlib import Path
import copy
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils import c010_arm_screen_metrics as producer
from utils import c010_arm_screen_gate as gate


def synthetic():
    deps = producer._dependencies()
    np, names = deps['np'], deps['names']
    nodes = [dict(name='Root', parent=-1, offset=[0., 0., 0.])]
    index = {}
    for name in names:
        if name == 'Spine':
            parent, offset = 0, [0., 10., 0.]
        elif name in ('Neck', 'Neck1'):
            parent, offset = index['Spine' if name == 'Neck' else 'Neck'], [0., 10., 0.]
        elif name in ('RShoulder', 'LShoulder'):
            parent, offset = index['Spine'], [10. if name[0] == 'R' else -10., 0., 0.]
        elif name in ('RArm', 'LArm', 'RArm1', 'LArm1', 'RHand', 'LHand'):
            prior = {'Arm': 'Shoulder', 'Arm1': 'Arm', 'Hand': 'Arm1'}[name[1:]]
            parent, offset = index[name[0]+prior], [10. if name[0] == 'R' else -10., 0., 0.]
        else:
            parent, offset = index[name[0]+'Hand'], [2., 0., 0.]
        index[name] = len(nodes)
        nodes.append(dict(name=name, parent=parent, offset=offset))
    source = dict(nodes=nodes, joint_nodes=[index[n] for n in names], model_joint_order=list(names),
                  offset_unit='centimeter', root_policy='fixed_zero_unmodeled_identity')
    target = np.zeros((60, 192), dtype=np.float64)
    time = np.arange(60, dtype=float)
    target[:, :141].reshape(60, 47, 3)[:, :, 2] = (.05*np.sin(.2*time))[:, None]
    target[:, 141:] = (.1*np.sin(.17*time))[:, None]
    baseline = target.copy()
    baseline[:, :141].reshape(60, 47, 3)[:, :, 2] += (.15*(-1.)**time)[:, None]
    baseline[:, 141:] += (.15*(-1.)**time)[:, None]
    stats = dict(aa_mean=np.zeros(141), aa_std=np.ones(141), face_mean=np.zeros(51), face_std=np.ones(51))
    return baseline, target, stats, source


def measure(prediction, target, stats, source):
    return producer.produce(prediction, target, stats, source, conditions_sha256='2'*64, noise_sha256='3'*64)


class MetricChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline, cls.target, cls.stats, cls.source = synthetic()
        cls.perfect = measure(cls.target, cls.target, cls.stats, cls.source)
        cls.noisy = measure(cls.baseline, cls.target, cls.stats, cls.source)

    def test_full_fields_and_matching_nonstatic_motion(self):
        self.assertEqual(set(self.perfect['native173']), gate.native_fields())
        self.assertEqual(set(self.perfect['self_motion']), gate.self_fields())
        self.assertEqual(set(self.perfect['segment_errors']), gate.segment_fields())
        self.assertEqual(set(self.perfect['world_hand_errors']), gate.world_fields())
        self.assertEqual(max(self.perfect['segment_errors'].values()), 0.)
        self.assertEqual(max(self.perfect['world_hand_errors'].values()), 0.)
        value = self.perfect['self_motion']['gesture_velocity/full/left_arm']
        self.assertGreater(value['prediction_energy'], 0)
        self.assertEqual(value['prediction_energy'], value['target_energy'])

    def test_self_energy_is_not_target_difference(self):
        k = 'gesture_jerk/interior/right_arm'
        self.assertGreater(self.noisy['self_motion'][k]['prediction_energy'],
                           self.noisy['self_motion'][k]['target_energy'])
        self.assertGreater(self.noisy['native173']['component_mse/'+k], 0)

    def test_segment_partition_retains_entry_crossing_stencils(self):
        supports = self.noisy['measurement_definition']['segment_derivative_endpoints']
        for q, order in zip(gate.GESTURE_COMPONENTS, range(4)):
            first, later = supports[q]['first_0:30'], supports[q]['later_30:60']
            self.assertEqual(first, list(range(order, 30)))
            self.assertEqual(later, list(range(30, 60)))
            self.assertEqual(set(first) & set(later), set())
            self.assertEqual(sorted(first+later), list(range(order, 60)))

    def test_independent_single_axis_angular_velocity_and_jerk(self):
        np = producer._dependencies()['np']
        p = np.zeros_like(self.target)
        index = self.source['model_joint_order'].index('RArm')
        angle = .001*np.arange(60, dtype=float)**2
        p[:, index*3+2] = angle
        # Four joints in right_arm; only one moves. Adjacent increments stay below pi.
        result = measure(p, np.zeros_like(p), self.stats, self.source)
        expected_velocity = float(np.mean((np.diff(angle)*15)**2)/4)
        actual = result['self_motion']['gesture_velocity/full/right_arm']['prediction_energy']
        self.assertAlmostEqual(actual, expected_velocity, places=10)
        self.assertLess(result['self_motion']['gesture_jerk/full/right_arm']['prediction_energy'], 1e-15)

    def test_fixed_skeleton_geometry_and_cm_units(self):
        deps = producer._dependencies()
        np = deps['np']; zero = np.zeros((60, 47, 3))
        positions = deps['fk'](zero, self.source)[2]
        right = self.source['joint_nodes'][self.source['model_joint_order'].index('RHand')]
        left = self.source['joint_nodes'][self.source['model_joint_order'].index('LHand')]
        self.assertAlmostEqual(float(np.linalg.norm(positions[0, right]-positions[0, left])), .8)
        for joint in ('RightHand', 'LeftHand'):
            self.assertGreater(self.noisy['world_hand_errors']['position_RMS_error_cm/full/'+joint], 0.)

    def test_world_amplitude_unique_pairs_matches_manual_geometry(self):
        deps = producer._dependencies(); np = deps['np']
        positions = np.zeros((60, 47, 3))
        positions[:, 3, 2] = .02*np.arange(60)
        values = producer._world_errors(positions, np.zeros_like(positions), self.source, deps)
        p = deps['fk'](positions, self.source)[2]
        node = self.source['joint_nodes'][self.source['model_joint_order'].index('RHand')]
        d = [float(np.linalg.norm(p[i, node]-p[j, node])*100) for i in range(10) for j in range(i+1, 10)]
        expected = math.sqrt(sum(x*x for x in d)/45)
        self.assertAlmostEqual(values['pairwise_RMS_absolute_GT_error_cm/0:10/RightHand'], expected, places=12)

    def test_rotating_wrist_alone_does_not_move_the_wrist_origin(self):
        # Explicitly documents what these world metrics cannot establish:
        # finger landmark/hand orientation/contact quality is outside their scope.
        deps = producer._dependencies(); np = deps['np']
        p = np.zeros_like(self.target)
        index = self.source['model_joint_order'].index('RHand')
        p[:, index*3+2] = .3*np.sin(np.arange(60)*.3)
        result = measure(p, np.zeros_like(p), self.stats, self.source)
        self.assertEqual(max(result['world_hand_errors'].values()), 0.)
        self.assertGreater(result['native173']['component_mse/gesture_pose/full/right_arm'], 0.)

    def test_noisy_to_target_joint_gain_reaches_synthetic_gate_only(self):
        spec = importlib.util.spec_from_file_location('gate_fixture', ROOT/'tests/regression/c010_arm_screen_gate_checks.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        payload = module.fixture()
        for row in payload['cases']:
            row['baseline'] = self.noisy
            row['candidate'] = self.perfect
        result = gate.evaluate(payload, gate.load_protocol())
        self.assertEqual(result['status'], 'SYNTHETIC_TEST_ONLY')
        self.assertEqual(result['gate_decision'], 'DEVELOPMENT_SCREEN_PASS_ONLY')

    def test_bad_array_shape_nan_and_scales_fail(self):
        np = producer._dependencies()['np']
        for kind in ('shape', 'nan', 'face_std', 'aa_std'):
            p = self.target.copy(); stats = {k: v.copy() for k, v in self.stats.items()}
            if kind == 'shape': p = p[:59]
            elif kind == 'nan': p[0, 0] = np.nan
            elif kind == 'face_std': stats['face_std'][0] = 0
            else: stats['aa_std'][0] = -1
            with self.assertRaises(gate.EvidenceError): measure(p, self.target, stats, self.source)

    def test_bad_skeleton_order_units_or_layout_fail(self):
        for kind in ('parent', 'units', 'mapping', 'root', 'swapped_hand'):
            source = copy.deepcopy(self.source)
            if kind == 'parent': source['nodes'][1]['parent'] = 2
            elif kind == 'units': source['offset_unit'] = 'meter'
            elif kind == 'mapping': source['model_joint_order'][0] = 'Hips'
            elif kind == 'root': source['joint_nodes'][0] = 0
            else:
                a, b = [source['model_joint_order'].index(n) for n in ('RHand', 'LHand')]
                source['joint_nodes'][a], source['joint_nodes'][b] = source['joint_nodes'][b], source['joint_nodes'][a]
            with self.assertRaises(gate.EvidenceError): measure(self.target, self.target, self.stats, source)

    def test_statistics_std_floor_and_capture_identity(self):
        np = producer._dependencies()['np']
        p = np.zeros_like(self.target); p[:, 11] = .2*np.arange(60)
        a = {k: v.copy() for k, v in self.stats.items()}; a['aa_std'][:] = 0
        b = {k: v.copy() for k, v in a.items()}; b['aa_std'][:] = .01
        first, second = measure(p, p, a, self.source), measure(p, p, b, self.source)
        self.assertEqual(first['self_motion'], second['self_motion'])
        self.assertEqual(first['capture_sha256'], second['capture_sha256'])
        self.assertNotEqual(first['target_sha256'], second['target_sha256'])
        self.assertNotEqual(first['target_sha256'], self.perfect['target_sha256'])

    def test_cli_synthetic_only_and_exclusive_output(self):
        np = producer._dependencies()['np']
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder); bundle = folder/'case.npz'; meta = folder/'metadata.json'; out = folder/'metrics.json'
            np.savez(bundle, prediction=self.baseline, target=self.target, **self.stats)
            meta.write_text(json.dumps(dict(origin='synthetic_fixture', source=self.source,
                conditions_sha256='2'*64, noise_sha256='3'*64)), encoding='utf8')
            cmd = [sys.executable, '-B', '-X', 'utf8', str(ROOT/'utils/c010_arm_screen_metrics.py'),
                   '--bundle', str(bundle), '--metadata', str(meta), '--out', str(out)]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
            self.assertEqual(result.returncode, 0, result.stderr)
            packet = json.loads(out.read_text('utf8'))
            self.assertEqual(packet['status'], 'SYNTHETIC_METRICS_ONLY')
            self.assertFalse(packet['runtime_and_protection_receipts_created'])
            self.assertEqual(packet['metrics']['native173'], self.noisy['native173'])
            again = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(again.returncode, 0)

    def test_bundle_header_validation_before_array_load(self):
        import io
        import zipfile
        np = producer._dependencies()['np']
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'bad.npz'
            for bad_shape in (True, False):
                with zipfile.ZipFile(path, 'w') as z:
                    for name in ('prediction', 'target', *producer.STATS):
                        value = self.target if name in ('prediction', 'target') else self.stats[name]
                        if name == 'prediction':
                            value = value[:59] if bad_shape else np.array([object()], dtype=object)
                        data = io.BytesIO()
                        np.save(data, value, allow_pickle=True)
                        z.writestr(name+'.npy', data.getvalue())
                with self.assertRaises(gate.EvidenceError):
                    producer._load_bundle(path, np)


if __name__ == '__main__':
    unittest.main(verbosity=2)
