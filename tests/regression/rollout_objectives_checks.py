"""CPU synthetic checks of physical endpoint losses, with no model/optimizer."""
import json
import math
import unittest

import torch

from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
from utils import rollout_objectives as ro


class RolloutObjectivesChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.stats = dict(mean_axis_angle=torch.zeros(141, dtype=torch.float64),
                          std_axis_angle=torch.ones(141, dtype=torch.float64),
                          face_mean=torch.zeros(51, dtype=torch.float64),
                          face_std=torch.ones(51, dtype=torch.float64))

    def evaluate(self, prediction, target=None, **kwargs):
        args = dict(unit_kind='cold_start', dt=1/15, amplitude_block_frames=10, **self.stats)
        args.update(kwargs)
        if target is None:
            target = torch.zeros_like(prediction)
        return ro.compute_rollout_objectives(prediction, target, **args)

    def test_identity_has_zero_components_and_finite_individual_gradients(self):
        prediction = torch.zeros(1, 60, 192, dtype=torch.float64, requires_grad=True)
        report = self.evaluate(prediction)
        self.assertEqual(tuple(report['losses']), ro.COMPONENTS)
        for name, loss in report['losses'].items():
            self.assertEqual(float(loss), 0., name)
            gradient, = torch.autograd.grad(loss, prediction, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all(), name)
            self.assertEqual(float(gradient.abs().max()), 0., name)
        json.dumps(report['metrics'], allow_nan=False)
        self.assertNotIn('total_loss', report)

    def test_near_pi_and_exact_pi_pose_gradients_are_finite(self):
        for dtype in (torch.float32, torch.float64):
            for epsilon in (1e-5, 0., -1e-5):
                prediction = torch.zeros(1, 60, 192, dtype=dtype)
                prediction[..., :141:3] = math.pi - epsilon
                prediction.requires_grad_()
                report = self.evaluate(prediction)
                expected = (math.pi-abs(epsilon))**2
                self.assertAlmostEqual(float(report['losses']['gesture_pose']), expected,
                                       places=4 if dtype == torch.float32 else 10)
                for name, loss in report['losses'].items():
                    gradient, = torch.autograd.grad(loss, prediction, retain_graph=True)
                    self.assertTrue(torch.isfinite(gradient).all(), name)

    def test_physical_time_scaling_is_dt_to_minus_twice_order(self):
        prediction = torch.zeros(1, 60, 192, dtype=torch.float64)
        t = torch.arange(60, dtype=torch.float64) / 60
        polynomial = .02*t**3 + .03*t**2 + .04*t
        prediction[..., :141:3] = polynomial[None, :, None]
        prediction[..., 141:] = polynomial[None, :, None]
        first = self.evaluate(prediction, dt=.1)
        second = self.evaluate(prediction, dt=.2)
        for index, name in enumerate(ro.COMPONENTS):
            expected = 2**(-2*(index % 4))
            self.assertGreater(float(first['losses'][name]), 0.)
            self.assertAlmostEqual(float(second['losses'][name]/first['losses'][name]), expected, places=10)

    def test_seam_stencils_and_full_interior_partition(self):
        for kind, counts, seam_counts in (
                ('cold_start', [60, 59, 58, 57], [3, 3, 6, 9]),
                ('self_history', [40]*4, [4, 4, 8, 12])):
            for order in range(4):
                support = ro.rollout_support(kind, order)
                full, seam, interior = (support['masks'][key] for key in ('full', 'seam', 'interior'))
                self.assertEqual(int(full.sum()), counts[order])
                self.assertEqual(int(seam.sum()), seam_counts[order])
                self.assertFalse((seam & interior).any())
                self.assertTrue(torch.equal(full, seam | interior))
                endpoints = support['endpoints'][seam]-support['history_frames']
                if kind == 'self_history':
                    self.assertEqual(endpoints[:max(1, order)].tolist(), list(range(max(1, order))))
                    self.assertTrue((support['endpoints'][full] >= 20).all())

    def test_separate_histories_prevent_generated_history_fake_gt(self):
        prediction = torch.zeros(1, 40, 192, dtype=torch.float64)
        target = torch.zeros_like(prediction)
        ph = torch.zeros(1, 20, 192, dtype=torch.float64)
        th = torch.zeros_like(ph)
        # GT ends at coefficient 1, then its true future is zero. Generated
        # history/future are both zero. Their real entry velocities disagree.
        th[:, -1, 141:] = 1.
        actual = self.evaluate(prediction, target, unit_kind='self_history',
                               prediction_history=ph, target_history=th, dt=1.)
        false_label = self.evaluate(prediction, target, unit_kind='self_history',
                                    prediction_history=ph, target_history=ph, dt=1.)
        self.assertAlmostEqual(float(actual['losses']['face_velocity']), 1/40)
        self.assertEqual(float(actual['group_losses']['face_velocity']['interior']['face']), 0.)
        self.assertEqual(float(false_label['losses']['face_velocity']), 0.)
        self.assertGreater(float(actual['losses']['face_jerk']), 0.)

    def test_history_only_support_has_no_direct_loss_but_entry_gradients_remain(self):
        prediction = torch.zeros(1, 40, 192, dtype=torch.float64, requires_grad=True)
        ph = torch.zeros(1, 20, 192, dtype=torch.float64)
        ph[:, 0, 141:] = 9.  # Too old to affect any new-endpoint stencil.
        ph.requires_grad_()
        th = torch.zeros_like(ph, requires_grad=True)
        target = torch.zeros_like(prediction, requires_grad=True)
        report = self.evaluate(prediction, target, unit_kind='self_history',
                               prediction_history=ph, target_history=th)
        self.assertTrue(all(float(loss) == 0. for loss in report['losses'].values()))
        modified = ph.detach().clone(); modified[:, -1, 141:] = 1.; modified.requires_grad_()
        report = self.evaluate(prediction, target, unit_kind='self_history',
                               prediction_history=modified, target_history=th)
        gp, gh, gt, gth = torch.autograd.grad(report['losses']['face_velocity'],
                         (prediction, modified, target, th), allow_unused=True)
        self.assertGreater(float(gp[:, 0, 141:].abs().sum()), 0.)
        self.assertGreater(float(gh[:, -1, 141:].abs().sum()), 0.)
        self.assertEqual(float(gh[:, :-1].abs().sum()), 0.)
        self.assertIsNone(gt); self.assertIsNone(gth)

    def test_face_raw_scale_and_rotation_floor_are_distinct(self):
        prediction = torch.ones(1, 60, 192, dtype=torch.float64)
        prediction[..., 1:141:3] = 0.; prediction[..., 2:141:3] = 0.
        report = self.evaluate(prediction, std_axis_angle=torch.full((141,), .0001),
                               face_std=torch.full((51,), .0001))
        self.assertAlmostEqual(float(report['losses']['gesture_pose']), .01**2, places=12)
        self.assertAlmostEqual(float(report['losses']['face_reconstruction']), .0001**2, places=14)

    def test_groups_are_side_specific_and_face_mouth_vs_other(self):
        prediction = torch.zeros(1, 60, 192, dtype=torch.float64)
        left_arm = CANONICAL_SPINE_NECK_141_JOINTS.index('LArm')
        right_finger = CANONICAL_SPINE_NECK_141_JOINTS.index('RHandI1')
        prediction[..., 3*left_arm] = .2
        prediction[..., 3*right_finger] = .1
        prediction[..., 141+ro.FACIAL_CHANNELS.index('jawOpen')] = .3
        report = self.evaluate(prediction)
        gesture = report['group_losses']['gesture_pose']['full']
        face = report['group_losses']['face_reconstruction']['full']
        self.assertGreater(float(gesture['left_arm']), 0.)
        self.assertEqual(float(gesture['right_arm']), 0.)
        self.assertGreater(float(gesture['right_fingers']), 0.)
        self.assertEqual(float(gesture['left_fingers']), 0.)
        self.assertGreater(float(face['mouth_jaw']), 0.)
        self.assertEqual(float(face['other_face']), 0.)

    def test_amplitude_and_paired_seed_diagnostics_are_not_losses_or_thresholds(self):
        a = torch.zeros(1, 60, 192, dtype=torch.float64)
        b = a.clone(); b[:, :, 0] = torch.linspace(0., .3, 60); b[..., 141:] = .1
        report = self.evaluate(b)
        blocks = report['metrics']['amplitude']['prediction']
        self.assertEqual([(v['start'], v['stop']) for v in blocks], [(i, i+10) for i in range(0, 60, 10)])
        self.assertGreater(blocks[0]['gesture_pairwise_rms_radians']['all'], 0.)
        self.assertGreater(report['metrics']['full_unit_amplitude']['prediction']['gesture_pairwise_rms_radians']['all'],
                           blocks[0]['gesture_pairwise_rms_radians']['all'])
        self.assertLess(blocks[0]['face_temporal_std_coefficients']['face'], 1e-15)
        paired = ro.paired_seed_diagnostics(a, b, **self.stats)
        self.assertGreater(paired['gesture_rms_radians']['all'], 0.)
        self.assertAlmostEqual(paired['face_rms_coefficients']['face'], .1)
        self.assertIsNone(paired['quality_thresholds'])
        json.dumps(paired, allow_nan=False)

    def test_empty_region_is_none_not_nan(self):
        support = {'masks': {'seam': torch.zeros(3, dtype=torch.bool)}}
        result = ro._summarize(torch.ones(1, 3, 1), support, {'face': (0,)})
        self.assertIsNone(result['seam']['face'])
        json.dumps(ro._scalars(result), allow_nan=False)

    def test_rejects_partial_units_missing_history_and_invalid_dt_or_stats(self):
        valid = torch.zeros(1, 60, 192, dtype=torch.float64)
        for dt in (0., -1., float('nan'), True):
            with self.assertRaises(ValueError): self.evaluate(valid, dt=dt)
        with self.assertRaises(ValueError): self.evaluate(valid[:, :30])
        with self.assertRaises(ValueError): self.evaluate(valid[:, :40], unit_kind='self_history')
        with self.assertRaises(ValueError): self.evaluate(valid, prediction_history=valid[:, :20])
        with self.assertRaises(ValueError): self.evaluate(valid, face_std=torch.zeros(51))
        with self.assertRaises(ValueError): self.evaluate(valid, mean_axis_angle=torch.zeros(47))


if __name__ == '__main__':
    unittest.main()
