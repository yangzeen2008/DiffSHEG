"""Pure helper checks for exact replay capture; no dataset, GPU job, or training."""
import sys
import unittest
from pathlib import Path
import torch
import numpy as np
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'assets'))
from replay_local_v5_exact import cpu_copy, replace_prefix, tensor_digest, exported, physical_difference
from analyze_local_v5_exact import rotations, stage_metrics, physical_delta


class ExactReplayChecks(unittest.TestCase):
    def setUp(self):
        self.target = torch.full((1, 34, 192), 7.)
        self.prefix = {'gt': torch.full_like(self.target, 2.),
                       'outpainting_mask': torch.zeros_like(self.target, dtype=torch.bool)}
        self.prefix['outpainting_mask'][:, :20] = True

    def test_modalities_only_replace_known_frames(self):
        digest = tensor_digest(self.prefix)
        for mode in ('rolling', 'gt_gesture', 'gt_expression', 'gt_both'):
            output = replace_prefix(self.prefix, self.target, mode)
            self.assertTrue(torch.equal(output['gt'][:, 20:], self.prefix['gt'][:, 20:]))
            self.assertTrue(torch.equal(output['outpainting_mask'], self.prefix['outpainting_mask']))
            self.assertTrue((output['gt'][:, :20, :141] == (7 if mode in ('gt_gesture', 'gt_both') else 2)).all())
            self.assertTrue((output['gt'][:, :20, 141:] == (7 if mode in ('gt_expression', 'gt_both') else 2)).all())
        self.assertEqual(tensor_digest(self.prefix), digest)

    def test_copy_is_independent_and_rng_neutral(self):
        state = torch.get_rng_state()
        copied = cpu_copy(self.prefix)
        copied['gt'].zero_()
        self.assertTrue((self.prefix['gt'] == 2).all())
        tensor_digest(self.prefix)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_digest_binds_shape_and_values(self):
        self.assertNotEqual(tensor_digest(torch.ones(2, 3)), tensor_digest(torch.ones(3, 2)))
        self.assertNotEqual(tensor_digest(torch.ones(2, 3)), tensor_digest(torch.zeros(2, 3)))

    def test_unconditioned_prefix_never_receives_target(self):
        self.prefix['outpainting_mask'].zero_()
        self.assertTrue(torch.equal(replace_prefix(self.prefix, self.target, 'gt_both')['gt'], self.prefix['gt']))

    def test_physical_comparison_uses_effective_normalization(self):
        dataset = SimpleNamespace(motion_std=np.full(192, .01, dtype=np.float32),
            motion_mean=np.zeros(192, dtype=np.float32), std_pose=np.ones(141, dtype=np.float32),
            mean_pose=np.zeros(141, dtype=np.float32), std_pose_axis_angle=np.zeros(141))
        raw = torch.full((1, 34, 192), .5)
        pose, _ = exported(raw, dataset)
        self.assertLess(physical_difference(raw, pose, dataset), .001)

    def test_stage_interior_excludes_prefix_and_lookahead(self):
        raw = np.zeros((1, 34, 192))
        before = stage_metrics(rotations(raw, np.zeros(141), np.ones(141)))
        raw[:, :20] = .8
        raw[:, 30:] = -.8
        after = stage_metrics(rotations(raw, np.zeros(141), np.ones(141)))
        self.assertEqual(before['strict_interior_arm_jerk_rms'], after['strict_interior_arm_jerk_rms'])
        self.assertEqual(before['per_joint_interior_jerk_rms'], after['per_joint_interior_jerk_rms'])
        self.assertGreater(after['cross_boundary_arm_jerk_rms'], 0)

    def test_rotation_equivalence_not_axis_angle_component_difference(self):
        a = np.zeros((1, 34, 192)); b = a.copy()
        b[..., 0] = 2 * np.pi
        ra = rotations(a, np.zeros(141), np.ones(141))
        rb = rotations(b, np.zeros(141), np.ones(141))
        self.assertLess(physical_delta(ra, rb)['max_deg'], 1e-10)


if __name__ == '__main__':
    unittest.main()
