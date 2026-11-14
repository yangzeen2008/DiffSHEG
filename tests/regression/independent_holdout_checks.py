"""Representation and seam guards for outcome-blind GT holdout analysis."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from assets import analyze_v5_independent_holdout_gt as holdout


class IndependentHoldoutChecks(unittest.TestCase):
    def test_joint_groups_partition_canonical_layout(self):
        self.assertEqual(len(holdout.NAMES), 47)
        self.assertEqual((len(holdout.ARM), len(holdout.FINGERS), len(holdout.TORSO)), (8, 36, 3))
        self.assertEqual(set(holdout.ARM + holdout.FINGERS + holdout.TORSO), set(range(47)))

    def test_commit_boundary_impulse_is_seam_not_interior(self):
        angles = np.arange(200, dtype=float) * .01
        angles[10:] += .3
        rotvec = np.zeros((200, 47, 3), dtype=float)
        rotvec[:, :, 0] = angles[:, None]
        matrices = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(200, 47, 3, 3)
        report = holdout.derivative_groups(matrices, holdout.ARM)
        self.assertLess(report["interior_jerk_component_rms_deg_per_frame3"], 1e-8)
        self.assertGreater(report["seam_jerk_component_rms_deg_per_frame3"], 1)
        self.assertGreater(report["seam_step_vector_max_deg_per_frame"], 15)

    def test_physical_spectrum_is_finite_and_parseval_checked(self):
        angles = .2 * np.sin(2 * np.pi * 2 * np.arange(200) / 15)
        rotvec = np.zeros((200, 47, 3), dtype=float)
        rotvec[:, :, 1] = angles[:, None]
        matrices = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(200, 47, 3, 3)
        report = holdout.metrics(matrices, holdout.FINGERS)
        bands = report["velocity_band_variance_deg2_per_frame2"]
        self.assertGreater(bands["1_to_3_hz"], bands["3_to_7_5_hz"])
        self.assertGreater(report["velocity_component_rms_deg_per_frame"], 0)


if __name__ == "__main__":
    unittest.main()
