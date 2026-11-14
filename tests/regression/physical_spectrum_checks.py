"""Representation and frequency checks for the read-only v5 spectrum audit."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'assets'))
from analyze_v5_physical_motion_spectrum import (  # noqa: E402
    GROUPS, axis_angle_rotations, euler_rotations, metrics,
)


class PhysicalSpectrumChecks(unittest.TestCase):
    def test_axis_angle_and_exported_euler_decode_to_same_physical_rotation(self):
        degrees = np.linspace(-75, 75, 34)
        euler = np.zeros((34, 141), dtype=np.float64)
        axis_angle = np.zeros_like(euler)
        euler[:, 2] = degrees
        axis_angle[:, 2] = np.deg2rad(degrees)
        mean = np.zeros(141)
        std = np.ones(141)
        first = euler_rotations(euler, mean, std)
        second = axis_angle_rotations(axis_angle, mean, std)
        np.testing.assert_allclose(first, second, rtol=0, atol=1e-14)

    def test_so3_velocity_spectrum_distinguishes_low_from_high_frequency(self):
        def trajectory(cycles):
            velocity = 2 * np.sin(2 * np.pi * cycles * np.arange(199) / 199)
            angle = np.r_[0, np.cumsum(velocity)]
            matrices = np.tile(np.eye(3), (200, 47, 1, 1))
            z = Rotation.from_euler('z', angle, degrees=True).as_matrix()
            matrices[:, GROUPS['arm8']] = z[:, None]
            return matrices

        slow = metrics(trajectory(7), GROUPS['arm8'])
        fast = metrics(trajectory(53), GROUPS['arm8'])
        self.assertLess(slow['velocity_high_band_share'], .01)
        self.assertGreater(fast['velocity_high_band_share'], .99)
        self.assertAlmostEqual(slow['velocity_component_rms_deg_per_frame'],
                               fast['velocity_component_rms_deg_per_frame'], places=10)
        self.assertGreater(fast['jerk_component_rms_deg_per_frame3'],
                           5 * slow['jerk_component_rms_deg_per_frame3'])


if __name__ == '__main__':
    unittest.main()
