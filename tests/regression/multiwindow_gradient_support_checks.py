"""Independent analytic guards for four-window Fourier gradient support."""

import math
import unittest

from assets.audit_v5_multiwindow_gradient_support import support_metrics


class MultiwindowGradientSupportChecks(unittest.TestCase):
    def test_full_forty_endpoint_low_modes_are_orthogonal(self):
        report = support_metrics(range(40))
        self.assertEqual(report["differentiable_endpoint_count"], 40)
        self.assertLess(report["first_second_low_bin_correlation"], 1e-12)
        self.assertAlmostEqual(report["dc_plus_two_bins_condition_number"], 1)

    def test_last_ten_endpoint_correlation_matches_dirichlet_kernel(self):
        report = support_metrics(range(30, 40))
        analytic = math.sin(10 * math.pi / 40) / (10 * math.sin(math.pi / 40))
        self.assertAlmostEqual(report["first_second_low_bin_correlation"], analytic)
        self.assertGreater(report["dc_plus_two_bins_condition_number"], 20)


if __name__ == "__main__":
    unittest.main()
