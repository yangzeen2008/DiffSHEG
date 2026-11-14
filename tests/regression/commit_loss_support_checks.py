"""Static v5 commit/lookahead loss-support contract checks."""

import unittest

from assets.audit_v5_commit_loss_support import inspect


class CommitLossSupportChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = inspect()

    def test_all_conditional_derivatives_include_four_discarded_frames(self):
        for row in self.report["conditional_derivative_support"].values():
            self.assertEqual(row["committed_endpoint_count"], 10)
            self.assertEqual(row["discarded_lookahead_endpoint_count"], 4)
            self.assertEqual(row["committed_weight_sum"], 38)
            self.assertEqual(row["lookahead_weight_sum"], 8)
            self.assertAlmostEqual(row["lookahead_weight_share_of_conditional_loss"], 8 / 46)

    def test_checkpoint_joint_weights_protect_arms_and_fingers(self):
        shares = self.report["joint_weight_share_of_mean_temporal_losses"]
        self.assertAlmostEqual(shares["arm8"], 36 / 75)
        self.assertAlmostEqual(shares["fingers36"], 36 / 75)
        self.assertAlmostEqual(shares["torso3"], 3 / 75)

    def test_ten_committed_frames_cannot_resolve_sub_one_hz_fft_bin(self):
        resolution = self.report["frequency_resolution_hz"]
        self.assertEqual(resolution["committed_10_frames"], 1.5)
        self.assertGreater(resolution["all_free_14_frames"], 1)


if __name__ == "__main__":
    unittest.main()
