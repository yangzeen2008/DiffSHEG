"""Synthetic continuity guards for the read-only four-window train audit."""

import unittest

import numpy as np

from assets.audit_v5_multiwindow_training_units import consecutive, training_unit


def synthetic_window(index, global_motion, global_face, global_audio, global_feature):
    frame_start = index * 10
    audio_start = index * 10666
    feature_start = index * 33
    return {
        "index": index,
        "person": np.array([7]),
        "motion": global_motion[frame_start:frame_start + 34].copy(),
        "facial": global_face[frame_start:frame_start + 34].copy(),
        "audio": global_audio[audio_start:audio_start + 36266].copy(),
        "feature": global_feature[feature_start:feature_start + 113].copy(),
    }


class MultiwindowTrainingUnitChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        motion = np.broadcast_to(np.arange(64, dtype=np.float32)[:, None], (64, 141))
        face = np.broadcast_to(np.arange(64, dtype=np.float32)[:, None], (64, 51))
        audio = np.arange(4 * 10666 + 36266, dtype=np.float32)
        feature = np.broadcast_to(np.arange(4 * 33 + 113, dtype=np.float32)[:, None],
                                  (4 * 33 + 113, 1024))
        cls.windows = [synthetic_window(index, motion, face, audio, feature)
                       for index in range(4)]

    def test_exact_overlap_and_four_window_reconstruction(self):
        for left, right in zip(self.windows, self.windows[1:]):
            result = consecutive(left, right)
            self.assertTrue(result["all_required_contiguous"])
            self.assertEqual(result["raw_audio_step_samples"], 10666)
            self.assertEqual(result["best_hubert_step_frames"], 33)
        unit = training_unit(self.windows)
        self.assertEqual((unit["frames"], unit["known_prefix_frames"], unit["committed_frames"]),
                         (60, 20, 40))
        self.assertEqual(unit["motion_reconstruction_max_abs"], 0)
        self.assertEqual(unit["facial_reconstruction_max_abs"], 0)

    def test_motion_discontinuity_fails_contract(self):
        right = {**self.windows[1], "motion": self.windows[1]["motion"].copy()}
        right["motion"][0, 0] += 1
        self.assertFalse(consecutive(self.windows[0], right)["all_required_contiguous"])


if __name__ == "__main__":
    unittest.main()
