"""Lightweight invariants for fixed-chain facial GT guardrail measurements."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "assets"))
import analyze_v5_independent_holdout_expression_gt as audit
import evaluate_v5_independent_expression_guardrail as gate


class IndependentExpressionGuardrailChecks(unittest.TestCase):
    @staticmethod
    def synthetic_gt():
        time = np.arange(200, dtype=float)
        signals = np.stack([
            0.4 + 0.1 * np.sin(2 * np.pi * time / (17 + index % 7))
            for index in range(51)], axis=-1)
        return np.broadcast_to(signals, (8, 200, 51)).copy()

    def test_channel_partition_matches_existing_arkit_map(self):
        path = ROOT / "assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json"
        channel_map = json.loads(path.read_text(encoding="utf-8"))
        sources = tuple(item["source"] for item in
                        sorted(channel_map["channels"], key=lambda item: item["index"]))
        self.assertEqual(audit.NAMES, sources)
        self.assertEqual(len(audit.GROUPS["all51"]), 51)
        self.assertEqual(len(audit.GROUPS["jawOpen"]), 1)
        self.assertEqual(set(audit.GROUPS["mouth_jaw"]) &
                         set(audit.GROUPS["upper_face"]), set())
        self.assertEqual(set(audit.GROUPS["mouth_jaw"]) |
                         set(audit.GROUPS["upper_face"]), set(range(51)))

    def test_synthetic_boundary_change_is_seam_only(self):
        _, seam = audit.derivative_masks()
        raw = np.maximum(np.arange(200, dtype=float) - 10, 0).reshape(200, 1)
        jerk = np.diff(np.diff(raw, axis=0), n=2, axis=0)
        self.assertTrue(np.any(np.abs(jerk[seam]) > 0))
        self.assertEqual(float(np.max(np.abs(jerk[~seam]))), 0.0)
        report = audit.group_metrics(raw, (0,))
        self.assertGreater(report["seam_jerk_rms_coefficient_per_frame3"], 0)
        self.assertEqual(report["interior_jerk_rms_coefficient_per_frame3"], 0.0)

    def test_raw_linear_motion_has_zero_jerk(self):
        raw = (0.1 + 0.002 * np.arange(200, dtype=float)).reshape(200, 1)
        report = audit.group_metrics(raw, (0,))
        self.assertAlmostEqual(report["velocity_rms_coefficient_per_frame"], 0.002)
        self.assertLess(report["interior_jerk_rms_coefficient_per_frame3"], 1e-12)
        self.assertLess(report["seam_jerk_rms_coefficient_per_frame3"], 1e-12)

    def test_identical_pure_output_passes_numeric_only(self):
        gt = self.synthetic_gt()
        report = gate.evaluate(gt, gt, gt)
        self.assertTrue(report["numeric_gate_pass"])
        self.assertEqual(report["status"], "NUMERIC_ONLY_NEEDS_VISUAL")
        self.assertEqual(len(report["checks"]), 10)

    def test_flattened_mouth_fails_dynamic_gate(self):
        gt = self.synthetic_gt()
        candidate = gt.copy()
        candidate[..., audit.GROUPS["mouth_jaw"]] = 0.4
        report = gate.evaluate(gt, candidate, gt)
        self.assertFalse(report["numeric_gate_pass"])
        self.assertFalse(report["checks"]["velocity_mouth_jaw"])

    def test_invalid_shape_fails_closed(self):
        gt = self.synthetic_gt()
        with self.assertRaises(ValueError):
            gate.evaluate(gt[:4], gt, gt)


if __name__ == "__main__":
    unittest.main()
