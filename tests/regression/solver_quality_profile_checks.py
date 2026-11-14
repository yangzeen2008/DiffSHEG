"""Synthetic E165 geometry, pairing, identity and publication controls only."""
from __future__ import annotations

import ast
import copy
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from assets import analyze_v5_solver_quality_profile as audit


class SolverQualityProfileChecks(unittest.TestCase):
    def fixture(self):
        temp = tempfile.TemporaryDirectory(prefix="e165_synthetic_")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        paths = {key: root / value for key, value in audit.ARTIFACT_PATHS.items()}
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        output = np.zeros((4, 3, 12, 34, 192), dtype="float32")
        for si in (1, 2):
            output[:, si, :, 20:30, 0] = np.linspace(.001, .01, 10) * si
            output[:, si, :, 20:30, 141] = np.linspace(.01, .1, 10) * si
        np.savez_compressed(paths["paired_outputs"], output=output, steps=audit.STEPS, offsets=audit.OFFSETS)
        rollout = np.zeros((12, 16, 34, 192), dtype="float32")
        np.savez_compressed(paths["rollouts"], generated=rollout, target=rollout,
                            face_mean=np.zeros(51), face_std=np.ones(51))
        np.save(paths["axis_angle_mean"], np.zeros(141))
        np.save(paths["axis_angle_std"], np.ones(141))
        selected = [{"clip": "synthetic_" + str(i), "speaker": i // 3, "split": "fit"} for i in range(12)]
        audit.exclusive_json(paths["e114_protocol"], {"experiment": "E114", "selected_clips": selected})
        audit.exclusive_json(paths["e114_run"], {"status": "COMPLETE_PENDING_ANALYSIS", "batched_calls": 16,
                  "parameter_updates": 0, "model_unchanged": True, "rollouts_sha256": audit.digest(paths["rollouts"])})
        old_bindings = {audit.ARTIFACT_PATHS[key]: audit.digest(paths[key]) for key in
                        ("e114_protocol", "e114_run", "rollouts", "axis_angle_mean", "axis_angle_std")}
        audit.exclusive_json(paths["e115_protocol"], {"experiment": "E115", "steps_order": list(audit.STEPS),
                              "offsets": list(audit.OFFSETS), "input_hashes": old_bindings,
                              "checkpoint": {"sha256": audit.CHECKPOINT_SHA, "model_sha256": audit.MODEL_SHA}})
        audit.exclusive_json(paths["e115_run"], {"status": "COMPLETE_PENDING_ANALYSIS", "batched_calls": 12,
                  "parameter_updates": 0, "model_unchanged": True,
                  "paired_outputs_sha256": audit.digest(paths["paired_outputs"])})
        source_hashes = {}
        for relative in ("assets/analyze_v5_solver_quality_profile.py", "tests/regression/solver_quality_profile_checks.py"):
            dest = root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(audit.ROOT / relative, dest)
            source_hashes[relative] = audit.digest(dest)
        face = audit.FACE_NAMES
        p = {"schema": audit.SCHEMA, "experiment": "E165", "diagnostic_only": True,
             "training_authorized": False, "read_sealed_holdout": False, "output_dir": audit.OUT_REL,
             "steps_order": list(audit.STEPS), "offsets": list(audit.OFFSETS), "sampling_hz": 15,
             "ratio_denominator_epsilon": 1e-12, "joint_names": list(audit.JOINT_NAMES), "face_names": list(face),
             "face_groups": {"all": list(range(51)), "brow": list(range(5)),
                             "mouth_jaw": [i for i, name in enumerate(face) if name.startswith(("mouth", "jaw"))],
                             "jaw_open": [24], "upper_face": [i for i, name in enumerate(face) if not name.startswith(("mouth", "jaw"))]},
             "checkpoint_identity": {"epoch": 14, "condition": "low_lr", "sha256": audit.CHECKPOINT_SHA,
                                     "model_sha256": audit.MODEL_SHA},
             "historical_source_drift": [{"note": "synthetic old source drift explicitly recorded"}],
             "limits": {"wall_seconds": 30, "rss_bytes": 2 << 30, "export_bytes": 16 << 20,
                        "model_calls": 0, "parameter_updates": 0},
             "artifacts": dict(audit.ARTIFACT_PATHS), "source_hashes": source_hashes,
             "input_hashes": {audit.ARTIFACT_PATHS[key]: audit.digest(path) for key, path in paths.items()}}
        protocol = root / audit.OUT_REL / "protocol.json"
        protocol.parent.mkdir(parents=True)
        audit.exclusive_json(protocol, p)
        return root, p, protocol, paths, output

    def test_vector_rms_is_norm_not_coordinate_rms(self):
        self.assertAlmostEqual(audit.rms(np.ones((4, 2, 3)), vectors=True), np.sqrt(3))
        self.assertEqual(audit.rms(np.ones((4, 2, 3))), 1)

    def test_known_constant_angular_velocity_and_amplitude(self):
        rotvec = np.zeros((1, 34, 1, 3))
        rotvec[0, :, 0, 2] = np.arange(34) * .01
        features = audit.rotation_features(rotvec)
        np.testing.assert_allclose(features["velocity"][..., 2], .15, atol=1e-13)
        np.testing.assert_allclose(features["jerk"], 0, atol=1e-11)
        np.testing.assert_allclose(features["amplitude"][0, :, 0, 2], np.arange(10) * .01, atol=1e-14)
        self.assertAlmostEqual(audit.rms(features["velocity"], True), .15)

    def test_cubic_commuting_rotation_has_known_jerk(self):
        rotvec = np.zeros((1, 34, 1, 3))
        rotvec[0, :, 0, 2] = 1e-6 * np.arange(34) ** 3
        jerk = audit.rotation_features(rotvec)["jerk"]
        np.testing.assert_allclose(jerk[..., 2], 6e-6 * 15 ** 3, atol=2e-12)
        np.testing.assert_allclose(jerk[..., :2], 0, atol=1e-14)

    def test_2pi_equivalent_rotvec_representation_preserves_geometry(self):
        a = np.zeros((1, 34, 1, 3))
        a[0, :, 0, 2] = .005 * np.arange(34)
        b = a.copy()
        b[0, 1::2, 0, 2] += 2 * np.pi
        left, right = audit.rotation_features(a), audit.rotation_features(b)
        np.testing.assert_allclose(audit.relative_log(left["quaternion"], right["quaternion"]), 0, atol=2e-15)
        for key in ("velocity", "jerk", "amplitude"):
            np.testing.assert_allclose(left[key], right[key], atol=1e-10)

    def test_jerk_seam_and_interior_use_correct_endpoints(self):
        face = np.zeros((1, 34, 1))
        face[0, 20, 0] = 1
        feature = audit.face_features(face)
        np.testing.assert_array_equal(feature["jerk"][0, :4, 0], np.array([1, -3, 3, -1]) * 15 ** 3)
        truth = audit.face_features(np.zeros_like(face))
        values = audit.feature_metrics(feature, truth, [0], [0], False, feature["position"],
                                       feature["position"], 1e-12)
        self.assertAlmostEqual(values["jerk_seam_pred_rms"], np.sqrt(19 / 3) * 15 ** 3)
        self.assertAlmostEqual(values["jerk_interior_pred_rms"], np.sqrt(1 / 7) * 15 ** 3)
        rotation = np.zeros((1, 34, 1, 3))
        rotation[0, 20, 0, 2] = 1e-4
        np.testing.assert_allclose(audit.rotation_features(rotation)["jerk"][0, :4, 0, 2],
                                   np.array([1, -3, 3, -1]) * 1e-4 * 15 ** 3, atol=1e-14)

    def test_windows_are_differentiated_independently(self):
        face = np.zeros((2, 34, 1))
        face[1] = 1e8
        features = audit.face_features(face)
        self.assertTrue(np.all(features["velocity"] == 0))
        self.assertTrue(np.all(features["jerk"] == 0))
        self.assertTrue(np.all(features["amplitude"] == 0))

    def test_zero_gt_ratios_are_null_with_raw_finite_values(self):
        pred = audit.face_features(np.arange(34)[None, :, None].astype(float))
        gt = audit.face_features(np.zeros((1, 34, 1)))
        metrics = audit.feature_metrics(pred, gt, [0], [0], False, pred["position"], pred["position"], 1e-12)
        self.assertIsNone(metrics["velocity_ratio_to_gt"])
        self.assertGreater(metrics["velocity_pred_rms"], 0)
        self.assertEqual(metrics["velocity_gt_rms"], 0)
        self.assertIsNone(metrics["amplitude_ratio_to_gt"])
        json.dumps(metrics, allow_nan=False)
        self.assertIsNone(audit.safe_ratio(2, 1e-13))
        self.assertEqual(audit.safe_ratio(2, 2), 1)

    def test_nonfinite_values_fail_instead_of_hidden_null(self):
        with self.assertRaises(audit.AuditFailure):
            audit.rms(np.array([np.nan]))
        with self.assertRaises(audit.AuditFailure):
            audit.safe_ratio(np.inf, 0)

    def test_pooled_rms_does_not_average_window_rms(self):
        face = np.zeros((2, 34, 1))
        face[1, 20:30] = 4
        pred, gt = audit.face_features(face), audit.face_features(np.zeros_like(face))
        values = audit.feature_metrics(pred, gt, [0], [0, 1], False, pred["position"], pred["position"], 1e-12)
        self.assertAlmostEqual(values["position_rmse"], np.sqrt(8))
        self.assertNotEqual(values["position_rmse"], 2)

    def test_shape_replay_and_history_checks(self):
        root, p, _, paths, output = self.fixture()
        audit.validate_protocol(p, root)
        loaded = audit.load_inputs(p, root, lambda: None)
        self.assertEqual(loaded[0].shape, (4, 3, 12, 34, 192))
        self.assertEqual(loaded[-1]["replay_50_max_abs"], 0)
        output[0, 1, 0, 0, 0] = 2e-6
        np.savez_compressed(paths["paired_outputs"], output=output, steps=audit.STEPS, offsets=audit.OFFSETS)
        with self.assertRaisesRegex(audit.AuditFailure, "fixed history"):
            audit.load_inputs(p, root, lambda: None)
        output[0, 1, 0, 0, 0] = 0
        output[0, 0, 0, 20, 0] = 2e-5
        np.savez_compressed(paths["paired_outputs"], output=output, steps=audit.STEPS, offsets=audit.OFFSETS)
        with self.assertRaisesRegex(audit.AuditFailure, "replay"):
            audit.load_inputs(p, root, lambda: None)
        np.savez_compressed(paths["paired_outputs"], output=output[..., :191], steps=audit.STEPS, offsets=audit.OFFSETS)
        with self.assertRaisesRegex(audit.AuditFailure, "paired shape"):
            audit.load_inputs(p, root, lambda: None)

    def test_bound_shape_hash_and_semantic_protocol_fail_closed(self):
        root, p, _, paths, _ = self.fixture()
        for key, value in (("steps_order", [25, 50, 100]), ("offsets", [1, 5, 10, 14]),
                           ("sampling_hz", 30), ("ratio_denominator_epsilon", 1e-6)):
            changed = copy.deepcopy(p)
            changed[key] = value
            with self.assertRaises(audit.AuditFailure):
                audit.validate_protocol(changed, root)
        changed = copy.deepcopy(p)
        changed["joint_names"][0:2] = changed["joint_names"][1::-1]
        with self.assertRaisesRegex(audit.AuditFailure, "layout"):
            audit.validate_protocol(changed, root)
        changed = copy.deepcopy(p)
        changed["face_groups"]["mouth_jaw"] = [24]
        with self.assertRaisesRegex(audit.AuditFailure, "face groups"):
            audit.validate_protocol(changed, root)
        with paths["paired_outputs"].open("ab") as stream:
            stream.write(b"sha_negative_control")
        with self.assertRaisesRegex(audit.AuditFailure, "SHA mismatch"):
            audit.validate_protocol(p, root)

    def test_forbidden_import_is_detected_without_importing_model(self):
        with patch.dict(sys.modules, {"torch": object()}):
            with self.assertRaisesRegex(audit.AuditFailure, "import forbidden"):
                audit.no_model_imports()
        tree = ast.parse(Path(audit.__file__).read_text(encoding="utf-8"))
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        self.assertFalse(any(name and name.split(".")[0] in {"torch", "models", "datasets", "trainers"} for name in imports))

    def test_full_synthetic_profile_and_publication_fit_budget(self):
        root, _, protocol, _, _ = self.fixture()
        out = protocol.parent
        stage = out / "pending_cpu_v1"
        stage.mkdir()
        receipt = audit.analyze_to_stage(protocol, stage, root)
        summary = audit.read_json(stage / "summary.json")
        self.assertEqual(len(summary["by_clip"]), 12)
        self.assertEqual(len(summary["by_speaker"]), 4)
        self.assertEqual(len(summary["by_window"]), 48)
        self.assertEqual(summary["analytic_nfe"], {"50": 200, "25": 100, "100": 400})
        self.assertEqual(summary["groups"]["joint_groups"]["fingers36"], sorted(
            summary["groups"]["joint_groups"]["left_fingers18"] + summary["groups"]["joint_groups"]["right_fingers18"]))
        self.assertEqual(summary["by_clip"][0]["n_windows"], 4)
        self.assertEqual(summary["by_speaker"][0]["n_windows"], 12)
        self.assertIn("serialization_seconds", receipt["phase_seconds"])
        total = sum(path.stat().st_size for path in stage.iterdir())
        self.assertLess(total, 16 << 20)
        print(json.dumps({"synthetic_profile_export_bytes": total, "synthetic_worker_seconds": receipt["worker_seconds"],
                          "synthetic_peak_rss_bytes": receipt["observed_peak_rss_bytes"], "real_archived_inputs_read": False}))
        with (stage / "profile.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 65 * 3 * 10)
        self.assertEqual(rows[0]["velocity_ratio_to_gt"], "")
        completion = audit.publish(stage, out, {"synthetic": True, **receipt})
        self.assertTrue((out / "completion.json").exists())
        self.assertFalse(completion["quality_admission"])
        self.assertEqual(completion["artifact_sha256"]["summary.json"], audit.digest(out / "summary.json"))
        with self.assertRaises(audit.AuditFailure):
            audit.publish(stage, out, {})

    def test_failure_has_no_complete_publication_and_no_overwrite(self):
        root, _, protocol, paths, _ = self.fixture()
        stage = protocol.parent / "pending_cpu_v1"
        stage.mkdir()
        with paths["axis_angle_mean"].open("ab") as stream:
            stream.write(b"bad")
        with self.assertRaises(audit.AuditFailure):
            audit.analyze_to_stage(protocol, stage, root)
        self.assertFalse((protocol.parent / "completion.json").exists())
        self.assertFalse((stage / "summary.json").exists())
        for name in (*audit.OUTPUTS, "analysis_started.json", "failure.json"):
            with tempfile.TemporaryDirectory() as temporary:
                out = Path(temporary)
                (out / name).write_text("existing", encoding="utf-8")
                with self.assertRaises(audit.AuditFailure):
                    audit.preflight_outputs(out)
                self.assertEqual((out / name).read_text(), "existing")

    def test_publication_deadline_failure_cannot_publish_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            stage = out / "stage"
            stage.mkdir()
            for name in audit.OUTPUTS[:-1]:
                (stage / name).write_text("synthetic", encoding="utf-8")
            def stop():
                raise audit.AuditFailure("resource stopped")
            with self.assertRaises(audit.AuditFailure):
                audit.publish(stage, out, {}, stop)
            self.assertFalse((out / "completion.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
