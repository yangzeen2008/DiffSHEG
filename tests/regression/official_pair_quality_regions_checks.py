"""Small synthetic controls for E166; never score the historical physical NPZ."""
from __future__ import annotations

import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("quality_regions_under_test", REPO / "assets/analyze_official_pair_quality_regions.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


class Fixture:
    """Production shapes, small compressed constants; all identities are real."""
    def __init__(self, root):
        self.root = Path(root)
        for source in M.SOURCES:
            target = self.root/source
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((REPO/source).read_bytes())
        self.joints = M.literal_names(self.root/"datasets/beat_bvh_layout.py", "CANONICAL_SPINE_NECK_141_JOINTS")
        self.faces = M.literal_names(self.root/"utils/deployment_contract.py", "FACIAL_CHANNELS")
        self.old_dir = self.root/"bvh_output/official_diffsheg/shared_speaker_replication_v1"
        self.old_dir.mkdir(parents=True)
        self.new_dir = self.root/M.OUT_DIR
        self.new_dir.mkdir(parents=True)
        self.npz = self.old_dir/"physical_outputs.npz"
        self.arrays = {}
        for key in M.expected_keys():
            dtype = np.float64 if key.startswith(("gt_", "official_")) else np.float32
            shape = (2, 180, 141 if key.endswith("_aa") else 51)
            self.arrays[key] = np.full(shape, 0 if key.endswith("_aa") else .5, dtype=dtype)
        self.save_arrays()
        self.selected = [{"clip": "synthetic_a", "speaker": 1}, {"clip": "synthetic_b", "speaker": 3}]
        self.paths = {"physical_outputs": self.npz}
        self.old = {"experiment": "E-149", "status": "FROZEN_BEFORE_NEW_MODEL_OUTPUTS",
                    "joint_names": self.joints, "seed_bases": list(M.SEEDS),
                    "sources": [{**row, "common_frames": 180, "source_start_frame15": 100} for row in self.selected]}
        self._history("historical_protocol", "protocol.json", self.old)
        self._history("historical_metrics", "metrics.json", {"status": "DESCRIPTIVE_COMPARISON_COMPLETE", "physical_outputs_sha256": digest(self.npz)})
        self._history("historical_verification", "verification.json", {"status": "PASS", "metrics_sha256": digest(self.paths["historical_metrics"]),
            "same_face_fm_models": True, "common_frames_per_clip": 180, "clips": 2, "seeds": 2, "models": 3})
        self._history("historical_independent_audit", "independent_metric_audit.json", {"status": "PASS", "facial_order_matches_official": True,
            "protocol_sha256": digest(self.paths["historical_protocol"]), "metrics_sha256": digest(self.paths["historical_metrics"])})
        self._history("historical_completion", "completion.json", {"status": "COMPLETE", "training_updates": 0,
            "sealed_or_reserved_outputs_read": False, "sha256": {self.paths[name].name: digest(self.paths[name]) for name in M.INPUTS[1:-1]}})
        self.protocol = {"schema": M.SCHEMA, "experiment": "E-166", "status": "FROZEN_CPU_PREPARED_NOT_EXECUTED",
            "inputs": {name: self.identity(path) for name, path in self.paths.items()},
            "source_hashes": {name: digest(self.root/name) for name in M.SOURCES},
            "joint_names": self.joints, "facial_names": self.faces, "selected_clips": self.selected,
            "models": list(M.MODELS), "seeds": list(M.SEEDS), "stages": M.STAGES,
            "pck_threshold_rad": .5, "coefficient_diagnostic_tolerance": .01,
            "resource_caps": dict(M.MAX_CAPS), "accepted": False, "scientific_passed": False,
            "training_authorized": False, "optimizer_updates": 0,
            "model_calls": 0, "read_sealed_holdout": False,
            "automatic_retry": False, "automatic_budget_extension": False}
        self.protocol_path = self.new_dir/"protocol.json"
        self.save_protocol()

    def _history(self, role, filename, value):
        target = self.old_dir/filename
        write_json(target, value)
        self.paths[role] = target

    def identity(self, path):
        return {"path": path.relative_to(self.root).as_posix(), "sha256": digest(path), "bytes": path.stat().st_size}

    def save_arrays(self):
        np.savez_compressed(self.npz, **self.arrays)

    def save_protocol(self):
        write_json(self.protocol_path, self.protocol)

    def rebind(self, role):
        self.protocol["inputs"][role] = self.identity(self.paths[role])
        self.save_protocol()


class FormulaChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.joints = M.literal_names(REPO/"datasets/beat_bvh_layout.py", "CANONICAL_SPINE_NECK_141_JOINTS")
        cls.faces = M.literal_names(REPO/"utils/deployment_contract.py", "FACIAL_CHANNELS")
        cls.pose, cls.face = M.groups_from_names(cls.joints, cls.faces)

    def budget(self):
        return M.Budget(clock=lambda: 0, rss=lambda: 1)

    def test_so3_wrap_equivalence_and_principal_angle(self):
        a = np.zeros((4, 3))
        b = np.zeros_like(a)
        b[:, 0] = [0, 2*np.pi, np.pi, 4*np.pi+.2]
        np.testing.assert_allclose(M.rotation_angles(a, b), [0, 0, np.pi, .2], atol=2e-14, rtol=0)
        a[:, 0] = [.7, -.2, 1.1, 2.4]
        b[:, 0] = a[:, 0]+2*np.pi
        self.assertLess(M.rotation_angles(a, b).max(), 2e-14)

    def test_pck_boundary_strict_no_tolerance(self):
        values = np.array([0, np.nextafter(.5, 0), .5, np.nextafter(.5, 1), np.pi])
        row = M.angular_statistics(values)
        self.assertEqual(row["pck_matched_count"], 2)
        self.assertEqual(row["pck_unmatched_count"], 3)
        self.assertEqual(row["pck_strict"], .4)

    def test_pose_rms_not_divided_by_three(self):
        row = M.angular_statistics(np.array([[.3, .4]]))
        self.assertAlmostEqual(row["pose_rms_deg"], np.rad2deg(np.sqrt((.3**2+.4**2)/2)), places=13)
        self.assertEqual(row["angle_sample_count"], 2)

    def test_groups_from_exact_names_and_partition(self):
        self.assertEqual([len(self.pose[k]) for k in self.pose], [47, 8, 36, 18, 18])
        self.assertEqual([len(self.face[k]) for k in self.face], [51, 24, 27, 1, 5])
        self.assertEqual(set(self.face["mouth_jaw"]) | set(self.face["upper_face"]), set(range(51)))
        self.assertFalse(set(self.face["mouth_jaw"]) & set(self.face["upper_face"]))
        self.assertNotIn(self.joints.index("RHand"), self.pose["finger"])
        self.assertNotIn(self.joints.index("LHand"), self.pose["finger"])
        self.assertEqual([self.faces[i] for i in self.face["jawOpen"]], ["jawOpen"])

    def test_ranges_inclusive_boundaries_raw_preserved(self):
        raw = np.array([[-.02], [-.01], [0], [1], [1.01], [1.02]])
        row = M.coefficient_statistics(raw, np.zeros_like(raw), ["jawOpen"])
        self.assertEqual(row["strict_0_1"]["outside_count"], 4)
        self.assertEqual(row["diagnostic_tolerance_range"]["outside_count"], 2)
        self.assertEqual(row["coefficient_count"], 6)
        self.assertEqual(row["raw_min"], -.02)
        self.assertEqual(row["raw_max"], 1.02)
        self.assertEqual(row["strict_0_1"]["outside_fraction"], 4/6)
        self.assertFalse(row["strict_0_1"]["is_acceptance_gate"])
        self.assertFalse(row["diagnostic_tolerance_range"]["is_acceptance_gate"])
        self.assertAlmostEqual(row["max_strict_overshoot"], .02)

    def test_channel_bias_cancellation_is_visible(self):
        prediction = np.array([[1., -1.], [1., -1.]])
        row = M.coefficient_statistics(prediction, np.zeros_like(prediction), ["x", "y"])
        self.assertEqual(row["rmse"], 1)
        self.assertEqual(row["mean_bias"], 0)
        self.assertEqual(row["channel_mean_bias_rms"], 1)
        self.assertEqual([item["mean_bias"] for item in row["per_channel"]], [1, -1])
        self.assertEqual(row["coefficient_count"], 4)

    def test_stage_step_support_excludes_split_edge(self):
        aa, face = np.zeros((180, 141)), np.zeros((180, 51))
        aa[30:, 0] = 1
        full = M.sequence_samples(aa, face, aa, face, 0, 180)
        first = M.sequence_samples(aa, face, aa, face, 0, 30)
        later = M.sequence_samples(aa, face, aa, face, 30, 180)
        self.assertEqual([len(s["pred_step_angles"]) for s in (full, first, later)], [179, 29, 149])
        self.assertAlmostEqual(full["pred_step_angles"].max(), 1)
        self.assertEqual(first["pred_step_angles"].max(), 0)
        self.assertEqual(later["pred_step_angles"].max(), 0)

    def test_pooled_steps_never_cross_sequences(self):
        face = np.zeros((180, 51))
        a, b = np.zeros((180, 141)), np.zeros((180, 141))
        b[:, 0] = 2
        samples = [M.sequence_samples(x, face, x, face, 0, 180) for x in (a, b, a, b)]
        row = M.summarize_samples(samples, self.pose, self.face, self.faces, self.budget())
        self.assertEqual(row["frame_slots"], 720)
        self.assertEqual(row["adjacent_frame_pairs"], 716)
        self.assertEqual(row["pose"]["all"]["step_angle_sample_count"], 716*47)
        self.assertEqual(row["pose"]["all"]["physical_angle_step_max_deg"], 0)
        self.assertEqual(row["pose"]["all"]["cross_sequence_pairs"], 0)

    def test_pooled_quantile_from_samples_not_panel_average(self):
        face = np.zeros((30, 51))
        aa = np.zeros((30, 141))
        samples = [M.sequence_samples(aa, face, aa, face, 0, 30) for _ in range(2)]
        samples[1]["error_angles"][:] = 1
        row = M.summarize_samples(samples, self.pose, self.face, self.faces, self.budget())["pose"]["all"]
        self.assertAlmostEqual(row["pose_angle_p95_deg"], np.rad2deg(1))
        self.assertAlmostEqual(row["pose_rms_deg"], np.rad2deg(np.sqrt(.5)))
        self.assertNotAlmostEqual(row["pose_angle_p95_deg"], np.rad2deg(.5))


class ContractChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="e166_synthetic_")
        self.fixture = Fixture(self.temp.name)
        self.root_patch = patch.object(M, "ROOT", self.fixture.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.temp.cleanup()

    def test_default_is_identity_validation_without_numeric_import(self):
        original = builtins.__import__

        def forbid(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "numpy", "scipy", "models", "lmdb", "datasets"}:
                raise AssertionError("unexpected numerical/model import in default validation: "+name)
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=forbid):
            receipt = M.analyze_protocol(self.fixture.protocol_path, execute=False)
        self.assertEqual(receipt["status"], "VALIDATED_NOT_EXECUTED")
        self.assertFalse(receipt["physical_arrays_loaded"])
        self.assertFalse((self.fixture.new_dir/"metrics.json").exists())

    def test_full_synthetic_execution_counts_scope_and_fresh_publish(self):
        history_before = {name: digest(path) for name, path in self.fixture.paths.items()}
        receipt = M.analyze_protocol(self.fixture.protocol_path, execute=True)
        target = self.fixture.new_dir/"metrics.json"
        self.assertEqual(receipt["output"]["sha256"], digest(target))
        self.assertLess(receipt["output"]["bytes"], M.MAX_CAPS["output_bytes"])
        report = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(len(report["per_clip_seed_stage"]), 36)
        self.assertEqual(len(report["pooled"]), 9)
        self.assertEqual(len(report["per_clip_pooled"]), 18)
        self.assertEqual(len(report["gt_identity_controls"]), 6)
        self.assertEqual(len(report["physical_array_metadata"]), 14)
        self.assertFalse(report["accepted"])
        self.assertFalse(report["scientific_passed"])
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["gpu_used"])
        self.assertEqual(report["optimizer_updates"], 0)
        self.assertEqual(report["model_calls"], 0)
        self.assertEqual(report["parameter_vjp_calls"], 0)
        supports = {"full": (720, 716, 360), "first30": (120, 116, 60), "later150": (600, 596, 300)}
        for row in report["pooled"]:
            frames, pairs, unique = supports[row["stage"]]
            self.assertEqual((row["frame_slots"], row["adjacent_frame_pairs"], row["unique_gt_frame_count"]), (frames, pairs, unique))
            self.assertEqual(row["distinct_source_clips"], 2)
            self.assertEqual(row["distinct_source_speakers"], 2)
            self.assertIsNone(row["independent_sample_count"])
            self.assertEqual(row["gt_reuse_per_source_frame"], 2)
            self.assertEqual(row["pose"]["all"]["angle_sample_count"], frames*47)
            self.assertEqual(row["pose"]["arm"]["angle_sample_count"], frames*8)
            self.assertEqual(row["pose"]["finger"]["angle_sample_count"], frames*36)
            self.assertEqual(row["face"]["mouth_jaw"]["coefficient_count"], frames*27)
            self.assertEqual(row["pose"]["all"]["pck_strict"], 1)
            self.assertEqual(row["face"]["all"]["rmse"], 0)
        self.assertEqual(history_before, {name: digest(path) for name, path in self.fixture.paths.items()})
        with self.assertRaisesRegex(M.ContractError, "fresh output"):
            M.analyze_protocol(self.fixture.protocol_path, execute=True)
        self.assertEqual(receipt["output"]["sha256"], digest(target))
        self.assertFalse(target.with_name("metrics.json.partial").exists())

    def test_existing_output_and_partial_are_never_overwritten(self):
        target = self.fixture.new_dir/"metrics.json"
        for name in ("metrics.json", "metrics.json.partial"):
            path = self.fixture.new_dir/name
            path.write_bytes(b"preserve me")
            with self.assertRaisesRegex(M.ContractError, "fresh output"):
                M.analyze_protocol(self.fixture.protocol_path, execute=True)
            self.assertEqual(path.read_bytes(), b"preserve me")
            path.unlink()
        self.assertFalse(target.exists())

    def test_identity_tamper_rejected_before_arrays_loaded(self):
        self.fixture.npz.write_bytes(self.fixture.npz.read_bytes()+b"tamper")
        with patch.object(M, "load_physical", side_effect=AssertionError("must not load")):
            with self.assertRaisesRegex(M.ContractError, "input byte mismatch"):
                M.analyze_protocol(self.fixture.protocol_path, execute=True)
        self.assertFalse((self.fixture.new_dir/"metrics.json").exists())

    def test_same_length_sha_tamper_is_rejected(self):
        data = bytearray(self.fixture.npz.read_bytes())
        data[-1] ^= 1
        self.fixture.npz.write_bytes(data)
        with self.assertRaisesRegex(M.ContractError, "input SHA mismatch"):
            M.validate_protocol(self.fixture.protocol_path)

    def test_source_and_canonical_order_tamper_rejected(self):
        source = self.fixture.root/M.SOURCES[0]
        original = source.read_bytes()
        source.write_bytes(original+b"\n# changed\n")
        with self.assertRaisesRegex(M.ContractError, "source SHA mismatch"):
            M.validate_protocol(self.fixture.protocol_path)
        source.write_bytes(original)
        self.fixture.protocol["joint_names"][0:2] = self.fixture.protocol["joint_names"][1::-1]
        self.fixture.save_protocol()
        with self.assertRaisesRegex(M.ContractError, "canonical channel order"):
            M.validate_protocol(self.fixture.protocol_path)

    def test_facial_order_tamper_rejected(self):
        names = self.fixture.protocol["facial_names"]
        names[0], names[1] = names[1], names[0]
        self.fixture.save_protocol()
        with self.assertRaisesRegex(M.ContractError, "canonical channel order"):
            M.validate_protocol(self.fixture.protocol_path)

    def test_historical_metrics_physical_chain_rejects_resealed_lie(self):
        target = self.fixture.paths["historical_metrics"]
        value = json.loads(target.read_text())
        value["physical_outputs_sha256"] = "0"*64
        write_json(target, value)
        self.fixture.rebind("historical_metrics")
        with self.assertRaisesRegex(M.ContractError, "physical-output SHA chain"):
            M.validate_protocol(self.fixture.protocol_path)

    def test_historical_completion_subset_binding(self):
        target = self.fixture.paths["historical_completion"]
        value = json.loads(target.read_text())
        value["sha256"]["verification.json"] = "0"*64
        write_json(target, value)
        self.fixture.rebind("historical_completion")
        with self.assertRaisesRegex(M.ContractError, "completion subset"):
            M.validate_protocol(self.fixture.protocol_path)

    def test_boolean_updates_and_budget_expansion_forbidden(self):
        self.fixture.protocol["optimizer_updates"] = False
        self.fixture.save_protocol()
        with self.assertRaisesRegex(M.ContractError, "integer zero"):
            M.validate_protocol(self.fixture.protocol_path)
        self.fixture.protocol["optimizer_updates"] = 0
        self.fixture.protocol["resource_caps"]["rss_bytes"] += 1
        self.fixture.save_protocol()
        with self.assertRaisesRegex(M.ContractError, "resource cap"):
            M.validate_protocol(self.fixture.protocol_path)

    def test_sealed_model_execution_and_historical_scope_rejected(self):
        for key, value, error in (("read_sealed_holdout", True, "sealed holdout"),
                                  ("model_calls", False, "integer zero"), ("model_calls", 1, "integer zero")):
            with self.subTest(key=key, value=value):
                original = self.fixture.protocol[key]
                self.fixture.protocol[key] = value
                self.fixture.save_protocol()
                with self.assertRaisesRegex(M.ContractError, error):
                    M.validate_protocol(self.fixture.protocol_path)
                self.fixture.protocol[key] = original
        value = dict(self.fixture.old)
        value["experiment"] = "E-999"
        write_json(self.fixture.paths["historical_protocol"], value)
        self.fixture.rebind("historical_protocol")
        with self.assertRaisesRegex(M.ContractError, "historical E149"):
            M.validate_protocol(self.fixture.protocol_path)

    def test_selection_and_stage_change_rejected(self):
        self.fixture.protocol["selected_clips"][0]["speaker"] = 2
        self.fixture.save_protocol()
        with self.assertRaisesRegex(M.ContractError, "clip/speaker"):
            M.validate_protocol(self.fixture.protocol_path)
        self.fixture.protocol["selected_clips"][0]["speaker"] = 1
        self.fixture.protocol["stages"] = {**M.STAGES, "later150": [29, 180]}
        self.fixture.save_protocol()
        with self.assertRaisesRegex(M.ContractError, "stages mismatch"):
            M.validate_protocol(self.fixture.protocol_path)

    def test_path_traversal_rejected(self):
        self.fixture.protocol["inputs"]["physical_outputs"]["path"] = "../physical_outputs.npz"
        self.fixture.save_protocol()
        with self.assertRaisesRegex(M.ContractError, "unsafe path"):
            M.validate_protocol(self.fixture.protocol_path)

    def test_strict_json_duplicate_nan_overflow_and_huge_integer(self):
        for data in ('{"schema": 1, "schema": 2}', '{"x": NaN}', '{"x": Infinity}', '{"x": 1e999}', '{"x": 123456789012345678901}'):
            with self.subTest(data=data):
                self.fixture.protocol_path.write_text(data, encoding="utf-8")
                with self.assertRaises(M.ContractError):
                    M.validate_protocol(self.fixture.protocol_path)

    def test_npz_inventory_missing_extra_nonfinite_and_wrong_dtype(self):
        original = dict(self.fixture.arrays)
        malformed = []
        missing = dict(original)
        missing.pop("gt_aa")
        malformed.append(missing)
        malformed.append({**original, "extra": np.zeros(1)})
        wrong_type = dict(original)
        wrong_type["gt_aa"] = original["gt_aa"].astype(np.float32)
        malformed.append(wrong_type)
        nonfinite = dict(original)
        nonfinite["official_144123_aa"] = original["official_144123_aa"].copy()
        nonfinite["official_144123_aa"][0, 0, 0] = np.nan
        malformed.append(nonfinite)
        for arrays in malformed:
            with self.subTest(keys=list(arrays)):
                np.savez_compressed(self.fixture.npz, **arrays)
                with self.assertRaises(M.ContractError):
                    M.load_physical(self.fixture.npz, M.Budget())

    def test_same_face_control_rejects_hidden_difference(self):
        self.fixture.arrays["gesture_only_144123_face"][0, 0, 0] += .1
        self.fixture.save_arrays()
        with self.assertRaisesRegex(M.ContractError, "identical-face control"):
            M.load_physical(self.fixture.npz, M.Budget())

    def test_same_face_control_includes_signed_zero_bytes(self):
        self.fixture.arrays["e9_144123_face"][0, 0, 0] = +0.
        self.fixture.arrays["gesture_only_144123_face"][0, 0, 0] = -0.
        self.assertTrue(np.array_equal(self.fixture.arrays["e9_144123_face"], self.fixture.arrays["gesture_only_144123_face"]))
        self.fixture.save_arrays()
        with self.assertRaisesRegex(M.ContractError, "identical-face control"):
            M.load_physical(self.fixture.npz, M.Budget())

    def test_cli_default_has_no_output_and_failed_execution_nonzero(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = M.main(["--protocol", str(self.fixture.protocol_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "VALIDATED_NOT_EXECUTED")
        self.fixture.protocol["accepted"] = True
        self.fixture.save_protocol()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = M.main(["--protocol", str(self.fixture.protocol_path), "--execute"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(output.getvalue())["status"], "REJECTED")
        self.assertFalse((self.fixture.new_dir/"metrics.json").exists())


class ResourceChecks(unittest.TestCase):
    def test_deadline_shared_and_sticky(self):
        clock = [0.]
        budget = M.Budget(clock=lambda: clock[0], rss=lambda: 1)
        budget.check()
        clock[0] = 29.9
        budget.check()
        clock[0] = 30
        with self.assertRaisesRegex(M.ResourceStop, "shared wall"):
            budget.check()
        clock[0] = 0
        with self.assertRaisesRegex(M.ResourceStop, "sticky"):
            budget.check()

    def test_rss_failure_sticky(self):
        observed = [M.MAX_CAPS["rss_bytes"]+1]
        budget = M.Budget(clock=lambda: 0, rss=lambda: observed[0])
        with self.assertRaisesRegex(M.ResourceStop, "RSS cap"):
            budget.check()
        observed[0] = 1
        with self.assertRaisesRegex(M.ResourceStop, "sticky"):
            budget.check()

    def test_export_cap_sticky_before_any_file(self):
        with tempfile.TemporaryDirectory(prefix="e166_publish_") as folder:
            target = Path(folder)/"metrics.json"
            budget = M.Budget(caps={**M.MAX_CAPS, "output_bytes": 1}, clock=lambda: 0, rss=lambda: 1)
            with self.assertRaisesRegex(M.ResourceStop, "output byte"):
                M.publish_json(target, {"one": "too much"}, budget)
            self.assertFalse(target.exists())
            self.assertFalse(target.with_name("metrics.json.partial").exists())
            with self.assertRaisesRegex(M.ResourceStop, "sticky"):
                budget.check()

    def test_stop_after_link_rolls_back_final_partial_not_completed(self):
        class StopAfterPublish:
            caps = M.MAX_CAPS
            count = 0
            stopped = False

            def check(self):
                self.count += 1
                if self.count == 4:
                    self.stopped = True
                    raise M.ResourceStop("after publish")

        with tempfile.TemporaryDirectory(prefix="e166_publish_") as folder:
            target = Path(folder)/"metrics.json"
            with self.assertRaisesRegex(M.ResourceStop, "after publish"):
                M.publish_json(target, {"accepted": False}, StopAfterPublish())
            self.assertFalse(target.exists())
            self.assertTrue(target.with_name("metrics.json.partial").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
