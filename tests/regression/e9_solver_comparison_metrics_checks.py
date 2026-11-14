"""Synthetic CPU contract checks; no inference, GPU or scientific run evidence."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"assets"))
import analyze_e9_solver_comparison as metrics


class NoBudget:
    peak_rss = 0
    def check(self):
        pass


def names():
    return (metrics.regions.literal_names(ROOT/"datasets/beat_bvh_layout.py", "CANONICAL_SPINE_NECK_141_JOINTS"),
            metrics.regions.literal_names(ROOT/"utils/deployment_contract.py", "FACIAL_CHANNELS"))


def make_arrays():
    physical = np.zeros((2, 2, 184, 192), dtype=np.float32)
    physical[..., 141:] = .2
    array = np.stack([physical[:, :, i*10:i*10+34] for i in range(16)], axis=2)
    return {"step_50": array.copy(), "step_25": array.copy()}


def make_bank(arrays):
    return {"aa_mean": np.zeros(141, np.float32), "aa_std": np.ones(141, np.float32),
            "face_mean": np.zeros(51, np.float32), "face_std": np.ones(51, np.float32),
            "raw_gt_axis_angle": np.zeros((2, 184, 141), np.float64),
            "raw_gt_face": np.full((2, 184, 51), float(np.float32(.2)), np.float64),
            "archived_e9": arrays["step_50"].copy()}


def completion():
    return {"status": "COMPLETE_READONLY_SAMPLING_REQUIRES_SCIENTIFIC_REVIEW", "field_calls": 29100,
            "model_updates": 0, "optimizer_updates": 0, "training_authorized": False, "replay_accepted": True}


def timing(arrays):
    rows = []
    for repetition, order in enumerate(((50, 25), (25, 50), (50, 25))):
        for steps in order:
            for si, seed in enumerate(metrics.SEEDS):
                seconds = [steps*.001+wi*.0001+repetition*.001 for wi in range(16)]
                rows.append({"steps": steps, "seed": seed, "repetition": repetition,
                             "window_seconds": seconds, "window_field_calls": [steps*4]*16,
                             "sampling_seconds": sum(seconds), "first_window_seconds": seconds[0],
                             "later_windows_seconds": sum(seconds[1:]),
                             "normalized_sha256": metrics.array_sha(arrays["step_"+str(steps)][si])})
    return {"status": "WORKER_TIMING_DESCRIPTIVE_ONLY", "actual_field_calls": 29100,
            "model_updates": 0, "replay_accepted": True, "timing_scope": "synthetic test fixture only",
            "repetitions": rows, "warmups": [{"steps": s, "seed": metrics.SEEDS[0], "window_index": 0,
                                             "field_calls": s*4, "sampling_seconds": s*.001} for s in metrics.STEPS]}


def artifact_fixture(path, arrays):
    """Synthetic complete receipt graph, entirely in a temporary directory."""
    def write(name, value):
        (path/name).write_text(json.dumps(value), encoding="utf-8")
    np.savez_compressed(path/"normalized_outputs.npz", **arrays)
    write("timing.json", timing(arrays))
    write("protocol.json", {"historical_identity": {"encoder_state_sha256": "a"*64}})
    protocol_sha = metrics.sha_file(path/"protocol.json")
    worker = {"status": "WORKER_COMPLETE_REQUIRES_REVIEW", "field_calls": 29100, "replay_accepted": True,
              "state_unchanged": True, "gradients_absent": True, "model_hash_before": "a"*64, "model_hash_after": "a"*64,
              "model_updates": 0, "optimizer_updates": 0, "optimizer_constructed": False, "training_authorized": False,
              "protocol_sha256": protocol_sha, "resources": {"actual_field_calls": 29100, "raw_export_bytes": 3342336,
                 "peak_cuda_allocated_bytes": 1024, "peak_host_rss_bytes": 1024, "inclusive_elapsed_seconds": 1}}
    write("worker_report.json", worker)
    write("worker_finish.json", {"status": "WORKER_COMPLETE_REQUIRES_REVIEW", "pid": 123, "nonce": "fixture_only"})
    supervisor = {"status": "WORKER_COMPLETE_REQUIRES_REVIEW", "completed": True, "cleanup_verified": True,
                  "optimizer_updates": 0, "training_authorized": False, "finish_sha256": metrics.sha_file(path/"worker_finish.json")}
    write("supervisor_receipt.json", supervisor)
    write("heartbeat.json", {"fixture": True})
    record = completion()
    record["inventory"] = {name: {"path": name, "sha256": metrics.sha_file(path/name), "bytes": (path/name).stat().st_size}
                           for name in ("normalized_outputs.npz", "timing.json", "worker_report.json", "worker_finish.json",
                                        "supervisor_receipt.json", "heartbeat.json")}
    record["hashes"] = {key: metrics.sha_file(path/name) for key, name in {
        "normalized_outputs": "normalized_outputs.npz", "timing": "timing.json", "worker_report": "worker_report.json",
        "supervisor_receipt": "supervisor_receipt.json", "protocol": "protocol.json"}.items()}
    record["protocol_sha256"], record["inclusive_elapsed_seconds"] = protocol_sha, 2
    return record


def refresh_binding(path, record, name):
    record["inventory"][name].update(sha256=metrics.sha_file(path/name), bytes=(path/name).stat().st_size)
    alias = {"worker_report.json": "worker_report", "supervisor_receipt.json": "supervisor_receipt"}.get(name)
    if alias:
        record["hashes"][alias] = metrics.sha_file(path/name)


class MetricsChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.joints, cls.faces = names()
        cls.groups, cls.face_groups = metrics.regions.groups_from_names(cls.joints, cls.faces)
        cls.arrays = make_arrays()
        cls.bank = make_bank(cls.arrays)
        cls.report = metrics.build_metrics(cls.arrays, cls.bank, timing(cls.arrays), completion(), cls.joints, cls.faces,
                                           ["synthetic_clip_a", "synthetic_clip_b"], NoBudget())

    def test_joint_and_face_regions(self):
        self.assertEqual([len(v) for v in self.groups.values()], [47, 8, 36, 18, 18])
        self.assertEqual([len(v) for v in self.face_groups.values()], [51, 24, 27, 1, 5])

    def test_complete_panels_and_all_cases(self):
        q = self.report["quality"]
        self.assertEqual(len(q["condition_panels"]), 42)
        self.assertEqual(len(q["paired_changes"]), 21)
        self.assertEqual(len(q["two_seed_responses"]), 18)
        self.assertEqual(len(q["gt_identity_controls"]), 6)
        self.assertFalse(self.report["scientific_admission"])

    def test_gt_identity_has_zero_error(self):
        for panel in self.report["quality"]["condition_panels"]:
            for row in panel["statistics"]["pose"].values():
                self.assertEqual(row["pck_strict"], 1)
                self.assertEqual(row["pose_rms_deg"], 0)
            for row in panel["statistics"]["face"].values():
                self.assertEqual(row["rmse"], 0)
            self.assertEqual(panel["dynamics"]["pose"]["arm"]["jerk"]["matched_error_rms"], 0)

    def test_zero_gt_ratio_is_null_with_raw_denominator(self):
        row = self.report["quality"]["condition_panels"][0]["dynamics"]["pose"]["arm"]["speed"]
        self.assertEqual(row["gt_rms"], 0)
        self.assertIsNone(row["ratio_to_gt"])
        self.assertIsNone(metrics.safe_ratio(1, 1e-12))
        self.assertAlmostEqual(metrics.safe_ratio(1, 2e-12), 5e11)

    def test_pck_strict_threshold_boundary(self):
        row = metrics.regions.angular_statistics(np.array([.49, .5, .51]))
        self.assertEqual(row["pck_matched_count"], 1)
        self.assertEqual(row["pck_strict"], 1/3)

    def test_constant_pose_and_face_offsets(self):
        aa = np.tile([.2, 0, 0], (180, 47)).reshape(180, 141)
        gt = np.zeros_like(aa)
        face = np.full((180, 51), .25)
        gtf = np.full_like(face, .2)
        row = metrics.regions.summarize_samples([metrics.regions.sequence_samples(aa, face, gt, gtf, 0, 180)],
                                               self.groups, self.face_groups, self.faces, NoBudget())
        self.assertAlmostEqual(row["pose"]["arm"]["pose_rms_deg"], np.rad2deg(.2))
        self.assertAlmostEqual(row["face"]["mouth_jaw"]["rmse"], .05)
        self.assertAlmostEqual(row["face"]["mouth_jaw"]["mean_bias"], .05)

    def test_decode_original_stats_without_coefficient_clipping(self):
        arrays = make_arrays()
        arrays["step_25"][..., 141:] = 2
        bank = make_bank(arrays)
        bank["face_mean"][:] = .1
        bank["face_std"][:] = .5
        _, face = metrics.decode(arrays["step_25"], bank)
        self.assertAlmostEqual(face.max(), 1.1, places=6)

    def test_join_unique_frames_and_discard_lookahead(self):
        array = np.zeros((2, 2, 16, 34, 192), np.float32)
        array[:, :, 0, :30] = np.arange(30)[None, None, :, None]
        for wi in range(1, 16):
            array[:, :, wi, 20:30] = np.arange(30+(wi-1)*10, 30+wi*10)[None, None, :, None]
        array[:, :, :, 30:34] = 999
        joined = metrics.join_windows(array)
        np.testing.assert_array_equal(joined[0, 0, :, 0], np.arange(180))
        self.assertEqual(joined.shape, (2, 2, 180, 192))

    def test_own_history_prefix_bitwise_required(self):
        array = make_arrays()["step_50"]
        metrics.validate_own_history(array)
        array[0, 0, 2, 3, 0] = .1
        with self.assertRaisesRegex(metrics.MetricsError, "own immediately previous"):
            metrics.validate_own_history(array)

    def test_signed_zero_history_hash_is_distinct(self):
        array = make_arrays()["step_50"]
        array[0, 0, 2, 3, 0] = -0.
        with self.assertRaises(metrics.MetricsError):
            metrics.validate_own_history(array)

    def test_no_derivative_cross_clip_or_seed(self):
        aa = np.zeros((180, 141)); aa2 = np.tile([2., 0, 0], (180, 47)).reshape(180, 141)
        face = np.zeros((180, 51)); face2 = np.ones_like(face)
        samples = [metrics.dynamic_samples(p, f, p, f, 0, 180) for p, f in ((aa, face), (aa2, face2))]
        row = metrics.summarize_dynamics(samples, self.groups, self.face_groups, NoBudget())
        self.assertEqual(row["pose"]["arm"]["speed"]["prediction_rms"], 0)
        self.assertEqual(row["pose"]["arm"]["jerk"]["prediction_rms"], 0)
        self.assertEqual(row["face"]["all"]["speed"]["prediction_rms"], 0)
        self.assertEqual(row["cross_chain_stencils"], 0)

    def test_stage_edge_is_not_borrowed_from_full(self):
        aa = np.zeros((180, 141)); aa[30:, 0] = 1
        face = np.zeros((180, 51))
        full = metrics.dynamic_samples(aa, face, aa, face, 0, 180)
        later = metrics.dynamic_samples(aa, face, aa, face, 30, 180)
        self.assertGreater(metrics.rms(full["p_speed"]), 0)
        self.assertEqual(metrics.rms(later["p_speed"]), 0)
        self.assertEqual(len(full["p_speed"]), 179)
        self.assertEqual(len(later["p_speed"]), 149)

    def test_seam_stencil_support_counts(self):
        aa = np.zeros((180, 141)); face = np.zeros((180, 51))
        for stage, expected in (("full", 45), ("first30", 0), ("later150", 42)):
            start, end = metrics.STAGES[stage]
            result = metrics.dynamic_samples(aa, face, aa, face, start, end)
            self.assertEqual(result["seam"].sum(), expected)
        first = metrics.summarize_dynamics([metrics.dynamic_samples(aa, face, aa, face, 0, 30)],
                                           self.groups, self.face_groups, NoBudget())
        self.assertIsNone(first["pose"]["arm"]["seam_jerk"]["prediction_rms"])

    def test_component_rms_differs_from_vector_rms(self):
        self.assertAlmostEqual(metrics.rms(np.array([[3., 0, 0]])), np.sqrt(3))
        self.assertEqual(metrics.rms(np.array([[3., 0, 0]]), vector=True), 3)

    def test_amplitude_resets_every30_frames(self):
        aa = np.zeros((180, 141)); aa[:, 0] = np.arange(180)*.001
        face = np.zeros((180, 51)); face[:, 0] = np.arange(180)*.001
        samples = metrics.dynamic_samples(aa, face, aa, face, 0, 180)
        np.testing.assert_allclose(samples["p_amplitude"][::30], 0, atol=1e-12)
        np.testing.assert_allclose(samples["p_face_amplitude"][::30], 0)
        self.assertAlmostEqual(samples["p_amplitude"][29, 0, 0], np.rad2deg(.029))

    def test_raw_face_diagnostic_includes_boundary(self):
        pred = np.array([[-.01], [1.01], [-.01001], [1.01001]])
        row = metrics.regions.coefficient_statistics(pred, np.zeros_like(pred), ["jawOpen"])
        self.assertEqual(row["diagnostic_tolerance_range"]["outside_count"], 2)
        self.assertEqual(row["strict_0_1"]["outside_count"], 4)

    def test_full_pooled_support_counts(self):
        row = next(x for x in self.report["quality"]["condition_panels"] if x["steps"] == 50 and x["stage"] == "full" and x["scope"] == "pooled")
        self.assertEqual(row["statistics"]["frame_slots"], 720)
        self.assertEqual(row["unique_gt_frames"], 360)
        self.assertEqual(row["statistics"]["adjacent_frame_pairs"], 716)
        self.assertEqual(row["statistics"]["pose"]["arm"]["angle_sample_count"], 5760)

    def test_pool_energy_before_root_not_mean_of_rms(self):
        p = np.array([[3., 0, 0], [0, 0, 0]])
        result = metrics.energy_row(p, np.zeros_like(p), vector=True)
        self.assertAlmostEqual(result["prediction_rms"], 3/np.sqrt(2))
        self.assertNotEqual(result["prediction_rms"], 1.5)

    def test_all_timing_repetitions_and_windows_retained(self):
        report = self.report["timing"]
        self.assertEqual(len(report["all_repetitions"]), 12)
        self.assertEqual(len(report["paired_25_50_ratios"]), 6)
        self.assertEqual(sum(len(r["window_seconds"]) for r in report["all_repetitions"]), 192)
        self.assertEqual(report["actual_field_calls_including_warmup"], 29100)
        self.assertFalse(report["select_best_repetition"])
        self.assertFalse(report["end_to_end_latency_claim"])

    def test_timing_ratios_are_pairwise_same_seed_and_repeat(self):
        data = timing(self.arrays)
        report = metrics.timing_report(data, self.arrays, completion())
        a = next(r for r in data["repetitions"] if r["steps"] == 50 and r["seed"] == metrics.SEEDS[0] and r["repetition"] == 0)
        b = next(r for r in data["repetitions"] if r["steps"] == 25 and r["seed"] == metrics.SEEDS[0] and r["repetition"] == 0)
        self.assertAlmostEqual(report["paired_25_50_ratios"][0]["sampling_seconds_25_over_50"], b["sampling_seconds"]/a["sampling_seconds"])

    def test_timing_and_warmup_order_are_frozen(self):
        data = timing(self.arrays); data["repetitions"][0], data["repetitions"][1] = data["repetitions"][1], data["repetitions"][0]
        with self.assertRaisesRegex(metrics.MetricsError, "predeclared timing order"):
            metrics.timing_report(data, self.arrays, completion())
        data = timing(self.arrays); data["warmups"].reverse()
        with self.assertRaisesRegex(metrics.MetricsError, "warmup replay-first"):
            metrics.timing_report(data, self.arrays, completion())

    def test_repeat_hash_drift_rejected(self):
        data = timing(self.arrays); data["repetitions"][-1]["normalized_sha256"] = "0"*64
        with self.assertRaisesRegex(metrics.MetricsError, "allrepeat raw outputs"):
            metrics.timing_report(data, self.arrays, completion())

    def test_missing_or_duplicate_repeat_rejected(self):
        for mutation in (lambda rows: rows.pop(), lambda rows: rows.__setitem__(-1, copy.deepcopy(rows[0]))):
            data = timing(self.arrays); mutation(data["repetitions"])
            with self.assertRaises(metrics.MetricsError):
                metrics.timing_report(data, self.arrays, completion())

    def test_wrong_call_counts_rejected(self):
        data = timing(self.arrays); data["repetitions"][0]["window_field_calls"][0] = 199
        with self.assertRaisesRegex(metrics.MetricsError, "field calls"):
            metrics.timing_report(data, self.arrays, completion())

    def test_timing_sum_cannot_be_selected_or_forged(self):
        data = timing(self.arrays); data["repetitions"][0]["sampling_seconds"] *= .5
        with self.assertRaisesRegex(metrics.MetricsError, "timing total accounting"):
            metrics.timing_report(data, self.arrays, completion())

    def test_bad_window_duration_rejected(self):
        for bad in (0, -1, float("nan"), float("inf")):
            data = timing(self.arrays); data["repetitions"][0]["window_seconds"][0] = bad
            with self.assertRaises(metrics.MetricsError):
                metrics.timing_report(data, self.arrays, completion())

    def test_warmup_accounting_required(self):
        data = timing(self.arrays); data["warmups"].pop()
        with self.assertRaisesRegex(metrics.MetricsError, "warmup"):
            metrics.timing_report(data, self.arrays, completion())

    def test_partial_failed_unauthorized_or_updates_refuse_quality(self):
        cases = [("status", "PARTIAL"), ("status", "FAILED"), ("field_calls", 29099),
                 ("replay_accepted", False), ("model_updates", 1), ("optimizer_updates", 1), ("training_authorized", True)]
        for key, value in cases:
            record = completion(); record[key] = value
            with self.assertRaises(metrics.MetricsError):
                metrics.validate_completion(record)

    def test_exported50_must_replay_actual_archived_bytes(self):
        bank = make_bank(self.arrays); bank["archived_e9"][0, 0, 0, 0, 0] = .01
        with self.assertRaisesRegex(metrics.MetricsError, "actual exported50"):
            metrics.build_metrics(self.arrays, bank, timing(self.arrays), completion(), self.joints, self.faces,
                                  ["a", "b"], NoBudget())

    def test_no_framework_imported_by_metrics_module(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("models", sys.modules)
        self.assertNotIn("trainers", sys.modules)

    def test_safe_normalized_archive_rejects_extra_key_or_wrong_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"outputs.npz"
            np.savez_compressed(path, **self.arrays)
            loaded = metrics.load_normalized(path)
            self.assertEqual(set(loaded), set(self.arrays))
            np.savez(path, **self.arrays, extra=np.ones(1))
            with self.assertRaises(metrics.MetricsError):
                metrics.load_normalized(path)
            np.savez(path, step_50=np.zeros(1, np.float32), step_25=np.zeros(1, np.float32))
            with self.assertRaises(metrics.MetricsError):
                metrics.load_normalized(path)

    def test_archive_uncompressed_size_checked_before_numpy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"outputs.npz"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("step_50.npy", bytes(4*1024**2))
                archive.writestr("step_25.npy", b"not read")
            with self.assertRaisesRegex(metrics.MetricsError, "uncompressed normalized"):
                metrics.load_normalized(path)

    def test_inventory_failure_marker_rejects_before_read(self):
        for marker in ("failure.json", "parent_failure.json", "worker_cleanup_failure.json", "partial_export_failure.json"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory); (path/marker).write_text("{}")
                with self.assertRaisesRegex(metrics.MetricsError, "failure/partial"):
                    metrics.validate_artifact_inventory(path, completion(), path/"protocol.json")

    def test_unsigned_partial_export_alone_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); np.savez(path/"partial_outputs.npz", **self.arrays)
            with self.assertRaisesRegex(metrics.MetricsError, "failure/partial"):
                metrics.validate_artifact_inventory(path, completion(), path/"protocol.json")

    def test_missing_runtime_inventory_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(metrics.MetricsError, "complete exact artifact"):
                metrics.validate_artifact_inventory(path, completion(), path/"protocol.json")

    def test_complete_artifact_graph_and_all_six_members(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); record = artifact_fixture(path, self.arrays)
            result = metrics.validate_artifact_inventory(path, record, path/"protocol.json")
            self.assertEqual(set(result), set(record["hashes"]))
            (path/"heartbeat.json").write_text("{}")
            with self.assertRaisesRegex(metrics.MetricsError, "inventory"):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_cleanup_receipt_semantics_cannot_be_replaced_by_hash_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); record = artifact_fixture(path, self.arrays)
            supervisor = json.loads((path/"supervisor_receipt.json").read_text())
            supervisor["cleanup_verified"] = False
            (path/"supervisor_receipt.json").write_text(json.dumps(supervisor))
            refresh_binding(path, record, "supervisor_receipt.json")
            with self.assertRaisesRegex(metrics.MetricsError, "complete/cleanup"):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_changed_state_or_gradients_rejects_valid_hash_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); record = artifact_fixture(path, self.arrays)
            worker = json.loads((path/"worker_report.json").read_text())
            worker["state_unchanged"] = False
            (path/"worker_report.json").write_text(json.dumps(worker))
            refresh_binding(path, record, "worker_report.json")
            with self.assertRaisesRegex(metrics.MetricsError, "unchanged state"):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_publication_stops_after_write_without_complete_target_or_seal(self):
        class StopAfterLink:
            peak_rss, started = 0, 0
            clock = staticmethod(lambda: .1)
            def check(self):
                if target.exists():
                    raise metrics.regions.ResourceStop("synthetic post-link stop")
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"quality_metrics.json"
            with self.assertRaises(metrics.regions.ResourceStop):
                metrics.publish_report(target, {"resources": {}, "status": "fixture_only"}, StopAfterLink())
            self.assertFalse(target.exists())
            self.assertFalse(target.with_name("quality_metrics_completion.json").exists())
            self.assertTrue(target.with_name("quality_metrics.pending.json").exists())

    def test_publication_seals_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"quality_metrics.json"
            budget = metrics.regions.Budget({"wall_seconds": 60, "rss_bytes": 1024**3})
            result = metrics.publish_report(target, {"resources": {}, "status": "fixture_only"}, budget)
            self.assertEqual(result["metrics_sha256"], metrics.sha_file(target))
            self.assertTrue(target.with_name("quality_metrics_completion.json").is_file())
            before = target.read_bytes()
            with self.assertRaisesRegex(metrics.MetricsError, "refuses overwrite"):
                metrics.publish_report(target, {"resources": {}, "status": "fixture_only"}, budget)
            self.assertEqual(before, target.read_bytes())

    def test_prepared_execute_cli_rejects_before_runtime_read(self):
        import e9_solver_comparison_contract as contract
        prepared = {"status": "CPU_ONLY_PREPARED_NOT_EXECUTABLE", "execution_ready": False, "target_preflight": None}
        with mock.patch.object(contract, "validate_protocol", return_value=prepared), \
             mock.patch.object(metrics.regions, "strict_json", side_effect=AssertionError("runtime must not be read")) as reader:
            with self.assertRaisesRegex(metrics.MetricsError, "CPU prepared protocol"):
                metrics.main(["synthetic_protocol_not_read.json", "--execute"])
            reader.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
