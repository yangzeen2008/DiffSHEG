"""Synthetic CPU scoring/receipt checks; no inference or scientific run evidence."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"assets"))
import analyze_e9_solver_quality_first_v2 as metrics


class NoBudget:
    peak_rss = 0
    started = 0
    def __init__(self):
        self.checks = 0
    def clock(self):
        return .25
    def check(self):
        self.checks += 1


def arrays():
    sequence = np.zeros((2, 2, 184, 192), np.float32)
    sequence[..., 141:] = .2
    windows = np.stack([sequence[:, :, i*10:i*10+34] for i in range(16)], axis=2)
    return {"step_50": windows.copy(), "step_25": windows.copy()}


def bank(outputs):
    return {"aa_mean": np.zeros(141, np.float32), "aa_std": np.ones(141, np.float32),
            "face_mean": np.zeros(51, np.float32), "face_std": np.ones(51, np.float32),
            "raw_gt_axis_angle": np.zeros((2, 184, 141), np.float64),
            "raw_gt_face": np.full((2, 184, 51), float(np.float32(.2)), np.float64),
            "archived_e9": outputs["step_50"].copy()}


def completion():
    return {"status": metrics.COMPLETE, "field_calls": 9900, "model_updates": 0, "optimizer_updates": 0,
            "training_authorized": False, "replay_accepted": True, "state_unchanged": True,
            "model_hash_before": metrics.MODEL_HASH, "model_hash_after": metrics.MODEL_HASH,
            "completed_windows": 66, "completed_chains": 4, "inclusive_elapsed_seconds": 1}


def timing(outputs):
    rows = []
    for steps in metrics.STEPS:
        for si, seed in enumerate(metrics.SEEDS):
            seconds = [steps*.001 + wi*.0001 + si*.001 for wi in range(16)]
            rows.append({"steps": steps, "seed": seed, "repetition": 0,
                         "window_seconds": seconds, "window_field_calls": [steps*4]*16,
                         "sampling_seconds": sum(seconds), "first_window_seconds": seconds[0],
                         "later_windows_seconds": sum(seconds[1:]),
                         "normalized_sha256": metrics.array_sha(outputs["step_"+str(steps)][si])})
    return {"status": "WORKER_TIMING_DESCRIPTIVE_ONLY", "actual_field_calls": 9900,
            "model_updates": 0, "replay_accepted": True, "timing_scope": "synthetic fixture only",
            "repetitions": rows, "warmups": [{"steps": s, "seed": metrics.SEEDS[0], "window_index": 0,
                                             "field_calls": s*4, "sampling_seconds": s*.001} for s in metrics.STEPS]}


def resources():
    return {"actual_field_calls": 9900, "raw_export_bytes": 3342336, "peak_cuda_allocated_bytes": 1024,
            "peak_host_rss_bytes": 1024, "inclusive_elapsed_seconds": .5}


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def fixture(path, outputs):
    np.savez_compressed(path/"normalized_outputs.npz", **outputs)
    write(path/"timing.json", timing(outputs))
    write(path/"protocol.json", {"schema": metrics.RUNTIME_SCHEMA, "output_dir": metrics.OUT_REL,
                                "backend_identity_protocol": {"historical_identity": {"encoder_state_sha256": metrics.MODEL_HASH}}})
    protocol_sha = metrics.sha_file(path/"protocol.json")
    worker = {"status": "WORKER_COMPLETE_REQUIRES_REVIEW", "field_calls": 9900, "model_updates": 0,
              "optimizer_updates": 0, "training_authorized": False, "optimizer_constructed": False,
              "replay_accepted": True, "state_unchanged": True, "gradients_absent": True,
              "model_hash_before": metrics.MODEL_HASH, "model_hash_after": metrics.MODEL_HASH,
              "protocol_sha256": protocol_sha, "completed_windows": 66, "completed_chains": 4,
              "resources": resources()}
    write(path/"worker_report.json", worker)
    later_resources = resources()
    later_resources["inclusive_elapsed_seconds"] = .55
    later_resources["raw_export_bytes"] += 500
    write(path/"resources.json", later_resources)
    write(path/"worker_finish.json", {"status": "WORKER_COMPLETE_REQUIRES_REVIEW", "optimizer_updates": 0,
                                     "training_authorized": False, "pid": 123, "nonce": "fixture_only"})
    write(path/"supervisor_receipt.json", {"status": "WORKER_COMPLETE_REQUIRES_REVIEW", "completed": True,
          "cleanup_verified": True, "optimizer_updates": 0, "training_authorized": False,
          "finish_sha256": metrics.sha_file(path/"worker_finish.json")})
    record = completion()
    record["inventory"] = {name: {"path": name, "bytes": (path/name).stat().st_size,
                                 "sha256": metrics.sha_file(path/name)} for name in metrics.MEMBERS.values()}
    record["hashes"] = {alias: metrics.sha_file(path/name) for alias, name in metrics.MEMBERS.items()}
    record["hashes"]["protocol"] = protocol_sha
    record["protocol_sha256"] = protocol_sha
    return record


def refresh(path, record, alias):
    name = metrics.MEMBERS[alias]
    record["hashes"][alias] = metrics.sha_file(path/name)
    record["inventory"][name].update(bytes=(path/name).stat().st_size, sha256=record["hashes"][alias])


class QualityFirstChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = arrays()
        cls.input_bank = bank(cls.outputs)
        cls.joints = metrics.regions.literal_names(ROOT/"datasets/beat_bvh_layout.py", "CANONICAL_SPINE_NECK_141_JOINTS")
        cls.faces = metrics.regions.literal_names(ROOT/"utils/deployment_contract.py", "FACIAL_CHANNELS")
        cls.report = metrics.build_metrics(cls.outputs, cls.input_bank, timing(cls.outputs), completion(), cls.joints, cls.faces,
                                           ["synthetic_clip_a", "synthetic_clip_b"], NoBudget())

    def test_all_frozen_quality_metric_support(self):
        quality = self.report["quality"]
        self.assertEqual([len(quality[k]) for k in ("condition_panels", "paired_changes", "gt_identity_controls", "two_seed_responses")],
                         [42, 21, 6, 18])
        for panel in quality["condition_panels"]:
            self.assertEqual(panel["statistics"]["pose"]["arm"]["pose_rms_deg"], 0)
            self.assertEqual(panel["statistics"]["face"]["all"]["rmse"], 0)
        support = quality["full_pooled_support_per_condition"]
        self.assertEqual((support["generated_frame_slots"], support["unique_gt_frames"], support["arm_pck_denominator"]), (720, 360, 5760))
        self.assertFalse(support["windows_are_independent_samples"])

    def test_descriptive_timing_has_four_rows_64_windows_and_two_pairs(self):
        measured = self.report["timing"]
        self.assertEqual(len(measured["all_repetitions"]), 4)
        self.assertEqual(sum(len(r["window_seconds"]) for r in measured["all_repetitions"]), 64)
        self.assertEqual(len(measured["paired_25_50_ratios"]), 2)
        self.assertEqual(measured["actual_field_calls_including_warmup"], 9900)
        self.assertEqual([r["observed_calls_excluding_warmup"] for r in measured["aggregates"]], [6400, 3200])
        for field in ("repeated_timing_consistency_evaluated", "steady_state_timing_claim", "end_to_end_latency_claim"):
            self.assertFalse(measured[field])
        self.assertFalse(self.report["formal_main_table_admitted"])

    def test_same_seed_ratios(self):
        data = timing(self.outputs)
        measured = metrics.timing_report(data, self.outputs, completion())
        for si, row in enumerate(measured["paired_25_50_ratios"]):
            self.assertEqual(row["seed"], metrics.SEEDS[si])
            self.assertAlmostEqual(row["sampling_seconds_25_over_50"], data["repetitions"][si+2]["sampling_seconds"]/data["repetitions"][si]["sampling_seconds"])

    def test_old_29100_and_old_status_rejected(self):
        for field, value in (("field_calls", 29100), ("status", "COMPLETE_READONLY_SAMPLING_REQUIRES_SCIENTIFIC_REVIEW")):
            record = completion(); record[field] = value
            with self.subTest(field=field), self.assertRaises(metrics.MetricsError):
                metrics.validate_completion(record)

    def test_completion_exact_counts_state_and_budget(self):
        for field, value in (("completed_windows", 65), ("completed_chains", 3), ("replay_accepted", False),
                             ("state_unchanged", False), ("model_hash_after", "a"*64), ("inclusive_elapsed_seconds", 900.001),
                             ("inclusive_elapsed_seconds", 0), ("model_updates", False), ("optimizer_updates", 1)):
            record = completion(); record[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(metrics.MetricsError):
                metrics.validate_completion(record)
        record = completion(); record["inclusive_elapsed_seconds"] = 900
        metrics.validate_completion(record)

    def test_no_old_timing_or_completion_gate_is_called(self):
        with mock.patch.object(metrics.frozen, "validate_completion", side_effect=AssertionError("old completion gate")), \
             mock.patch.object(metrics.frozen, "timing_report", side_effect=AssertionError("old timing gate")):
            metrics.timing_report(timing(self.outputs), self.outputs, completion())

    def test_extra_repeat_or_missing_chain_rejected(self):
        for delta in (-1, 1):
            data = timing(self.outputs)
            if delta < 0:
                data["repetitions"].pop()
            else:
                data["repetitions"].append(copy.deepcopy(data["repetitions"][0]))
            with self.subTest(delta=delta), self.assertRaisesRegex(metrics.MetricsError, "all4"):
                metrics.timing_report(data, self.outputs, completion())

    def test_timing_order_and_repetition_rejected(self):
        for field, value in (("seed", 244123), ("repetition", 1), ("repetition", False), ("steps", 25)):
            data = timing(self.outputs); data["repetitions"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(metrics.MetricsError):
                metrics.timing_report(data, self.outputs, completion())

    def test_positive_16_duration_gate(self):
        for value in (0, -1, float("nan"), float("inf"), True, "0.1"):
            data = timing(self.outputs); data["repetitions"][0]["window_seconds"][4] = value
            with self.subTest(value=value), self.assertRaisesRegex(metrics.MetricsError, "all16 strictly positive"):
                metrics.timing_report(data, self.outputs, completion())
        data = timing(self.outputs); data["repetitions"][0]["window_seconds"].pop()
        with self.assertRaises(metrics.MetricsError):
            metrics.timing_report(data, self.outputs, completion())

    def test_actual_hook_calls_and_totals(self):
        for field, value in (("window_field_calls", [200]*15), ("window_field_calls", [100]*16),
                             ("sampling_seconds", 10), ("first_window_seconds", False), ("later_windows_seconds", 0)):
            data = timing(self.outputs); data["repetitions"][0][field] = value
            with self.subTest(field=field), self.assertRaises(metrics.MetricsError):
                metrics.timing_report(data, self.outputs, completion())
        data = timing(self.outputs); data["actual_field_calls"] = 29100
        with self.assertRaises(metrics.MetricsError):
            metrics.timing_report(data, self.outputs, completion())

    def test_warmup_order_cold_seed_counts_and_times(self):
        data = timing(self.outputs); data["warmups"].reverse()
        with self.assertRaises(metrics.MetricsError):
            metrics.timing_report(data, self.outputs, completion())
        for field, value in (("seed", 244123), ("window_index", 1), ("field_calls", 199), ("sampling_seconds", 0)):
            data = timing(self.outputs); data["warmups"][0][field] = value
            with self.subTest(field=field), self.assertRaises(metrics.MetricsError):
                metrics.timing_report(data, self.outputs, completion())

    def test_timing_hash_mismatch_and_own_history_rejected(self):
        data = timing(self.outputs); data["repetitions"][2]["normalized_sha256"] = "0"*64
        with self.assertRaisesRegex(metrics.MetricsError, "binds its full exported"):
            metrics.timing_report(data, self.outputs, completion())
        outputs = copy.deepcopy(self.outputs); outputs["step_25"][0, 0, 1, 0, 0] = -0.
        with self.assertRaisesRegex(metrics.MetricsError, "own immediately previous"):
            metrics.timing_report(timing(outputs), outputs, completion())

    def test_raw_full50_replay_signed_zero_rejected(self):
        outputs = copy.deepcopy(self.outputs); outputs["step_50"][..., 0] = -0.
        with self.assertRaisesRegex(metrics.MetricsError, "bitwise replays all"):
            metrics.build_metrics(outputs, self.input_bank, timing(outputs), completion(), self.joints, self.faces,
                                  ["a", "b"], NoBudget())

    def test_analysis_budget_checked_before_quality(self):
        class Stopped(NoBudget):
            def check(self):
                raise metrics.regions.ResourceStop("fixture deadline")
        with mock.patch.object(metrics.frozen, "quality_report", side_effect=AssertionError("must not score")), \
             self.assertRaises(metrics.regions.ResourceStop):
            metrics.build_metrics(self.outputs, self.input_bank, timing(self.outputs), completion(), self.joints, self.faces,
                                  ["a", "b"], Stopped())

    def test_complete_inventory_omitted_or_empty_success_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary); record = fixture(path, self.outputs)
            self.assertEqual(set(metrics.validate_artifact_inventory(path, record, path/"protocol.json")), set(metrics.MEMBERS)|{"protocol"})
            value = json.loads((path/"supervisor_receipt.json").read_text())
            value.update(remaining_running=[], remaining_zombie=[], cleanup_errors=[])
            write(path/"supervisor_receipt.json", value); refresh(path, record, "supervisor")
            metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_false_or_nonempty_cleanup_rejected(self):
        for field, value in (("completed", False), ("cleanup_verified", False), ("remaining_running", [123]),
                             ("remaining_zombie", [123]), ("remaining_running_pids", [123]),
                             ("remaining_zombie_pids", [123]), ("cleanup_errors", ["error"]), ("cleanup_errors", None),
                             ("remaining_running_pids", 0), ("remaining_zombie_pids", ""), ("cleanup_errors", {})):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary); record = fixture(path, self.outputs)
                supervisor = json.loads((path/"supervisor_receipt.json").read_text()); supervisor[field] = value
                write(path/"supervisor_receipt.json", supervisor); refresh(path, record, "supervisor")
                with self.assertRaises(metrics.MetricsError):
                    metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_failed_partial_markers_rejected(self):
        for name in ("parent_failure.json", "failure.json", "partial_outputs.npz", "partial_manifest.json", "stop_requested.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary); record = fixture(path, self.outputs); (path/name).touch()
                with self.assertRaisesRegex(metrics.MetricsError, "failure/partial"):
                    metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_inventory_missing_extra_or_wrong_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary); original = fixture(path, self.outputs)
            record = copy.deepcopy(original); record["inventory"].pop("resources.json")
            with self.assertRaises(metrics.MetricsError):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")
            record = copy.deepcopy(original); record["hashes"]["supervisor_receipt"] = "a"*64
            with self.assertRaises(metrics.MetricsError):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")
            record = copy.deepcopy(original); record["inventory"]["timing.json"]["path"] = "../timing.json"
            with self.assertRaises(metrics.MetricsError):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_mutated_payload_or_inventory_byte_count_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary); record = fixture(path, self.outputs)
            record["inventory"]["timing.json"]["bytes"] += 1
            with self.assertRaisesRegex(metrics.MetricsError, "byte identity"):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")
            record["inventory"]["timing.json"]["bytes"] -= 1
            with (path/"timing.json").open("a") as stream:
                stream.write(" ")
            record["inventory"]["timing.json"]["bytes"] += 1
            with self.assertRaisesRegex(metrics.MetricsError, "inventory/alias SHA"):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_protocol_hash_join_and_old_scope_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary); record = fixture(path, self.outputs)
            record["protocol_sha256"] = "a"*64
            with self.assertRaisesRegex(metrics.MetricsError, "protocol SHA join"):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")
            record = fixture_rebind_protocol(path, record, {"schema": "e9_solver_closed_loop_v1", "output_dir": "old"})
            with self.assertRaisesRegex(metrics.MetricsError, "quality-first protocol scope"):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_worker_count_state_optimizer_or_hash_rejected(self):
        for field, value in (("field_calls", 29100), ("completed_windows", 65), ("completed_chains", 3),
                             ("model_hash_before", "a"*64), ("model_hash_after", "b"*64), ("gradients_absent", False),
                             ("optimizer_constructed", True), ("training_authorized", True), ("protocol_sha256", "a"*64)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary); record = fixture(path, self.outputs)
                worker = json.loads((path/"worker_report.json").read_text()); worker[field] = value
                write(path/"worker_report.json", worker); refresh(path, record, "worker_report")
                with self.assertRaises(metrics.MetricsError):
                    metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_resource_snapshot_caps_and_missing_fields(self):
        for field, value in (("actual_field_calls", 9899), ("raw_export_bytes", 0), ("raw_export_bytes", 32*1024**2+1),
                             ("peak_cuda_allocated_bytes", 2*1024**3+1), ("peak_host_rss_bytes", 8*1024**3+1),
                             ("inclusive_elapsed_seconds", 900.1), ("peak_host_rss_bytes", False)):
            for alias in ("worker_report", "resources"):
                with self.subTest(field=field, alias=alias), tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary); record = fixture(path, self.outputs); name = metrics.MEMBERS[alias]
                    value_json = json.loads((path/name).read_text())
                    snapshot = value_json["resources"] if alias == "worker_report" else value_json
                    snapshot[field] = value; write(path/name, value_json); refresh(path, record, alias)
                    with self.assertRaises(metrics.MetricsError):
                        metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_actual_finish_hash_status_and_zero_update_gate(self):
        for field, value in (("status", "FAILED"), ("optimizer_updates", 1), ("training_authorized", True)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary); record = fixture(path, self.outputs)
                finish = json.loads((path/"worker_finish.json").read_text()); finish[field] = value
                write(path/"worker_finish.json", finish); refresh(path, record, "worker_finished")
                supervisor = json.loads((path/"supervisor_receipt.json").read_text())
                supervisor["finish_sha256"] = record["hashes"]["worker_finished"]
                write(path/"supervisor_receipt.json", supervisor); refresh(path, record, "supervisor")
                with self.assertRaises(metrics.MetricsError):
                    metrics.validate_artifact_inventory(path, record, path/"protocol.json")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary); record = fixture(path, self.outputs)
            supervisor = json.loads((path/"supervisor_receipt.json").read_text()); supervisor["finish_sha256"] = "0"*64
            write(path/"supervisor_receipt.json", supervisor); refresh(path, record, "supervisor")
            with self.assertRaisesRegex(metrics.MetricsError, "binds actual worker finish"):
                metrics.validate_artifact_inventory(path, record, path/"protocol.json")

    def test_archive_shape_dtype_members_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"outputs.npz"
            np.savez_compressed(path, **self.outputs)
            loaded = metrics.load_normalized(path)
            np.testing.assert_array_equal(loaded["step_25"], self.outputs["step_25"])
            np.savez_compressed(path, step_50=self.outputs["step_50"].astype(np.float64), step_25=self.outputs["step_25"])
            with self.assertRaises(metrics.MetricsError):
                metrics.load_normalized(path)
            np.savez_compressed(path, step_50=self.outputs["step_50"], step_25=self.outputs["step_25"], extra=np.zeros(1))
            with self.assertRaises(metrics.MetricsError):
                metrics.load_normalized(path)

    def test_default_cli_validate_only_and_no_torch(self):
        protocol = {"schema": metrics.RUNTIME_SCHEMA, "output_dir": metrics.OUT_REL, "execution_ready": False}
        fake_runtime = types.SimpleNamespace(validate_protocol=mock.Mock(return_value=protocol))
        with mock.patch.dict(sys.modules, run_e9_solver_quality_first_v2=fake_runtime), \
             mock.patch.object(metrics, "build_metrics", side_effect=AssertionError("must not score")), \
             mock.patch.object(sys, "stdout", new_callable=io.StringIO) as output:
            self.assertEqual(metrics.main(["fixture_protocol.json"]), 0)
            self.assertIn("VALIDATED_ONLY_NO_MODEL_OR_METRICS_EXECUTION", output.getvalue())
        self.assertNotIn("torch", sys.modules)
        self.assertEqual(fake_runtime.validate_protocol.call_count, 1)

    def test_cpu_prepared_analyze_rejected(self):
        fake_runtime = types.SimpleNamespace(validate_protocol=lambda *args, **kwargs:
            {"schema": metrics.RUNTIME_SCHEMA, "output_dir": metrics.OUT_REL, "execution_ready": False})
        with mock.patch.dict(sys.modules, run_e9_solver_quality_first_v2=fake_runtime), \
             self.assertRaisesRegex(metrics.MetricsError, "prepared CPU protocol"):
            metrics.main(["fixture_protocol.json", "--analyze"])

    def test_publication_exclusive_and_receipt_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/metrics.REPORT_NAME
            report = copy.deepcopy(self.report)
            receipt = metrics.publish_report(path, report, NoBudget())
            self.assertEqual(receipt["metrics_sha256"], metrics.sha_file(path))
            self.assertEqual(json.loads(path.with_name(metrics.SEAL_NAME).read_text()), receipt)
            with self.assertRaisesRegex(metrics.MetricsError, "refuses overwrite"):
                metrics.publish_report(path, report, NoBudget())
            self.assertEqual(receipt["metrics_sha256"], metrics.sha_file(path))

    def test_publication_late_stop_removes_success_names_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/metrics.REPORT_NAME
            class LateStop(NoBudget):
                def check(self):
                    if path.with_name(metrics.SEAL_NAME).exists():
                        raise metrics.regions.ResourceStop("late fixture deadline")
                    super().check()
            with self.assertRaises(metrics.regions.ResourceStop):
                metrics.publish_report(path, copy.deepcopy(self.report), LateStop())
            self.assertFalse(path.exists())
            self.assertFalse(path.with_name(metrics.SEAL_NAME).exists())
            self.assertTrue(path.with_name(metrics.PENDING_NAME).exists())
            self.assertTrue(path.with_name(metrics.SEAL_PENDING_NAME).exists())

    def test_metrics_and_receipt_share_export_cap(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/metrics.REPORT_NAME
            report = {"resources": {}, "payload": "a"*300}
            with mock.patch.object(metrics, "MAX_EXPORT_BYTES", 550), self.assertRaisesRegex(metrics.MetricsError, "shared metrics/receipt"):
                metrics.publish_report(path, report, NoBudget())
            self.assertFalse(path.exists())
            self.assertFalse(path.with_name(metrics.SEAL_NAME).exists())

    def test_frozen_scorer_is_used_directly(self):
        with mock.patch.object(metrics.frozen, "quality_report", wraps=metrics.frozen.quality_report) as wrapped:
            metrics.build_metrics(self.outputs, self.input_bank, timing(self.outputs), completion(), self.joints, self.faces,
                                  ["a", "b"], NoBudget())
            wrapped.assert_called_once()


def fixture_rebind_protocol(path, record, protocol):
    write(path/"protocol.json", protocol)
    record["hashes"]["protocol"] = metrics.sha_file(path/"protocol.json")
    record["protocol_sha256"] = record["hashes"]["protocol"]
    return record


if __name__ == "__main__":
    unittest.main(verbosity=2)
