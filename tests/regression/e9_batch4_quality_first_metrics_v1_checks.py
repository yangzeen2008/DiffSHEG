"""Bounded synthetic CPU controls of E172 statistics and publication; no model."""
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
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"assets"))
import analyze_e9_batch4_quality_first_v1 as metrics


class NoBudget:
    peak_rss = 0
    started = 0
    def __init__(self):
        self.checks = 0
    def clock(self):
        return .25
    def check(self):
        self.checks += 1


def names():
    return (metrics.regions.literal_names(ROOT/"datasets/beat_bvh_layout.py", "CANONICAL_SPINE_NECK_141_JOINTS"),
            metrics.regions.literal_names(ROOT/"utils/deployment_contract.py", "FACIAL_CHANNELS"))


def outputs(physical=None):
    if physical is None:
        physical = np.zeros((2, 4, 184, 192), np.float32)
        physical[..., 141:] = .2
    windows = np.stack([physical[:, :, i*10:i*10+34] for i in range(16)], axis=2)
    return {"step_50": windows.copy(), "step_25": windows.copy()}


def bank(arrays):
    return {"aa_mean": np.zeros(141, np.float32), "aa_std": np.ones(141, np.float32),
            "face_mean": np.zeros(51, np.float32), "face_std": np.ones(51, np.float32),
            "raw_gt_axis_angle": np.zeros((4, 184, 141), np.float64),
            "raw_gt_face": np.full((4, 184, 51), float(np.float32(.2)), np.float64),
            "archived_e9": arrays["step_50"].copy()}


def completion():
    return {"status": metrics.COMPLETE, "field_calls": 9900, "model_updates": 0, "optimizer_updates": 0,
            "training_authorized": False, "replay_accepted": True, "state_unchanged": True,
            "model_hash_before": metrics.MODEL_HASH, "model_hash_after": metrics.MODEL_HASH,
            "completed_windows": 66, "completed_chains": 4, "inclusive_elapsed_seconds": 1}


def timing(arrays):
    rows = []
    for steps in metrics.STEPS:
        for si, seed in enumerate(metrics.SEEDS):
            seconds = [steps*.001 + wi*.0001 + si*.001 for wi in range(16)]
            rows.append({"steps": steps, "seed": seed, "repetition": 0,
                         "window_seconds": seconds, "window_field_calls": [steps*4]*16,
                         "sampling_seconds": sum(seconds), "first_window_seconds": seconds[0],
                         "later_windows_seconds": sum(seconds[1:]),
                         "normalized_sha256": metrics.array_sha(arrays["step_"+str(steps)][si])})
    return {"status": "WORKER_TIMING_DESCRIPTIVE_ONLY", "actual_field_calls": 9900,
            "model_updates": 0, "replay_accepted": True, "timing_scope": metrics.canonical_timing_scope(),
            "repetitions": rows, "warmups": [{"steps": s, "seed": metrics.SEEDS[0], "window_index": 0,
                                             "field_calls": s*4, "sampling_seconds": s*.001} for s in metrics.STEPS]}


class Batch4MetricsChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.joints, cls.faces = names()
        cls.clips = ["synthetic_0", "synthetic_1", "synthetic_2", "synthetic_3"]
        cls.arrays = outputs()
        cls.bank = bank(cls.arrays)
        cls.report = metrics.build_metrics(cls.arrays, cls.bank, timing(cls.arrays), completion(),
                                           cls.joints, cls.faces, cls.clips, NoBudget())

    def test_complete_nested_scientific_support_and_explicit_limits(self):
        quality = self.report["quality"]
        self.assertEqual([len(quality[key]) for key in
                          ("condition_panels", "paired_changes", "gt_identity_controls", "two_seed_responses")],
                         [90, 45, 12, 30])
        support = quality["full_pooled_support_per_condition"]
        self.assertEqual((support["generated_frame_slots"], support["unique_gt_frames"],
                          support["independent_source_count"], support["arm_pck_denominator"]), (1440, 720, 4, 11520))
        self.assertTrue(support["seeds_are_nested_within_source"])
        self.assertFalse(support["windows_are_independent_samples"])
        self.assertFalse(support["population_inference"])
        for key in ("scientific_admission", "formal_main_table_admitted", "training_authorized", "default_changed"):
            self.assertFalse(self.report[key])
        self.assertEqual(self.report["model_calls_by_analyzer"], 0)

    def test_each_original_source_and_seed_has_unpooled_panels(self):
        panels = self.report["quality"]["condition_panels"]
        rows = [row for row in panels if row["steps"] == 25 and row["stage"] == "full"]
        self.assertEqual(len(rows), 15)
        self.assertEqual(sum(row["scope"] == "clip_seed" for row in rows), 8)
        self.assertEqual(sum(row["scope"] == "clip_pooled_seeds" for row in rows), 4)
        self.assertEqual(sum(row["scope"] == "seed_pooled_clips" for row in rows), 2)
        self.assertEqual(sum(row["scope"] == "pooled" for row in rows), 1)
        for row in rows:
            if row["scope"] == "clip_pooled_seeds":
                self.assertEqual((row["clip_seed_chain_count"], row["unique_gt_frames"]), (2, 180))

    def test_identity_prediction_is_zero_error_and_perfect_pck(self):
        for row in self.report["quality"]["condition_panels"]:
            for group in row["statistics"]["pose"].values():
                self.assertEqual(group["pck_strict"], 1)
                self.assertEqual(group["pose_rms_deg"], 0)
            for group in row["statistics"]["face"].values():
                self.assertEqual(group["rmse"], 0)
            self.assertEqual(row["dynamics"]["pose"]["arm"]["jerk"]["matched_error_rms"], 0)

    def test_undefined_gt_ratio_preserves_denominator_without_invented_score(self):
        row = self.report["quality"]["condition_panels"][0]["dynamics"]["pose"]["arm"]["speed"]
        self.assertEqual(row["gt_rms"], 0)
        self.assertIsNone(row["ratio_to_gt"])

    def test_join_has_exactly180_commits_in_source_seed_axes(self):
        physical = np.zeros((2, 4, 184, 192), np.float32)
        for si in range(2):
            for ci in range(4):
                physical[si, ci, :, 0] = np.arange(184)+1000*si+100*ci
        joined = metrics.join_windows(outputs(physical)["step_25"])
        self.assertEqual(joined.shape, (2, 4, 180, 192))
        np.testing.assert_array_equal(joined[..., 0], physical[:, :, :180, 0])

    def test_signedzero_history_ulp_and_wrong_batch_rejected(self):
        values = self.arrays["step_25"].copy()
        values[0, 0, 1, 0, 0] = -0.
        with self.assertRaisesRegex(metrics.MetricsError, "immediately previous"):
            metrics.validate_own_history(values)
        values = self.arrays["step_25"].copy()
        values[0, 0, 1, 0, 0] = np.nextafter(np.float32(0), np.float32(1))
        with self.assertRaises(metrics.MetricsError):
            metrics.validate_own_history(values)
        for value in (self.arrays["step_25"][:, :2], self.arrays["step_25"].astype(np.float64)):
            with self.assertRaises(metrics.MetricsError):
                metrics.validate_own_history(value)

    def test_archive_signedzero_rejected_before_quality_work(self):
        data = copy.deepcopy(self.arrays)
        data["step_50"][..., 0] = -0.
        with mock.patch.object(metrics, "quality_report", side_effect=AssertionError("must not score")), \
             self.assertRaisesRegex(metrics.MetricsError, "bitwise replay before"):
            metrics.build_metrics(data, self.bank, timing(data), completion(), self.joints, self.faces, self.clips, NoBudget())

    def test_completion_bool_counts_partial_and_wall_rejected(self):
        for key, value in (("status", "PENDING"), ("field_calls", 9899), ("model_updates", False),
                           ("completed_windows", 65), ("completed_chains", 3), ("state_unchanged", False),
                           ("replay_accepted", False), ("model_hash_after", "a"*64), ("inclusive_elapsed_seconds", 900.1)):
            data = completion(); data[key] = value
            with self.subTest(key=key), self.assertRaises(metrics.MetricsError):
                metrics.validate_completion(data)

    def test_timing_measures200_batched_calls_not800_clip_calls(self):
        measured = self.report["timing"]
        self.assertEqual(measured["actual_field_calls_including_warmup"], 9900)
        self.assertEqual([row["analytic_nfe_per_batched_window"] for row in measured["aggregates"]], [200, 100])
        self.assertEqual([row["clip_slots_per_batch"] for row in measured["aggregates"]], [4, 4])
        self.assertFalse(measured["repeated_timing_consistency_evaluated"])
        self.assertFalse(measured["steady_state_timing_claim"])

    def test_timing_scope_order_actualcalls_and_payload_hash_enforced(self):
        for key, value in (("actual_field_calls", 39600), ("timing_scope", "cold_single_window")):
            data = timing(self.arrays); data[key] = value
            with self.subTest(key=key), self.assertRaises(metrics.MetricsError):
                metrics.timing_report(data, self.arrays, completion())
        data = timing(self.arrays); data["repetitions"].reverse()
        with self.assertRaises(metrics.MetricsError):
            metrics.timing_report(data, self.arrays, completion())
        for key, value in (("window_field_calls", [800]*16), ("normalized_sha256", "a"*64),
                           ("sampling_seconds", 5), ("repetition", True)):
            data = timing(self.arrays); data["repetitions"][0][key] = value
            with self.subTest(key=key), self.assertRaises(metrics.MetricsError):
                metrics.timing_report(data, self.arrays, completion())

    def test_frozen_batch2_shape_functions_are_never_called(self):
        with mock.patch.object(metrics.frozen, "decode", side_effect=AssertionError("old2 decode")), \
             mock.patch.object(metrics.frozen, "validate_own_history", side_effect=AssertionError("old2 history")), \
             mock.patch.object(metrics.frozen, "quality_report", side_effect=AssertionError("old2 report")), \
             mock.patch.object(metrics.old_seams, "build_report", side_effect=AssertionError("old2 seam")), \
             mock.patch.object(metrics.old_metrics, "timing_report", side_effect=AssertionError("old2 timing")):
            data = metrics.build_metrics(self.arrays, self.bank, timing(self.arrays), completion(),
                                         self.joints, self.faces, self.clips, NoBudget())
            self.assertEqual(len(data["quality"]["condition_panels"]), 90)

    def test_no_derivative_crosses_large_different_constant_sources(self):
        physical = np.zeros((2, 4, 184, 192), np.float32)
        for ci in range(4):
            physical[:, ci, :, :141] = ci*.1
            physical[:, ci, :, 141:] = ci*10.
        data = outputs(physical)
        quality = metrics.quality_report(data, bank(data), self.joints, self.faces, self.clips, NoBudget())
        for row in quality["condition_panels"]:
            for kind in ("pose", "face"):
                for group in row["dynamics"][kind].values():
                    self.assertLess(abs(group["speed"]["prediction_rms"]), 1e-9)
                    self.assertLess(abs(group["jerk"]["prediction_rms"]), 1e-9)
            self.assertEqual(row["dynamics"]["cross_chain_stencils"], 0)

    def test_cubic_translation_free_face_jerk_matches_analytic_third_difference(self):
        frames = np.arange(184, dtype=np.float64)
        face = np.repeat((frames**3*.001)[:, None], 51, axis=1)
        axis = np.zeros((184, 141))
        samples = metrics.dynamic_samples(axis, face, axis, np.zeros_like(face), 0, 180)
        np.testing.assert_allclose(samples["p_face_jerk"], 6*.001*15**3, rtol=0, atol=1e-7)
        groups, facegroups = metrics.regions.groups_from_names(self.joints, self.faces)
        pooled = metrics.summarize_dynamics([samples, samples], groups, facegroups, NoBudget())
        self.assertAlmostEqual(pooled["face"]["all"]["jerk"]["prediction_rms"], 20.25, places=7)
        self.assertEqual(pooled["face"]["all"]["jerk"]["sample_count"], 2*177*51)

    def test_constant_axis_angular_velocity_has_zero_jerk_proxy(self):
        frames = np.arange(184, dtype=np.float64)
        axis = np.zeros((184, 47, 3)); axis[..., 0] = frames[:, None]*.001
        face = np.zeros((184, 51))
        sample = metrics.dynamic_samples(axis.reshape(184, 141), face, np.zeros((184,141)), face, 0, 180)
        np.testing.assert_allclose(sample["p_speed"][..., 0], np.rad2deg(.001)*15, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(sample["p_jerk"], 0, rtol=0, atol=1e-9)

    def test_stage_edges_and_stencils_do_not_reach_prior_stage(self):
        axis = np.zeros((184, 141)); face = np.zeros((184, 51))
        for stage, expected in (("full", (179,177,45)), ("first30", (29,27,0)), ("later150", (149,147,42))):
            start, end = metrics.STAGES[stage]
            sample = metrics.dynamic_samples(axis, face, axis, face, start, end)
            self.assertEqual((len(sample["p_speed"]), len(sample["p_jerk"]), int(sample["seam"].sum())), expected)

    def test_seed_response_retains_each_source_and_analytic_distance(self):
        physical = np.zeros((2,4,184,192), np.float32)
        physical[1,...,0] = .01
        physical[1,...,141:] = .3
        data = outputs(physical)
        quality = metrics.quality_report(data, bank(data), self.joints, self.faces, self.clips, NoBudget())
        responses = [row for row in quality["two_seed_responses"] if row["stage"] == "full" and row["steps"] == 50]
        self.assertEqual(len(responses), 5)
        expected = np.rad2deg(float(np.float32(.01)))/np.sqrt(47)
        for row in responses:
            self.assertAlmostEqual(row["pose_distance_rms_deg"]["all"], expected, places=10)
            self.assertAlmostEqual(row["face_distance_rmse"]["all"], float(np.float32(.3)), places=10)
            self.assertFalse(row["population_diversity_claim"])

    def test_batch4_individual_formula_matches_frozen_two_clip_reference(self):
        rng = np.random.RandomState(120)
        physical = rng.normal(0,.001,(2,4,184,192)).astype(np.float32)
        data = outputs(physical)
        quality = metrics.quality_report(data, bank(data), self.joints, self.faces, self.clips, NoBudget())
        for start in (0,2):
            olddata = {key:value[:,start:start+2].copy() for key,value in data.items()}
            oldbank = bank(data)
            oldbank["raw_gt_axis_angle"] = oldbank["raw_gt_axis_angle"][start:start+2]
            oldbank["raw_gt_face"] = oldbank["raw_gt_face"][start:start+2]
            oldquality = metrics.frozen.quality_report(olddata, oldbank, self.joints, self.faces, self.clips[start:start+2], NoBudget())
            lookup = {(row["steps"],row["stage"],row["scope"],row.get("clip"),row.get("seed")):row for row in quality["condition_panels"]}
            for row in oldquality["condition_panels"]:
                if row["scope"] == "pooled":
                    continue
                key = (row["steps"],row["stage"],row["scope"],row.get("clip"),row.get("seed"))
                self.assertEqual(row["statistics"], lookup[key]["statistics"])
                self.assertEqual(row["dynamics"], lookup[key]["dynamics"])

    def test_seam_support_rank_ties_and_chain_energy_identity(self):
        seam = self.report["seams"]
        self.assertEqual([len(seam[key]) for key in ("boundary_cases", "chain_summaries", "source_clip_summaries",
                                                    "paired_boundary_changes", "paired_chain_changes", "rankings")],
                         [240,16,8,120,8,48])
        self.assertEqual(seam["support"]["stencils_per_chain"], {"all":177,"seam":45,"interior":132})
        for ranking in seam["rankings"]:
            self.assertEqual([row["boundary_frame"] for row in ranking["ranked_boundaries"]], list(range(30,180,10)))
        for row in seam["chain_summaries"]:
            for kind in ("pose", "face"):
                for group in row[kind].values():
                    self.assertEqual(group["all_stencil_count"], 177)
                    for value in group["energy"].values():
                        self.assertTrue(value["decomposition_verified"])

    def test_boundary_mask_exactly_three_stencils_and_unique45(self):
        masks, seam = metrics.stencil_masks()
        self.assertEqual((seam.sum(), (~seam).sum()), (45,132))
        for boundary, mask in masks.items():
            np.testing.assert_array_equal(np.flatnonzero(mask), [boundary-3,boundary-2,boundary-1])

    def test_full_seam_pool_counts_only_within_chain_stencils(self):
        rows = self.report["seams"]["pooled_summaries"]
        self.assertEqual((len(rows), len(self.report["seams"]["paired_pooled_changes"])), (6,3))
        for row in rows:
            count = 8 if row["scope"] == "pooled" else 4
            self.assertEqual((row["chain_count"],row["unique_gt_frames"]),(count,720))
            stats = row["pose"]["arm"]
            self.assertEqual((stats["all_stencil_count"],stats["seam_stencil_count"],stats["interior_stencil_count"]),
                             (177*count,45*count,132*count))

    def test_seam_energy_uses_squares_before_rms_pool(self):
        a,b = np.ones((177,3)), np.full((177,3),3.)
        _, mask = metrics.stencil_masks()
        value = metrics.split_jerk(np.concatenate([a,b]),np.zeros((354,3)),np.tile(mask,2))
        self.assertAlmostEqual(value["jerk"]["all"]["prediction_rms"], np.sqrt(5), places=12)
        self.assertNotEqual(value["jerk"]["all"]["prediction_rms"],2.)
        self.assertAlmostEqual(value["energy"]["prediction"]["seam_energy_fraction"],45/177,places=12)

    def test_decode_keeps_effective_aa_std_and_raw_face_units(self):
        value = copy.deepcopy(self.bank)
        value["aa_std"][:] = .01
        value["face_std"][:] = .003
        value["face_mean"][:] = -1
        aa, face = metrics.decode(self.arrays["step_25"], value)
        self.assertTrue(np.all(aa==0))
        np.testing.assert_allclose(face, -1+float(np.float32(.2))*float(np.float32(.003)),rtol=0,atol=1e-15)
        value["aa_std"][0]=.001
        with self.assertRaises(metrics.MetricsError):
            metrics.decode(self.arrays["step_25"],value)

    def test_default_cli_validates_without_runtime_arrays_or_scoring(self):
        protocol={"schema":metrics.RUNTIME_SCHEMA,"output_dir":metrics.OUT_REL,"execution_ready":False}
        contract=types.SimpleNamespace(validate_protocol=mock.Mock(return_value=protocol))
        with mock.patch.dict(sys.modules,e9_batch4_quality_first_contract_v1=contract), \
             mock.patch.object(metrics,"load_normalized",side_effect=AssertionError("prediction load")), \
             mock.patch.object(metrics,"build_metrics",side_effect=AssertionError("score")), \
             mock.patch.object(sys,"stdout",new_callable=io.StringIO) as stream:
            self.assertEqual(metrics.main(["fixture.json"]),0)
        self.assertIn("VALIDATED_ONLY_NO_MODEL_OR_METRICS_EXECUTION",stream.getvalue())
        self.assertNotIn("torch",sys.modules)

    def test_cpu_unready_rejected_before_completed_runtime_read(self):
        contract=types.SimpleNamespace(validate_protocol=lambda *args,**kw:
                                      {"schema":metrics.RUNTIME_SCHEMA,"output_dir":metrics.OUT_REL,"execution_ready":False})
        with mock.patch.dict(sys.modules,e9_batch4_quality_first_contract_v1=contract), \
             mock.patch.object(metrics,"regular_file",side_effect=AssertionError("must not read")), \
             self.assertRaisesRegex(metrics.MetricsError,"prepared CPU protocol"):
            metrics.main(["fixture.json","--analyze"])

    def test_pending_completion_rejected_before_runtime_helper_or_array_load(self):
        protocol={"schema":metrics.RUNTIME_SCHEMA,"output_dir":metrics.OUT_REL,"execution_ready":True}
        contract=types.SimpleNamespace(validate_protocol=lambda *args,**kw:protocol)
        runtime=types.SimpleNamespace(validate_completed_runtime=mock.Mock(side_effect=AssertionError("must not load arrays")))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); folder=root/metrics.OUT_REL/"runtime"; folder.mkdir(parents=True)
            record=completion(); record["status"]="PENDING"
            (folder/"runtime_completion.json").write_text(json.dumps(record),encoding="utf-8")
            with mock.patch.object(metrics,"ROOT",root), \
                 mock.patch.dict(sys.modules,e9_batch4_quality_first_contract_v1=contract,run_e9_batch4_quality_first_v1=runtime), \
                 mock.patch.object(metrics,"build_metrics",side_effect=AssertionError("score")), \
                 self.assertRaisesRegex(metrics.MetricsError,"completed runtime status"):
                metrics.main(["fixture.json","--analyze"])
            runtime.validate_completed_runtime.assert_not_called()
            self.assertFalse((root/metrics.METRICS_REL).exists())

    def test_failed_full_inventory_cleanup_gate_prevents_quality_and_publication(self):
        protocol={"schema":metrics.RUNTIME_SCHEMA,"output_dir":metrics.OUT_REL,"execution_ready":True}
        contract=types.SimpleNamespace(validate_protocol=lambda *args,**kw:protocol)
        runtime=types.SimpleNamespace(validate_completed_runtime=mock.Mock(side_effect=metrics.MetricsError("owned cleanup failed")))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); folder=root/metrics.OUT_REL/"runtime"; folder.mkdir(parents=True)
            (folder/"runtime_completion.json").write_text(json.dumps(completion()),encoding="utf-8")
            with mock.patch.object(metrics,"ROOT",root), \
                 mock.patch.dict(sys.modules,e9_batch4_quality_first_contract_v1=contract,run_e9_batch4_quality_first_v1=runtime), \
                 mock.patch.object(metrics,"build_metrics",side_effect=AssertionError("score")), \
                 self.assertRaisesRegex(metrics.MetricsError,"cleanup failed"):
                metrics.main(["fixture.json","--analyze"])
            runtime.validate_completed_runtime.assert_called_once()
            self.assertFalse((root/metrics.METRICS_REL).exists())

    def test_successful_cpu_publication_uses_sibling_and_preserves_runtime_files(self):
        protocol={"schema":metrics.RUNTIME_SCHEMA,"output_dir":metrics.OUT_REL,"execution_ready":True,
                  "backend_identity_protocol":{"joint_names":self.joints,"facial_names":self.faces},
                  "clips":[{"clip":name} for name in self.clips]}
        archive={"seed"+str(seed):self.arrays["step_50"][si].copy() for si,seed in enumerate(metrics.SEEDS)}
        contract=types.SimpleNamespace(validate_protocol=lambda *args,**kw:protocol,
                                      load_bank=lambda *args,**kw:(self.bank,archive))
        runtime=types.SimpleNamespace(validate_completed_runtime=mock.Mock(return_value={
            "arrays":self.arrays,"timing":timing(self.arrays),"protocol":protocol}))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); folder=root/metrics.OUT_REL/"runtime"; folder.mkdir(parents=True)
            record=completion(); record["hashes"]={"fixture":"synthetic_only"}
            (folder/"runtime_completion.json").write_text(json.dumps(record),encoding="utf-8")
            protocol_path=root/"fixture.json"; protocol_path.write_text(json.dumps(protocol),encoding="utf-8")
            before={path.name:metrics.sha_file(path) for path in folder.iterdir()}
            with mock.patch.object(metrics,"ROOT",root), \
                 mock.patch.dict(sys.modules,e9_batch4_quality_first_contract_v1=contract,run_e9_batch4_quality_first_v1=runtime), \
                 mock.patch.object(metrics,"build_metrics",return_value={"resources":{}}), \
                 mock.patch.object(sys,"stdout",new_callable=io.StringIO):
                self.assertEqual(metrics.main([str(protocol_path),"--analyze"]),0)
            after={path.name:metrics.sha_file(path) for path in folder.iterdir()}
            self.assertEqual(before,after)
            self.assertTrue((root/metrics.METRICS_REL/metrics.REPORT_NAME).is_file())
            self.assertTrue((root/metrics.METRICS_REL/metrics.SEAL_NAME).is_file())
            self.assertEqual(runtime.validate_completed_runtime.call_count,2)

    def test_archive_wrong_dtype_batch_extra_member_and_compressed_bomb_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"output.npz"
            np.savez_compressed(path,**self.arrays)
            self.assertEqual(metrics.load_normalized(path)["step_50"].shape,metrics.SHAPE)
            for data in ({**self.arrays,"step_50":self.arrays["step_50"].astype(np.float64)},
                         {**self.arrays,"step_50":self.arrays["step_50"][:,:2]},
                         {**self.arrays,"extra":np.zeros(1)}):
                np.savez_compressed(path,**data)
                with self.assertRaises(metrics.MetricsError):
                    metrics.load_normalized(path)
            with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("step_50.npy",b"0"*4000000)
                archive.writestr("step_25.npy",b"0")
            with self.assertRaisesRegex(metrics.MetricsError,"uncompressed"):
                metrics.load_normalized(path)

    def test_budget_stop_prevents_quality_publication(self):
        class Stopped(NoBudget):
            def check(self):
                raise metrics.regions.ResourceStop("fixture deadline")
        with mock.patch.object(metrics,"quality_report",side_effect=AssertionError("must not score")), \
             self.assertRaises(metrics.regions.ResourceStop):
            metrics.build_metrics(self.arrays,self.bank,timing(self.arrays),completion(),self.joints,self.faces,self.clips,Stopped())

    def test_exclusive_publication_binds_report_and_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/metrics.REPORT_NAME
            receipt=metrics.publish_report(path,copy.deepcopy(self.report),NoBudget())
            self.assertEqual(receipt["metrics_sha256"],metrics.sha_file(path))
            self.assertEqual(json.loads(path.with_name(metrics.SEAL_NAME).read_text()),receipt)
            with self.assertRaisesRegex(metrics.MetricsError,"refuses overwrite"):
                metrics.publish_report(path,copy.deepcopy(self.report),NoBudget())

    def test_late_publication_stop_retains_stages_and_removes_own_success_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/metrics.REPORT_NAME
            class Late(NoBudget):
                def check(self):
                    if path.with_name(metrics.SEAL_NAME).exists():
                        raise metrics.regions.ResourceStop("fixture late")
            with self.assertRaises(metrics.regions.ResourceStop):
                metrics.publish_report(path,copy.deepcopy(self.report),Late())
            self.assertFalse(path.exists())
            self.assertFalse(path.with_name(metrics.SEAL_NAME).exists())
            self.assertTrue(path.with_name(metrics.PENDING_NAME).exists())
            self.assertTrue(path.with_name(metrics.SEAL_PENDING_NAME).exists())

    def test_shared_report_receipt_encoded_byte_cap(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/metrics.REPORT_NAME
            with mock.patch.object(metrics,"MAX_EXPORT_BYTES",550), \
                 self.assertRaisesRegex(metrics.MetricsError,"shared metrics/receipt"):
                metrics.publish_report(path,{"resources":{},"payload":"x"*300},NoBudget())
            self.assertFalse(path.exists())
            self.assertFalse(path.with_name(metrics.SEAL_NAME).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
