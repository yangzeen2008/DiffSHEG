"""Synthetic CPU seam/identity tests; never model or production array execution."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"assets"))
sys.path.insert(0, str(ROOT/"tests/regression"))
import analyze_e9_solver_seams_v1 as seams
import e9_solver_quality_first_v2_metrics_checks as upstream_fixture


class NoBudget:
    peak_rss = 0
    started = 0
    def clock(self):
        return .25
    def check(self):
        pass


def names():
    return (seams.regions.literal_names(ROOT/"datasets/beat_bvh_layout.py", "CANONICAL_SPINE_NECK_141_JOINTS"),
            seams.regions.literal_names(ROOT/"utils/deployment_contract.py", "FACIAL_CHANNELS"))


def windowed(sequence):
    return np.stack([sequence[:, :, wi*10:wi*10+34] for wi in range(16)], axis=2).astype(np.float32)


def arrays():
    sequence = np.zeros((2, 2, 184, 192), np.float32)
    sequence[0, 0, 30, 141] = .25
    return {"step_50": windowed(sequence), "step_25": windowed(sequence*.5)}


def bank(outputs):
    return {"aa_mean": np.zeros(141, np.float32), "aa_std": np.ones(141, np.float32),
            "face_mean": np.zeros(51, np.float32), "face_std": np.ones(51, np.float32),
            "raw_gt_axis_angle": np.zeros((2, 184, 141), np.float64), "raw_gt_face": np.zeros((2, 184, 51), np.float64),
            "archived_e9": outputs["step_50"].copy()}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def metadata_fixture(root, outputs):
    """Synthetic sealed metadata graph under the real relative whitelist.

    The old runtime source/checkpoint validation alone is mocked; its inventory
    and all new SHA/completion/seal gates run as production code.
    """
    run = root/seams.OLD_RUN
    run.mkdir(parents=True)
    complete = upstream_fixture.fixture(run, outputs)
    backend = {"historical_identity": {"encoder_state_sha256": seams.completed_metrics.MODEL_HASH}, "inputs": {}}
    for key in ("bank", "archived_e9", "aa_mean", "aa_std", "face_mean", "face_std"):
        relative = seams.INPUT_PATHS[key]
        path = root/relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"fixture_only_not_arrays")
        backend["inputs"][key] = seams.binding(relative, root)
    for relative in (*seams.NEW_SOURCES, "assets/analyze_e9_solver_comparison.py"):
        path = root/relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"fixture_only_source")
    old = {"schema": seams.completed_metrics.RUNTIME_SCHEMA, "output_dir": seams.completed_metrics.OUT_REL,
           "execution_ready": True, "backend_identity_protocol": backend,
           "source_hashes": {"assets/analyze_e9_solver_comparison.py": seams.sha_file(root/"assets/analyze_e9_solver_comparison.py")}}
    write(root/seams.PROTO_REL, old)
    protocol_sha = seams.sha_file(root/seams.PROTO_REL)
    complete["protocol_sha256"] = complete["hashes"]["protocol"] = protocol_sha
    worker = json.loads((run/"worker_report.json").read_text()); worker["protocol_sha256"] = protocol_sha
    write(run/"worker_report.json", worker); upstream_fixture.refresh(run, complete, "worker_report")
    write(root/seams.INPUT_PATHS["runtime_completion"], complete)
    quality = {"schema": seams.completed_metrics.SCHEMA, "status": "COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW",
               "model_calls_by_analyzer": 0, "gpu_calls_by_analyzer": 0, "optimizer_updates": 0,
               "training_authorized": False, "formal_main_table_admitted": False,
               "quality": {"condition_panels": [{}]*42, "paired_changes": [{}]*21,
                           "gt_identity_controls": [{}]*6, "two_seed_responses": [{}]*18},
               "bindings": {"protocol_sha256": protocol_sha,
                            "completion_sha256": seams.sha_file(root/seams.INPUT_PATHS["runtime_completion"]),
                            "runtime_artifact_hashes": complete["hashes"]}}
    quality_path = root/seams.INPUT_PATHS["quality_metrics"]; write(quality_path, quality)
    write(root/seams.INPUT_PATHS["quality_metrics_completion"], {"schema": seams.completed_metrics.SCHEMA,
          "status": quality["status"], "metrics_path": seams.completed_metrics.REPORT_NAME,
          "metrics_sha256": seams.sha_file(quality_path), "bytes": quality_path.stat().st_size})
    terminal = {"status": seams.completed_metrics.COMPLETE, "completed": True, "cleanup_verified": True,
                "fixture_only": False, "actual_field_calls": 9900, "completed_windows": 66,
                "completed_chains": 4, "protocol_sha256": protocol_sha}
    write(root/seams.INPUT_PATHS["terminal_manifest"], terminal)
    write(root/seams.INPUT_PATHS["independent_review"], {"status": "PASS_INDEPENDENT_QUALITY_FIRST_RUNTIME",
          "fixture_only": False, "torch_imported": False, "model_calls": 0, "cuda_calls": 0,
          "parent_terminal_sha256": seams.sha_file(root/seams.INPUT_PATHS["terminal_manifest"]),
          "final_completion_sha256": seams.sha_file(root/seams.INPUT_PATHS["runtime_completion"]), "protocol_sha256": protocol_sha})
    inputs = {key: seams.binding(relative, root) for key, relative in seams.INPUT_PATHS.items()}
    sources = {**old["source_hashes"], **{path: seams.sha_file(root/path) for path in seams.NEW_SOURCES}}
    protocol = {"schema": seams.SCHEMA, "output_dir": seams.OUT_REL, "status": "FROZEN_CPU_ONLY_SEAM_ANALYSIS",
                "execution_ready": False, "cpu_analysis_authorized": True, "sealed_holdout_read": False,
                "spec": copy.deepcopy(seams.SPEC), "resource_caps": copy.deepcopy(seams.CAPS),
                "inputs": inputs, "source_hashes": sources}
    return protocol, old


class SeamChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.joints, cls.faces = names()
        cls.outputs = arrays()
        cls.input_bank = bank(cls.outputs)
        cls.report = seams.build_report(cls.outputs, cls.input_bank, cls.joints, cls.faces, seams.CLIPS, NoBudget())

    def test_exact120_cases_15_boundaries_three_stencils(self):
        self.assertEqual(len(self.report["boundary_cases"]), 120)
        identities = {(r["steps"], r["seed"], r["clip"], r["boundary_frame"]) for r in self.report["boundary_cases"]}
        self.assertEqual(len(identities), 120)
        for row in self.report["boundary_cases"]:
            b = row["boundary_frame"]
            self.assertEqual(row["jerk_stencil_starts"], [b-3, b-2, b-1])
            self.assertEqual(row["stencil_frames"], [[t,t+1,t+2,t+3] for t in range(b-3,b)])
            self.assertEqual(row["boundary_edge"], [b-1, b])
            self.assertEqual([len(row[k]) for k in ("pose", "face")], [5,5])
            self.assertTrue(all(x["jerk"]["stencil_count"] == 3 for x in row["face"].values()))

    def test_mask_denominators45_132_177(self):
        masks, seam = seams.stencil_masks()
        self.assertEqual((seam.sum(), (~seam).sum(), len(seam)), (45,132,177))
        self.assertEqual(set(np.where(seam)[0]), {t for b in seams.BOUNDARIES for t in range(b-3,b)})
        for b, mask in masks.items():
            self.assertEqual(np.where(mask)[0].tolist(), [b-3,b-2,b-1])
        for row in self.report["chain_summaries"]:
            for kind in ("pose", "face"):
                for group in row[kind].values():
                    self.assertEqual([group[k+"_stencil_count"] for k in ("all","seam","interior")], [177,45,132])

    def test_impulse_face_formula_independently(self):
        row = self.report["boundary_cases"][0]
        # The impulse is channel0; verify its group containing that channel.
        group = next(name for name, ids in self.report["face_groups"].items() if ids == [0]) if [0] in self.report["face_groups"].values() else "all"
        n = len(self.report["face_groups"][group])
        expected = .25*15**3*np.sqrt(19/(3*n))
        self.assertAlmostEqual(row["face"][group]["jerk"]["prediction_rms"], expected)
        self.assertAlmostEqual(row["face"]["all"]["edge"]["prediction_delta_rms"], .25/np.sqrt(51))
        self.assertEqual(row["face"]["all"]["edge"]["prediction_delta_max_abs"], .25)

    def test_energy_decomposition_and_impulse95percent_seam(self):
        group = self.report["chain_summaries"][0]["face"]["all"]
        self.assertAlmostEqual(group["energy"]["prediction"]["seam_energy_fraction"], .95)
        self.assertAlmostEqual(group["energy"]["prediction"]["interior_energy_fraction"], .05)
        for row in self.report["chain_summaries"]+self.report["source_clip_summaries"]:
            for kind in ("pose", "face"):
                for group in row[kind].values():
                    for energy in group["energy"].values():
                        self.assertTrue(energy["decomposition_verified"])
                        self.assertAlmostEqual(energy["all_sum_squares"], energy["seam_sum_squares"]+energy["interior_sum_squares"])

    def test_ratio_zero_epsilon_is_none_and_larger_nonzero_preserved(self):
        self.assertIsNone(seams.ratio(1,0))
        self.assertIsNone(seams.ratio(1,1e-12))
        self.assertIsNone(seams.ratio(1,1e-13))
        self.assertEqual(seams.ratio(1,1e-11), 1e11)
        self.assertEqual(seams.SPEC["ratio_denominator_epsilon"],1e-12)
        row = self.report["boundary_cases"][0]
        self.assertIsNone(row["face"]["all"]["jerk"]["ratio_to_gt"])
        self.assertIsNone(row["pose"]["arm"]["jerk"]["prediction_over_chain_interior_rms"])
        self.assertGreater(row["face"]["all"]["jerk"]["prediction_over_chain_interior_rms"],1)
        self.assertIsNone(self.report["chain_summaries"][0]["pose"]["arm"]["energy"]["prediction"]["seam_energy_fraction"])

    def test_chain_isolation_no_cross_clip_seed_stencil(self):
        for row in self.report["boundary_cases"]:
            if row["seed"] != seams.contract.SEEDS[0] or row["clip"] != seams.CLIPS[0]:
                self.assertEqual(row["face"]["all"]["jerk"]["prediction_rms"],0)
        sequence = np.zeros((2,2,184,192), np.float32)
        for si in range(2):
            for ci in range(2):
                sequence[si,ci,:,:141] = (si*2+ci)*.1
                sequence[si,ci,:,141:] = (si*2+ci)*.2
        outputs = {"step_50":windowed(sequence), "step_25":windowed(sequence)}
        report = seams.build_report(outputs, bank(outputs), self.joints, self.faces, seams.CLIPS, NoBudget())
        self.assertEqual(report["support"]["cross_chain_stencils"],0)
        for row in report["chain_summaries"]:
            self.assertEqual(row["pose"]["all"]["jerk"]["all"]["prediction_rms"],0)
            self.assertEqual(row["face"]["all"]["jerk"]["all"]["prediction_rms"],0)

    def test_pool_energy_by_source_clip_before_root(self):
        a = self.report["chain_summaries"][0]["face"]["all"]["jerk"]["seam"]["prediction_rms"]
        pooled = self.report["source_clip_summaries"][0]["face"]["all"]
        self.assertEqual(pooled["all_stencil_count"],354)
        self.assertEqual(pooled["seam_stencil_count"],90)
        self.assertAlmostEqual(pooled["jerk"]["seam"]["prediction_rms"], a/np.sqrt(2))
        self.assertNotAlmostEqual(pooled["jerk"]["seam"]["prediction_rms"], a/2)
        self.assertEqual([r["clip"] for r in self.report["source_clip_summaries"]],list(seams.CLIPS)*2)

    def test_step25_pairs_keep_seed_clip_boundary_identity(self):
        self.assertEqual(len(self.report["paired_boundary_changes"]),60)
        self.assertEqual(len(self.report["paired_chain_changes"]),4)
        row = self.report["paired_boundary_changes"][0]["face"]["all"]
        self.assertAlmostEqual(row["jerk"]["prediction_rms"]["ratio_25_over_50"], .5)
        self.assertAlmostEqual(row["jerk"]["prediction_sum_squares"]["ratio_25_over_50"],.25)
        self.assertAlmostEqual(row["edge"]["prediction_delta_rms"]["ratio_25_over_50"],.5)
        for row in self.report["paired_chain_changes"]:
            for kind in ("pose","face"):
                for group in row[kind].values():
                    for energy in group["energy"].values():
                        self.assertNotIn("decomposition_residual",energy)

    def test_predeclared_rankings_retain_all_cases_and_tie_order(self):
        self.assertEqual(len(self.report["rankings"]),24)
        self.assertEqual({(r["kind"],r["group"]) for r in self.report["rankings"]},{("pose","arm"),("pose","finger"),("face","mouth_jaw")})
        for row in self.report["rankings"]:
            self.assertEqual(len(row["ranked_boundaries"]),15)
            self.assertEqual({r["boundary_frame"] for r in row["ranked_boundaries"]},set(seams.BOUNDARIES))
            if row["kind"] == "pose":
                self.assertEqual([r["boundary_frame"] for r in row["ranked_boundaries"]],list(seams.BOUNDARIES))

    def test_no_scientific_naturalness_causal_or_training_admission(self):
        for flag in ("scientific_admission","formal_main_table_admitted","training_authorized","default_changed","torch_imported"):
            self.assertFalse(self.report[flag])
        self.assertEqual((self.report["model_calls"],self.report["cuda_calls"],self.report["optimizer_updates"]),(0,0,0))
        self.assertFalse(self.report["support"]["boundaries_are_independent_source_samples"])
        self.assertFalse(self.report["spec"]["mechanism_or_causality_claim"])

    def test_full50_archive_signed_zero_rejected(self):
        outputs = copy.deepcopy(self.outputs); outputs["step_50"][...,0] = -0.
        with self.assertRaisesRegex(seams.MetricsError,"full50 exact"):
            seams.build_report(outputs,self.input_bank,self.joints,self.faces,seams.CLIPS,NoBudget())

    def test_shape_dtype_prefix_nonfinite_and_clip_rejected(self):
        for mutation in ("shape","dtype","prefix","nan","keys"):
            outputs = copy.deepcopy(self.outputs)
            if mutation == "shape": outputs["step_25"] = outputs["step_25"][:,:,:15]
            if mutation == "dtype": outputs["step_25"] = outputs["step_25"].astype(np.float64)
            if mutation == "prefix": outputs["step_25"][0,0,1,0,0] = .1
            if mutation == "nan": outputs["step_25"][...,141] = np.nan
            if mutation == "keys": outputs["step_100"] = outputs.pop("step_25")
            with self.subTest(mutation=mutation),self.assertRaises(seams.MetricsError):
                seams.build_report(outputs,self.input_bank,self.joints,self.faces,seams.CLIPS,NoBudget())
        with self.assertRaisesRegex(seams.MetricsError,"fixed already-open"):
            seams.build_report(self.outputs,self.input_bank,self.joints,self.faces,["unknown_a","unknown_b"],NoBudget())

    def test_pose_boundary_principal_angle_norm_rms(self):
        p,g = np.zeros((180,47,3)),np.zeros((180,47,3))
        p[30,0,0] = np.deg2rad(30); p[30,1,0] = np.deg2rad(60)
        row = seams.pose_edge(p,g,30,[0,1])
        self.assertAlmostEqual(row["prediction_angle_rms_deg"],np.sqrt((30**2+60**2)/2))
        self.assertAlmostEqual(row["prediction_angle_max_deg"],60)
        self.assertEqual(row["gt_angle_max_deg"],0)

    def test_budget_stop_before_numerical_work(self):
        class Stop(NoBudget):
            def check(self):raise seams.regions.ResourceStop("fixture stop")
        with mock.patch.object(seams.frozen,"decode",side_effect=AssertionError("must not decode")),self.assertRaises(seams.regions.ResourceStop):
            seams.build_report(self.outputs,self.input_bank,self.joints,self.faces,seams.CLIPS,Stop())

    def test18paths_schema_scientific_schedule_and_caps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); protocol,old = metadata_fixture(root,self.outputs); path = root/"new_protocol.json";write(path,protocol)
            self.assertEqual(len(protocol["inputs"]),18)
            seams.validate_protocol(path,root,verify_files=False)
            for field,value in (("schema","old"),("execution_ready",True),("cpu_analysis_authorized",False),("sealed_holdout_read",True)):
                changed = copy.deepcopy(protocol);changed[field]=value;write(path,changed)
                with self.subTest(field=field),self.assertRaises(seams.MetricsError):seams.validate_protocol(path,root,verify_files=False)
            for field in ("spec","resource_caps"):
                changed = copy.deepcopy(protocol)
                changed[field]["boundaries" if field=="spec" else "wall_seconds"] = [20,30] if field=="spec" else 61
                write(path,changed)
                with self.subTest(field=field),self.assertRaises(seams.MetricsError):seams.validate_protocol(path,root,verify_files=False)

    def test_input_sha_shape_and_path_whitelist(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);protocol,_=metadata_fixture(root,self.outputs)
            seams.verify_bindings(protocol["inputs"],root)
            (root/seams.INPUT_PATHS["normalized_outputs"]).write_bytes(b"changed")
            with self.assertRaisesRegex(seams.MetricsError,"byte identity|SHA"):seams.verify_bindings(protocol["inputs"],root)
            changed=copy.deepcopy(protocol);changed["inputs"]["bank"]["path"]="sealed/holdout.npz"
            path=root/"new_protocol.json";write(path,changed)
            with self.assertRaisesRegex(seams.MetricsError,"whitelist"):seams.validate_protocol(path,root,verify_files=False)

    def test_sealed_graph_and_successful_pending_backups_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);protocol,old=metadata_fixture(root,self.outputs)
            (root/seams.OLD_RUN/"quality_first_metrics.pending.json").write_bytes(b"sealed_success_backup")
            path=root/"new_protocol.json";write(path,protocol)
            with mock.patch("run_e9_solver_quality_first_v2.validate_protocol",return_value=old):
                self.assertEqual(seams.validate_protocol(path,root),protocol)
                made=seams.make_protocol(root)
                self.assertEqual(made,protocol)

    def test_partial_or_failed_original_runtime_rejected(self):
        for name in ("parent_failure.json","partial_outputs.npz","stop_requested.json"):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);protocol,old=metadata_fixture(root,self.outputs)
                (root/seams.OLD_RUN/name).write_bytes(b"fixture_failure")
                with mock.patch("run_e9_solver_quality_first_v2.validate_protocol",return_value=old),self.assertRaisesRegex(seams.MetricsError,"failure/partial"):
                    seams.validate_evidence_graph(protocol["inputs"],root)

    def test_metrics_seal_hash_and_parent_independent_join_rejected(self):
        for label,field,value in (("quality_metrics_completion","metrics_sha256","a"*64),
                                  ("terminal_manifest","completed",False),
                                  ("independent_review","final_completion_sha256","a"*64),
                                  ("independent_review","torch_imported",True)):
            with self.subTest(label=label,field=field),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);protocol,old=metadata_fixture(root,self.outputs)
                path=root/seams.INPUT_PATHS[label];value_json=json.loads(path.read_text());value_json[field]=value;write(path,value_json)
                protocol["inputs"][label]=seams.binding(seams.INPUT_PATHS[label],root)
                with mock.patch("run_e9_solver_quality_first_v2.validate_protocol",return_value=old),self.assertRaises(seams.MetricsError):
                    seams.validate_evidence_graph(protocol["inputs"],root)

    def test_runtime_zero_update_gate_survives_refreshed_shas(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);protocol,old=metadata_fixture(root,self.outputs)
            path=root/seams.INPUT_PATHS["runtime_completion"];complete=json.loads(path.read_text());complete["optimizer_updates"]=1;write(path,complete)
            protocol["inputs"]["runtime_completion"]=seams.binding(seams.INPUT_PATHS["runtime_completion"],root)
            with mock.patch("run_e9_solver_quality_first_v2.validate_protocol",return_value=old),self.assertRaisesRegex(seams.MetricsError,"zero optimizer"):
                seams.validate_evidence_graph(protocol["inputs"],root)

    def test_frozen_sources_rechecked_after_complete_graph(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);protocol,old=metadata_fixture(root,self.outputs)
            (root/seams.NEW_SOURCES[0]).write_bytes(b"changed_source")
            path=root/"new_protocol.json";write(path,protocol)
            with mock.patch("run_e9_solver_quality_first_v2.validate_protocol",return_value=old),self.assertRaisesRegex(seams.MetricsError,"CPU source SHA"):
                seams.validate_protocol(path,root)

    def test_default_cli_no_array_load_no_torch_no_publication(self):
        with mock.patch.object(seams,"validate_protocol",return_value={"fixture":True}), \
             mock.patch.object(seams.completed_metrics,"load_normalized",side_effect=AssertionError("must not load")), \
             mock.patch.object(seams,"publish_report",side_effect=AssertionError("must not publish")), \
             mock.patch.object(sys,"stdout",new_callable=io.StringIO) as stream:
            self.assertEqual(seams.main(["fixture_protocol.json"]),0)
            self.assertIn("VALIDATED_ONLY_NO_ARRAY_SCORING",stream.getvalue())
        self.assertNotIn("torch",sys.modules)

    def test_publication_exclusive_and_sha_seal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary);receipt=seams.publish_report(path,copy.deepcopy(self.report),NoBudget())
            self.assertEqual(receipt["report_sha256"],seams.sha_file(path/seams.REPORT_NAME))
            self.assertEqual(json.loads((path/seams.SEAL_NAME).read_text()),receipt)
            with self.assertRaisesRegex(seams.MetricsError,"refuses overwrite"):
                seams.publish_report(path,copy.deepcopy(self.report),NoBudget())

    def test_late_budget_stop_removes_own_seal_and_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)
            class Stop(NoBudget):
                def check(self):
                    if (path/seams.SEAL_NAME).exists():raise seams.regions.ResourceStop("late fixture")
            with self.assertRaises(seams.regions.ResourceStop):seams.publish_report(path,copy.deepcopy(self.report),Stop())
            self.assertFalse((path/seams.REPORT_NAME).exists());self.assertFalse((path/seams.SEAL_NAME).exists())
            self.assertTrue((path/seams.REPORT_PENDING).exists());self.assertTrue((path/seams.SEAL_PENDING).exists())

    def test_existing_files_and_encoded_outputs_share16mib_cap(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary);(path/"protocol.json").write_bytes(b"x"*700)
            caps={**seams.CAPS,"export_bytes":1000}
            with mock.patch.object(seams,"CAPS",caps),self.assertRaisesRegex(seams.MetricsError,"share16MiB"):
                seams.publish_report(path,{"resources":{},"small":"test"},NoBudget())
            self.assertFalse((path/seams.REPORT_NAME).exists());self.assertFalse((path/seams.SEAL_NAME).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
