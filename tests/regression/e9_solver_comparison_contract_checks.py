"""Synthetic E167 identities/data negative controls, without models or Torch."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "assets"))
import e9_solver_comparison_contract as c


def protocol_fixture():
    history = c.read_json(ROOT / c.HIST_REL / "protocol.json")["production_source_hashes"]
    sources = dict(history)
    sources.update({key: "a" * 64 for key in (*c.E167_SOURCES, *c.EXTRA_SOURCES)})
    inputs = {name: {"path": path, "sha256": "b" * 64, "bytes": 1} for name, path in c.INPUT_PATHS.items()}
    for name, key in (("checkpoint", "checkpoint_sha256"), ("bank", "input_sha256"),
                      ("archived_e9", "archived_e9_sha256"), ("historical_protocol", "protocol_sha256")):
        inputs[name]["sha256"] = c.HISTORICAL_IDENTITY[key]
    inputs["checkpoint"]["bytes"] = c.CHECKPOINT_BYTES
    joints, faces = c.expected_names()
    return {"schema": c.SCHEMA, "experiment": "E-167", "status": "CPU_ONLY_PREPARED_NOT_EXECUTABLE",
            "output_dir": c.OUT_REL, "execution_ready": False, "target_preflight": None,
            "inputs": inputs, "source_hashes": sources, "historical_source_hashes": history,
            "source_drift": [{"path": rel, "historical_sha256": history[rel], "current_sha256": sources[rel]}
                             for rel in sorted(history) if history[rel] != sources[rel]],
            "historical_identity": copy.deepcopy(c.HISTORICAL_IDENTITY), "clips": copy.deepcopy(c.CLIPS),
            "seeds": list(c.SEEDS), "steps": list(c.STEPS), "sequence": copy.deepcopy(c.SEQUENCE),
            "timing": copy.deepcopy(c.TIMING), "resource_caps": copy.deepcopy(c.RESOURCE_CAPS),
            "conditions": copy.deepcopy(c.CONDITIONS), "boundaries": copy.deepcopy(c.BOUNDARIES),
            "joint_names": joints, "facial_names": faces, "metric_support": c.metric_support(),
            "metrics_cpu_resource_caps": copy.deepcopy(c.METRICS_CPU_RESOURCE_CAPS),
            "preparation_environment": {"python": "test", "numpy": "test", "platform": "test", "target_gpu_verified": False}}


def data_fixture():
    bank = {key: np.zeros(shape, dtype=dtype) for key, (dtype, shape) in c.BANK_SPEC.items()}
    for key in ("aa_std", "face_std", "official_aa_std", "official_face_std"):
        bank[key].fill(1)
    bank["speaker"][0].fill(1)
    bank["speaker"][1].fill(3)
    # A moving source proves the overlap check does more than accept all zeros.
    joined = np.zeros((2, 184, 192), dtype=np.float32)
    joined[..., 0] = np.arange(184, dtype=np.float32) * .001
    for wi in range(16):
        bank["target"][:, wi] = joined[:, wi * 10:wi * 10 + 34]
    bank["target_joined"] = joined
    bank["raw_gt_axis_angle"] = joined[..., :141].astype(np.float64)
    bank["raw_gt_face"] = joined[..., 141:].astype(np.float64)
    archive = {"seed" + str(seed): np.zeros((2, 16, 34, 192), dtype=np.float32) for seed in c.SEEDS}
    stats = {key: bank[key].copy() for key in ("aa_mean", "aa_std", "face_mean", "face_std")}
    return bank, archive, stats


def future_preflight_fixture(protocol):
    protocol["execution_ready"] = True
    protocol["status"] = "FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN"
    protocol["target_preflight"] = {
        "status": "FROZEN_TARGET_PREFLIGHT_READY", "device": "cuda:0",
        "environment": {key: "synthetic-not-live" for key in ("python", "torch", "numpy", "cuda", "cudnn", "platform")},
        "device_identity": {"name": "synthetic-not-live", "total_memory_bytes": 4 << 30,
                            "capability": [8, 9], "uuid": "GPU-00000000-0000-0000-0000-000000000000"},
        "owned_process_stop_proof": {"path": "logs/e167_solver_comparison_fixture/stop.json",
                                     "sha256": "c" * 64, "bytes": 1, "status": "OWNED_PROCESS_STOP_VERIFIED"},
        "readonly_inference_authorized": True,
        "input_hashes": {key: value["sha256"] for key, value in protocol["inputs"].items()},
        "source_hashes": copy.deepcopy(protocol["source_hashes"]), "precision": "float32",
        "deterministic_flags": copy.deepcopy(c.DETERMINISTIC_FLAGS),
    }


class ProtocolChecks(unittest.TestCase):
    def setUp(self):
        self.protocol = protocol_fixture()

    def bad(self, key, value):
        self.protocol[key] = value
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_valid_frozen_prepared(self):
        self.assertIs(c.validate_structure(self.protocol), self.protocol)

    def test_schema_rejects_other_experiment(self):
        self.bad("experiment", "E-149")

    def test_extra_top_fields_rejected(self):
        self.protocol["train"] = True
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_no_ready_without_preflight(self):
        self.bad("execution_ready", True)

    def test_unready_cannot_claim_preflight(self):
        self.bad("target_preflight", {"status": "READY"})

    def test_execution_ready_integer_rejected(self):
        self.bad("execution_ready", 0)

    def test_cold_start_and_lookahead_are_fixed(self):
        for key, value in (("first_commit", [20, 30]), ("lookahead", [30, 35]), ("next_history", [14, 34])):
            with self.subTest(key=key):
                protocol = protocol_fixture()
                protocol["sequence"][key] = value
                with self.assertRaises(c.ContractError):
                    c.validate_structure(protocol)

    def test_25_warmup_before_replay_rejected(self):
        self.protocol["timing"]["schedule"] = "25 warmup; replay later"
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_counterbalanced_repetition_order_fixed(self):
        self.protocol["timing"]["repetition_step_order"] = [[50, 25]] * 3
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_future_preflight_shape_is_separate_from_live_evidence(self):
        future_preflight_fixture(self.protocol)
        # verify_files=False is shape checking only. There is no actual device
        # or stop proof, so verified validation must not accept this fixture.
        self.assertIs(c.validate_structure(self.protocol, verify_files=False), self.protocol)
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol, verify_files=True)

    def test_future_preflight_cannot_rebind_sources(self):
        future_preflight_fixture(self.protocol)
        self.protocol["target_preflight"]["source_hashes"][c.E167_SOURCES[0]] = "d" * 64
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_future_preflight_precision_device_and_determinism(self):
        for key, value in (("precision", "float16"), ("device", "cuda:1"), ("deterministic_flags", {})):
            with self.subTest(key=key):
                protocol = protocol_fixture()
                future_preflight_fixture(protocol)
                protocol["target_preflight"][key] = value
                with self.assertRaises(c.ContractError):
                    c.validate_structure(protocol)

    def test_future_preflight_requires_authorization_and_uuid(self):
        for which in ("authorization", "uuid"):
            with self.subTest(which=which):
                protocol = protocol_fixture()
                future_preflight_fixture(protocol)
                if which == "authorization":
                    protocol["target_preflight"]["readonly_inference_authorized"] = False
                else:
                    protocol["target_preflight"]["device_identity"]["uuid"] = "device0"
                with self.assertRaises(c.ContractError):
                    c.validate_structure(protocol)

    def test_caps_cannot_expand(self):
        self.protocol["resource_caps"]["field_calls"] = 30001
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_scientific_threshold_cannot_be_added(self):
        self.protocol["boundaries"]["scientific_acceptance_thresholds"] = {"arm": .5}
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_boolean_is_not_update_integer(self):
        self.protocol["boundaries"]["optimizer_updates"] = False
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_local_environment_not_gpu_verification(self):
        self.protocol["preparation_environment"]["target_gpu_verified"] = True
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_clip_seed_and_layout_must_match(self):
        for key, value in (("seeds", [244123, 144123]), ("clips", list(reversed(c.CLIPS))),
                           ("joint_names", list(reversed(self.protocol["joint_names"]))),
                           ("facial_names", list(reversed(self.protocol["facial_names"])) )):
            with self.subTest(key=key):
                protocol = protocol_fixture()
                protocol[key] = value
                with self.assertRaises(c.ContractError):
                    c.validate_structure(protocol)

    def test_checkpoint_identity_bytes_sha(self):
        for key, value in (("bytes", c.CHECKPOINT_BYTES - 1), ("sha256", "a" * 64)):
            with self.subTest(key=key):
                protocol = protocol_fixture()
                protocol["inputs"]["checkpoint"][key] = value
                with self.assertRaises(c.ContractError):
                    c.validate_structure(protocol)

    def test_bank_path_cannot_point_to_holdout(self):
        self.protocol["inputs"]["bank"]["path"] = "sealed/holdout.npz"
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_source_omission_or_extra_rejected(self):
        for mutate in (lambda p: p["source_hashes"].pop(c.E167_SOURCES[0]),
                       lambda p: p["source_hashes"].update({"train.py": "a" * 64})):
            protocol = protocol_fixture()
            mutate(protocol)
            with self.assertRaises(c.ContractError):
                c.validate_structure(protocol)

    def test_historical_drift_cannot_be_hidden(self):
        self.bad("source_drift", [])

    def test_missing_historical_source_rejected(self):
        self.protocol["historical_source_hashes"].pop(next(iter(self.protocol["historical_source_hashes"])))
        with self.assertRaises(c.ContractError):
            c.validate_structure(self.protocol)

    def test_default_validation_is_read_only_and_framework_free(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "protocol.json"
            path.write_text(json.dumps(self.protocol), encoding="utf-8")
            before = path.read_bytes()
            c.validate_protocol(path, verify_files=False)
            self.assertEqual(before, path.read_bytes())
            self.assertEqual(["protocol.json"], [p.name for p in Path(temp).iterdir()])
            self.assertNotIn("torch", sys.modules)


class DataChecks(unittest.TestCase):
    def setUp(self):
        self.bank, self.archive, self.stats = data_fixture()

    def validate(self):
        return c.validate_bank(self.bank, self.archive, self.stats)

    def test_valid_moving_overlapping_bank(self):
        self.assertIs(self.validate(), self.bank)

    def test_all_window_speaker_checked(self):
        self.bank["speaker"][1, 15, 0] = 1
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_target_overlap_checked(self):
        self.bank["target"][0, 15, 0, 6] += 1
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_joined_target_identity_checked(self):
        self.bank["target_joined"][0, 80, 4] += 1
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_lookahead_not_reused_as_archived_history(self):
        self.archive["seed144123"][0, 15, 0, 0] = 1
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_signed_zero_prefix_difference_rejected(self):
        self.archive["seed244123"][0, 8, 0, 0] = np.float32(-0.0)
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_dtype_change_rejected(self):
        self.bank["mel"] = self.bank["mel"].astype(np.float64)
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_shape_change_rejected(self):
        self.bank["hubert"] = self.bank["hubert"][:, :, :-1]
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_bank_extra_and_archive_seed_rejected(self):
        self.archive["seed0"] = self.archive["seed144123"]
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_nonfinite_input_rejected(self):
        self.bank["audio"][0, 15, 0] = np.inf
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_stats_floor_only_axis_angle(self):
        self.stats["aa_std"].fill(.007)
        self.bank["aa_std"].fill(.01)
        joined = self.bank["target_joined"]
        self.bank["raw_gt_axis_angle"] = joined[..., :141].astype(np.float64) * np.float64(np.float32(.01))
        self.assertIs(self.validate(), self.bank)
        self.stats["face_std"].fill(.007)
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_raw_face_mismatch_rejected(self):
        self.bank["raw_gt_face"][0, 183, 0] += .1
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_equivalent_rotation_branch_accepted(self):
        self.bank["raw_gt_axis_angle"][0, 0, 0] = 2 * np.pi
        self.assertIs(self.validate(), self.bank)

    def test_raw_rotation_mismatch_rejected(self):
        self.bank["raw_gt_axis_angle"][0, 183, 2] += .1
        with self.assertRaises(c.ContractError):
            self.validate()

    def test_negative_stats_rejected(self):
        self.stats["aa_std"][0] = -.1
        with self.assertRaises(c.ContractError):
            self.validate()


class FileChecks(unittest.TestCase):
    def test_hash_budget_check_interrupts_between_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "small.bin"
            path.write_bytes(b"abcdef")
            calls = []
            def stop():
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError("synthetic wall stop")
            with self.assertRaisesRegex(RuntimeError, "synthetic wall stop"):
                c.sha256_file(path, check=stop)
            self.assertEqual(2, len(calls))

    def test_array_validation_resource_check_can_stop(self):
        bank, archive, stats = data_fixture()
        calls = []
        def stop():
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("synthetic RSS stop")
        with self.assertRaisesRegex(RuntimeError, "synthetic RSS stop"):
            c.validate_bank(bank, archive, stats, check=stop)

    def test_stream_hash_and_identity_detect_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "small.bin").write_bytes(b"known evidence")
            item = c.binding("small.bin", root)
            self.assertEqual(item["sha256"], hashlib.sha256(b"known evidence").hexdigest())
            c.verify_binding(item, root)
            (root / "small.bin").write_bytes(b"changed bytes!")
            with self.assertRaises(c.ContractError):
                c.verify_binding(item, root)

    def test_path_escape_and_noncanonical_paths(self):
        for path in ("../x", "C:/x", "a\\b", "/x", "a/./b", "a//b"):
            with self.subTest(path=path), self.assertRaises(c.ContractError):
                c.relative_path(path)

    def test_npz_pickle_and_members_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.npz"
            np.savez(path, expected=np.array([object()], dtype=object))
            with self.assertRaises(ValueError):
                c._load_npz(path, {"expected"}, 1 << 20)
            np.savez(path, expected=np.array([1]), extra=np.array([2]))
            with self.assertRaises(c.ContractError):
                c._load_npz(path, {"expected"}, 1 << 20)

    def test_duplicate_npz_and_expanded_size_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.npz"
            np.savez_compressed(path, expected=np.zeros(2048))
            with self.assertRaises(c.ContractError):
                c._load_npz(path, {"expected"}, 512)
            with zipfile.ZipFile(path, "a") as archive:
                archive.writestr("other.npy", b"bad")
            with self.assertRaises(c.ContractError):
                c._load_npz(path, {"expected"}, 1 << 20)

    def test_cli_import_is_framework_free(self):
        script = "import sys;sys.path.insert(0,'assets');import prepare_e9_solver_comparison;assert 'torch' not in sys.modules;assert not any(k.startswith('models.') for k in sys.modules)"
        result = subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
