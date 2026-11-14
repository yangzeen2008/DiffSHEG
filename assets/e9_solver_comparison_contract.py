"""E167 immutable, CPU-only identity and input contract.

Importing or validating this module never imports a model framework. Checkpoints
are streamed for identity only and are never deserialized. A prepared protocol is
not a target preflight, permission to run a GPU job, or a scientific acceptance.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "e9_solver_closed_loop_v1"
OUT_REL = "bvh_output/official_diffsheg/e9_solver_closed_loop_v1"
HIST_REL = "bvh_output/official_diffsheg/shared_speaker_replication_v1"
CONFIG_REL = "bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json"
DESIGN_REL = "logs/research_focus_20261011/next_scientific_experiment_design_v1.json"
STATS_REL = "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
CHECKPOINT_REL = "checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar"
CHECKPOINT_BYTES = 1878148394
SEEDS = (144123, 244123)
STEPS = (50, 25)
E167_SOURCES = (
    "assets/e9_solver_comparison_contract.py", "assets/prepare_e9_solver_comparison.py",
    "assets/run_e9_solver_comparison.py", "assets/analyze_e9_solver_comparison.py",
    "tests/regression/e9_solver_comparison_contract_checks.py",
    "tests/regression/e9_solver_comparison_runtime_checks.py",
    "tests/regression/e9_solver_comparison_metrics_checks.py",
)
EXTRA_SOURCES = (
    "utils/rollout_process_supervisor.py", "assets/analyze_official_pair_quality_regions.py",
    "assets/analyze_official_shared_speakers.py", "datasets/beat_bvh_layout.py",
    "utils/deployment_contract.py",
)
INPUT_PATHS = {
    "bank": HIST_REL + "/inputs.npz", "archived_e9": HIST_REL + "/e9_outputs.npz",
    "historical_protocol": HIST_REL + "/protocol.json",
    "historical_fm_report": HIST_REL + "/fm_report.json",
    "historical_completion": HIST_REL + "/completion.json", "config": CONFIG_REL,
    "design": DESIGN_REL, "aa_mean": STATS_REL + "/axis_angle_mean.npy",
    "aa_std": STATS_REL + "/axis_angle_std.npy",
    "face_mean": STATS_REL + "/facial52/json_mean.npy",
    "face_std": STATS_REL + "/facial52/json_std.npy", "checkpoint": CHECKPOINT_REL,
}
HISTORICAL_IDENTITY = {
    "checkpoint_sha256": "7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9",
    "encoder_state_sha256": "47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5",
    "protocol_sha256": "e0f83d0abe4dba928494f9460fa7bb140e60c1da86d301b6c857f73faa37681e",
    "input_sha256": "2f926e068d0d070ed471027e8407b4be790a76a9a524b2839c76a47115d1800f",
    "archived_e9_sha256": "e64496902d8f53775660d55c180c80c0f136ffdb26d2fb0acd6925e9991981d0",
}
CLIPS = [
    {"clip": "2_scott_0_26_26", "speaker": 1, "window_indices": list(range(12155, 12171)),
     "source_start_frame15": 100, "common_frames": 180},
    {"clip": "4_lawrence_0_108_108", "speaker": 3, "window_indices": list(range(28776, 28792)),
     "source_start_frame15": 100, "common_frames": 180},
]
SEQUENCE = {
    "batch_size": 2, "windows_per_chain": 16, "window_shape": [34, 192],
    "starts": list(range(0, 160, 10)), "first_commit": [0, 30],
    "later_commit": [20, 30], "next_history": [10, 30], "lookahead": [30, 34],
    "committed_frames": 180,
}
TIMING = {
    "repetitions": 3, "warmup_windows": {"50": 1, "25": 1},
    "synchronize_before_after": True, "scope": "sampling_precomputed_features",
    "paired_seed_rule": "seed_base + window_index",
    "repetition_step_order": [[50, 25], [25, 50], [50, 25]],
    "schedule": "50 warmup; 50 repetition0 both full seed chains bitwise replay; 25 warmup only after replay gate; remaining all cases",
    "field_calls_expected": 29100, "end_to_end_latency_claim": False,
}
RESOURCE_CAPS = {
    "wall_seconds": 900, "field_calls": 30000, "cuda_allocated_bytes": 2 << 30,
    "host_rss_bytes": 8 << 30, "raw_export_bytes": 32 << 20,
}
CONDITIONS = {
    "solver": "rk4", "precision": "float32", "nfe_per_window": {"50": 200, "25": 100},
    "same_weights_audio_speaker_initial_random_stream": True,
    "own_generated_history": True, "postprocessing": {"release_blend": 0, "angular_speed_limit": 0, "smoothing": 0},
    "replay_gate": "bitwise_all_windows_both_seeds_step50_repetition0_before_any_step25",
}
BOUNDARIES = {
    "optimizer_updates": 0, "training_authorized": False, "sealed_holdout_read": False,
    "formal_main_table_admitted": False, "default_promotion_authorized": False,
    "scientific_acceptance_thresholds": None,
    "scope": "two previously opened fit clips, two seeds; repeated windows and seeds are not independent population samples",
}
DETERMINISTIC_FLAGS = {
    "cublas_workspace_config": ":4096:8", "cudnn_benchmark": False,
    "cudnn_deterministic": True, "deterministic_algorithms": True,
    "matmul_allow_tf32": False, "cudnn_allow_tf32": False,
}
METRICS_CPU_RESOURCE_CAPS = {"wall_seconds": 60, "host_rss_bytes": 1 << 30, "raw_export_bytes": 32 << 20}
BANK_SPEC = {
    "audio": ("float32", (2, 16, 36266)), "mel": ("float32", (2, 16, 34, 128)),
    "hubert": ("float32", (2, 16, 34, 1024)), "speaker": ("int32", (2, 16, 1)),
    "target": ("float32", (2, 16, 34, 192)), "aa_mean": ("float32", (141,)),
    "aa_std": ("float32", (141,)), "face_mean": ("float32", (51,)),
    "face_std": ("float32", (51,)), "target_joined": ("float32", (2, 184, 192)),
    "raw_gt_axis_angle": ("float64", (2, 184, 141)), "raw_gt_face": ("float64", (2, 184, 51)),
    "official_aa_mean": ("float64", (141,)), "official_aa_std": ("float64", (141,)),
    "official_face_mean": ("float64", (51,)), "official_face_std": ("float64", (51,)),
}


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def frozen_equal(actual, expected):
    """JSON identity keeps booleans distinct from integers and rejects NaN."""
    try:
        return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path, check=None):
    """Bounded-buffer hashing; in particular this never loads a checkpoint."""
    digest = hashlib.sha256()
    check = (lambda: None) if check is None else check
    check()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            check()
            digest.update(chunk)
            check()
    return digest.hexdigest()


def relative_path(rel, root=ROOT):
    require(isinstance(rel, str) and bool(rel), "path must be a nonempty relative string")
    require("\\" not in rel and ":" not in rel, "portable slash-only paths required")
    path = Path(rel)
    require(not path.is_absolute() and all(x not in ("..", ".") for x in path.parts), "path escape")
    require(path.as_posix() == rel, "noncanonical path")
    base = Path(root).resolve()
    resolved = (base / path).resolve()
    require(resolved.is_relative_to(base), "resolved path escape")
    return resolved


def _digest(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def binding(path, root=ROOT):
    target = relative_path(path, root)
    return {"path": path, "sha256": sha256_file(target), "bytes": target.stat().st_size}


def _binding(value, expected_path=None):
    require(isinstance(value, dict) and set(value) == {"path", "sha256", "bytes"}, "binding fields")
    relative_path(value["path"])
    require(expected_path is None or value["path"] == expected_path, "input whitelist path")
    require(_digest(value["sha256"]), "invalid SHA256")
    require(type(value["bytes"]) is int and value["bytes"] > 0, "invalid file bytes")


def verify_binding(value, root=ROOT, check=None):
    _binding(value)
    target = relative_path(value["path"], root)
    require(target.is_file(), "missing bound file: " + value["path"])
    require(target.stat().st_size == value["bytes"], "file size changed: " + value["path"])
    require(sha256_file(target, check=check) == value["sha256"], "file hash changed: " + value["path"])


def literal_names(path, name):
    """Read literal declarations without importing production/model packages."""
    module = ast.parse(Path(path).read_text(encoding="utf-8"))
    for statement in module.body:
        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in statement.targets):
            value = ast.literal_eval(statement.value)
            require(isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value), "name declaration")
            return list(value)
    raise ContractError("missing literal declaration: " + name)


def expected_names(root=ROOT):
    return (
        literal_names(relative_path("datasets/beat_bvh_layout.py", root), "CANONICAL_SPINE_NECK_141_JOINTS"),
        literal_names(relative_path("utils/deployment_contract.py", root), "FACIAL_CHANNELS"),
    )


def _target_preflight(protocol, root, verify_files, check=None):
    ready, preflight = protocol["execution_ready"], protocol["target_preflight"]
    require(type(ready) is bool, "execution_ready must be boolean")
    if not ready:
        require(preflight is None, "unready protocol must have null target preflight")
        require(protocol["status"] == "CPU_ONLY_PREPARED_NOT_EXECUTABLE", "CPU prepared status")
        return
    require(protocol["status"] == "FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN", "target ready status")
    keys = {"status", "device", "environment", "device_identity", "owned_process_stop_proof",
            "readonly_inference_authorized", "input_hashes", "source_hashes", "precision", "deterministic_flags"}
    require(isinstance(preflight, dict) and set(preflight) == keys, "target preflight fields")
    require(preflight["status"] == "FROZEN_TARGET_PREFLIGHT_READY" and preflight["device"] == "cuda:0", "target device/status")
    require(preflight["readonly_inference_authorized"] is True, "target inference authorization missing")
    require(preflight["precision"] == "float32" and preflight["deterministic_flags"] == DETERMINISTIC_FLAGS, "target precision/determinism")
    environment = preflight["environment"]
    require(isinstance(environment, dict) and set(environment) == {"python", "torch", "numpy", "cuda", "cudnn", "platform"}, "environment fields")
    require(all(isinstance(x, str) and x.strip() for x in environment.values()), "empty environment identity")
    device = preflight["device_identity"]
    require(isinstance(device, dict) and set(device) == {"name", "total_memory_bytes", "capability", "uuid"}, "device identity fields")
    require(isinstance(device["name"], str) and bool(device["name"].strip()), "device name")
    require(type(device["total_memory_bytes"]) is int and device["total_memory_bytes"] >= RESOURCE_CAPS["cuda_allocated_bytes"], "device memory identity")
    require(isinstance(device["capability"], list) and len(device["capability"]) == 2 and all(type(x) is int and x >= 0 for x in device["capability"]), "device capability")
    require(isinstance(device["uuid"], str) and bool(re.fullmatch(r"GPU-[0-9a-fA-F-]{32,36}", device["uuid"])), "device UUID")
    require(preflight["input_hashes"] == {k: v["sha256"] for k, v in protocol["inputs"].items()}, "preflight input identity")
    require(preflight["source_hashes"] == protocol["source_hashes"], "preflight source identity")
    proof = preflight["owned_process_stop_proof"]
    require(isinstance(proof, dict) and set(proof) == {"path", "sha256", "bytes", "status"}, "stop proof fields")
    require(proof["status"] == "OWNED_PROCESS_STOP_VERIFIED", "stop proof status")
    proof_binding = {k: proof[k] for k in ("path", "sha256", "bytes")}
    _binding(proof_binding)
    require(proof["bytes"] <= 1 << 20, "stop proof JSON byte cap")
    require(proof["path"].startswith("logs/e167_solver_comparison_"), "stop proof path scope")
    if verify_files:
        verify_binding(proof_binding, root, check=check)
    # Identity fields are necessary but not sufficient: the executor must also
    # compare them with the live device/process environment before model use.


def validate_structure(protocol, root=ROOT, verify_files=False, check=None):
    require(isinstance(protocol, dict), "protocol must be an object")
    keys = {"schema", "experiment", "status", "output_dir", "execution_ready", "target_preflight",
            "inputs", "source_hashes", "historical_source_hashes", "source_drift", "historical_identity",
            "clips", "seeds", "steps", "sequence", "timing", "resource_caps", "conditions", "boundaries",
            "joint_names", "facial_names", "metric_support", "preparation_environment", "metrics_cpu_resource_caps"}
    require(set(protocol) == keys, "protocol top-level fields")
    require(protocol["schema"] == SCHEMA and protocol["experiment"] == "E-167", "schema/experiment")
    require(protocol["output_dir"] == OUT_REL, "output directory")
    for key, expected in (("clips", CLIPS), ("seeds", list(SEEDS)), ("steps", list(STEPS)),
                          ("sequence", SEQUENCE), ("timing", TIMING), ("resource_caps", RESOURCE_CAPS),
                          ("conditions", CONDITIONS), ("boundaries", BOUNDARIES),
                          ("metrics_cpu_resource_caps", METRICS_CPU_RESOURCE_CAPS),
                          ("historical_identity", HISTORICAL_IDENTITY)):
        require(frozen_equal(protocol[key], expected), "frozen " + key + " changed")
    require(frozen_equal(protocol["metric_support"], metric_support()), "metric support changed")
    inputs = protocol["inputs"]
    require(isinstance(inputs, dict) and set(inputs) == set(INPUT_PATHS), "input binding names")
    for name, rel in INPUT_PATHS.items():
        _binding(inputs[name], rel)
    require(inputs["checkpoint"]["bytes"] == CHECKPOINT_BYTES, "E9 checkpoint byte identity")
    for name, identity_key in (("checkpoint", "checkpoint_sha256"), ("bank", "input_sha256"),
                               ("archived_e9", "archived_e9_sha256"), ("historical_protocol", "protocol_sha256")):
        require(inputs[name]["sha256"] == HISTORICAL_IDENTITY[identity_key], "historical identity changed: " + name)
    history = protocol["historical_source_hashes"]
    require(isinstance(history, dict) and len(history) == 69, "historical production source count")
    for rel, digest in history.items():
        relative_path(rel, root)
        require(_digest(digest), "historical source digest")
    sources = protocol["source_hashes"]
    require(isinstance(sources, dict) and set(sources) == set(history) | set(E167_SOURCES) | set(EXTRA_SOURCES), "source binding names")
    for rel, digest in sources.items():
        relative_path(rel, root)
        require(_digest(digest), "current source digest")
    expected_drift = [{"path": rel, "historical_sha256": history[rel], "current_sha256": sources[rel]}
                      for rel in sorted(history) if history[rel] != sources[rel]]
    require(protocol["source_drift"] == expected_drift, "historical drift audit changed")
    joints, faces = expected_names(root)
    require(protocol["joint_names"] == joints and len(joints) == 47 and len(set(joints)) == 47, "joint layout")
    require(protocol["facial_names"] == faces and len(faces) == 51 and len(set(faces)) == 51, "face layout")
    environment = protocol["preparation_environment"]
    require(isinstance(environment, dict) and set(environment) == {"python", "numpy", "platform", "target_gpu_verified"}, "preparation environment")
    require(environment["target_gpu_verified"] is False, "local preparation is not a GPU preflight")
    require(all(isinstance(environment[k], str) and environment[k].strip() for k in ("python", "numpy", "platform")), "preparation versions")
    require(TIMING["field_calls_expected"] == 2 * 16 * (200 + 100) * 3 + 200 + 100 <= RESOURCE_CAPS["field_calls"], "call budget")
    _target_preflight(protocol, root, verify_files, check=check)
    return protocol


def metric_support():
    return {
        "fps": 15, "stages": {"full": [0, 180], "first30": [0, 30], "later150": [30, 180]},
        "pose": "SO3 RMS and strict PCK(theta<0.5rad); all47/arms8/fingers36/left18/right18",
        "dynamics": "local rotation increments; second differences of velocity are a descriptive jerk proxy, not covariant jerk",
        "seams": list(range(30, 180, 10)), "amplitude_block_frames": 30,
        "face": "raw51 coefficient errors; brow5/mouth_jaw27/jawOpen1/upper_face24; no clipping",
        "diversity": "fixed two-seed distances per clip; descriptive only",
        "decision": "all predeclared cases and metrics; no best seed, tuning, acceptance gate or default promotion",
    }


def validate_protocol(path, root=ROOT, verify_files=True, check=None):
    check = (lambda: None) if check is None else check
    check()
    protocol = validate_structure(read_json(path), root, verify_files, check=check)
    check()
    if not verify_files:
        return protocol
    for item in protocol["inputs"].values():
        verify_binding(item, root, check=check)
    for rel, digest in protocol["source_hashes"].items():
        require(sha256_file(relative_path(rel, root), check=check) == digest, "source hash changed: " + rel)
    historical = read_json(relative_path(INPUT_PATHS["historical_protocol"], root))
    require(historical["production_source_hashes"] == protocol["historical_source_hashes"], "archived source manifest identity")
    require(historical["input_sha256"] == protocol["inputs"]["bank"]["sha256"], "historical bank identity")
    require(historical["checkpoint_sha256"]["e9"] == HISTORICAL_IDENTITY["checkpoint_sha256"], "historical checkpoint identity")
    require(historical["model_sha256"]["e9"] == HISTORICAL_IDENTITY["encoder_state_sha256"], "historical encoder identity")
    require(historical["config_sha256"] == protocol["inputs"]["config"]["sha256"], "config historical identity")
    report = read_json(relative_path(INPUT_PATHS["historical_fm_report"], root))
    require(report["status"] == "PASS" and report["training_updates"] == 0, "historical inference report")
    e9 = [row for row in report["models"] if row["model"] == "e9"]
    require(len(e9) == 1 and e9[0]["same_device_replay_equal"] is True and e9[0]["state_unchanged"] is True, "historical replay/state report")
    require(e9[0]["output_sha256"] == protocol["inputs"]["archived_e9"]["sha256"], "archived output/report join")
    completion = read_json(relative_path(INPUT_PATHS["historical_completion"], root))
    require(completion["experiment"] == "E-149" and completion["status"] == "COMPLETE" and completion["training_updates"] == 0, "historical completion")
    for key, name in (("protocol.json", "historical_protocol"), ("fm_report.json", "historical_fm_report")):
        require(completion["sha256"][key] == protocol["inputs"][name]["sha256"], "historical completion join")
    design = read_json(relative_path(INPUT_PATHS["design"], root))
    require(design["status"] == "SCIENTIFIC_DESIGN_ONLY_NOT_EXECUTABLE" and design["gpu_executed"] is False, "design state")
    require(design["clips"] == CLIPS and design["seeds"] == list(SEEDS), "design cases")
    require(design["checkpoint"]["path"] == CHECKPOINT_REL and design["checkpoint"]["sha256_from_historical_E149"] == HISTORICAL_IDENTITY["checkpoint_sha256"], "design checkpoint")
    config = read_json(relative_path(CONFIG_REL, root))
    stats_identity = {"axis_angle_convention": "principal_quaternion_w_nonnegative_v1", "files": {
        "axis_angle_mean.npy": protocol["inputs"]["aa_mean"]["sha256"],
        "axis_angle_std.npy": protocol["inputs"]["aa_std"]["sha256"],
    }}
    require(hashlib.sha256(json.dumps(stats_identity, sort_keys=True).encode()).hexdigest() == config["axis_angle_stats_id"], "axis-angle stats/config identity")
    check()
    load_bank(protocol, root, check=check)
    check()
    return protocol


def _load_npz(path, expected_names_set, max_raw_bytes, check=None):
    check = (lambda: None) if check is None else check
    check()
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        require(len(infos) == len(expected_names_set), "NPZ member count")
        require({info.filename for info in infos} == {name + ".npy" for name in expected_names_set}, "NPZ member names")
        require(sum(info.file_size for info in infos) <= max_raw_bytes, "NPZ expanded bytes cap")
        require(all(info.file_size > 0 for info in infos), "NPZ empty member")
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == set(expected_names_set), "NPZ keys")
        result = {}
        for key in archive.files:
            check()
            result[key] = archive[key]
            check()
        return result


def bitwise_equal(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes(order="C") == right.tobytes(order="C")


def _array(array, dtype, shape, label):
    require(isinstance(array, np.ndarray) and array.dtype == np.dtype(dtype) and array.shape == shape, "array dtype/shape: " + label)
    require(np.isfinite(array).all(), "nonfinite array: " + label)


def validate_bank(bank, archived, statistics, check=None):
    """Pure-array validation also used by synthetic negative controls."""
    check = (lambda: None) if check is None else check
    check()
    require(set(bank) == set(BANK_SPEC), "bank keys")
    for key, (dtype, shape) in BANK_SPEC.items():
        _array(bank[key], dtype, shape, key)
        check()
    require(set(archived) == {"seed" + str(x) for x in SEEDS}, "archived seed keys")
    for key, array in archived.items():
        _array(array, "float32", (2, 16, 34, 192), key)
        require(bitwise_equal(array[:, 1:, :20], array[:, :-1, 10:30]), "archived own-history overlap")
        check()
    require(set(statistics) == {"aa_mean", "aa_std", "face_mean", "face_std"}, "statistics keys")
    for name, array in statistics.items():
        shape = (141,) if name.startswith("aa_") else (51,)
        _array(array, "float32", shape, name + " file")
        require(name.endswith("mean") or (array >= 0).all(), "negative statistics std")
        effective = np.maximum(array, np.float32(.01)) if name == "aa_std" else array
        require(bitwise_equal(effective, bank[name]), "embedded/file statistics mismatch: " + name)
        check()
    require((bank["aa_std"] >= np.float32(.01)).all() and (bank["face_std"] > 0).all(), "effective statistics std")
    require((bank["official_aa_std"] > 0).all() and (bank["official_face_std"] > 0).all(), "official statistics std")
    for ci, clip in enumerate(CLIPS):
        require((bank["speaker"][ci, :, 0] == clip["speaker"]).all(), "speaker identity across all windows")
    target = bank["target"]
    require(bitwise_equal(target[:, 1:, :24], target[:, :-1, 10:34]), "target window overlap")
    joined = np.concatenate([target[:, 0, :30]] + [target[:, wi, 20:30] for wi in range(1, 16)] + [target[:, -1, 30:34]], axis=1)
    require(bitwise_equal(joined, bank["target_joined"]), "target joined provenance")
    decoded_face = joined[..., 141:].astype(np.float64) * bank["face_std"].astype(np.float64) + bank["face_mean"].astype(np.float64)
    require(float(np.max(np.abs(decoded_face - bank["raw_gt_face"]))) <= 1e-6, "raw face GT consistency")
    # Principal rotation vectors can have equivalent branch representations.
    # Compare rotations using direct quaternion dot products, not vector error.
    decoded_aa = joined[..., :141].astype(np.float64) * bank["aa_std"].astype(np.float64) + bank["aa_mean"].astype(np.float64)
    def quaternions(vector):
        vector = vector.reshape(2, 184, 47, 3)
        length = np.linalg.norm(vector, axis=-1, keepdims=True)
        return np.concatenate((vector * .5 * np.sinc(length / (2 * np.pi)), np.cos(length / 2)), axis=-1)
    left, right = quaternions(decoded_aa), quaternions(bank["raw_gt_axis_angle"])
    dots = np.clip(np.abs(np.sum(left * right, axis=-1)), 0, 1)
    require(float(np.max(2 * np.arccos(dots))) <= np.deg2rad(1e-4), "raw rotational GT consistency")
    check()
    return bank


def load_bank(protocol, root=ROOT, check=None):
    check = (lambda: None) if check is None else check
    inputs = protocol["inputs"]
    # Input identity is checked here too so direct consumers cannot silently
    # replace a bank after protocol validation. Checkpoint hashing is only in
    # validate_protocol, never performed as part of NumPy data decoding.
    for name in ("bank", "archived_e9", "aa_mean", "aa_std", "face_mean", "face_std"):
        verify_binding(inputs[name], root, check=check)
    bank = _load_npz(relative_path(inputs["bank"]["path"], root), set(BANK_SPEC), 16 << 20, check=check)
    archived = _load_npz(relative_path(inputs["archived_e9"]["path"], root), {"seed" + str(x) for x in SEEDS}, 2 << 20, check=check)
    statistics = {}
    for name in ("aa_mean", "aa_std", "face_mean", "face_std"):
        check()
        statistics[name] = np.load(relative_path(inputs[name]["path"], root), allow_pickle=False)
        check()
    validate_bank(bank, archived, statistics, check=check)
    bank["archived_e9"] = np.stack([archived["seed" + str(seed)] for seed in SEEDS])
    check()
    return bank
