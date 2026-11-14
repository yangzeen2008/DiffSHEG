"""E171 CPU-only identity/input contract for one original-layout batch4 window.

Default preparation remains unready. No Torch/model/GPU imports or output writes
occur in this module. The inherited E167 identity describes E9 config/checkpoint
and target admission; its batch2 inputs/replay are not this batch4 experiment.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from assets import e9_solver_comparison_contract as legacy

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "e9_batch4_cost_probe_v1"
OUT_REL = "bvh_output/official_diffsheg/e9_batch4_cost_probe_v1"
LOG_REL = "logs/e171_batch4_cost_probe_20261011"
EXPAND_REL = "logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_bank_v1"
E170_REL = "logs/e170_solver_expansion_preparation_20261011"
TARGET_REL = "logs/e167_solver_comparison_batch4_cost_probe_20261011"
BACKEND_WRAPPER_REL = "bvh_output/official_diffsheg/e9_single_window_cost_probe_v2/protocol.json"
BACKEND_WRAPPER_SHA = "de75665544ad885f71abc35b6162ff2d1fa7ba775695fdd99ce475083acf63bc"
TARGET_GENERATOR_REL = TARGET_REL + "/prepare_target_preflight_v1.py"
TARGET_GENERATOR_SHA = "4f9e414970b1050da16eff66b5bf5b03a52301e6a5db8373c940126d2973d1ab"
NEW_SOURCES = (
    "assets/e9_batch4_cost_probe_contract_v1.py", "assets/run_e9_batch4_cost_probe_v1.py",
    "tests/regression/e9_batch4_cost_probe_contract_v1_checks.py",
    "tests/regression/e9_batch4_cost_probe_runtime_v1_checks.py", TARGET_GENERATOR_REL,
)
EXPECTED_RAW_SHA = "22a09f4aa982c1cb300f812d0f2d688a9c0c4d26356bbb8345008fc0e3789935"
CAPS = {"wall_seconds": 120, "field_calls": 200, "cuda_allocated_bytes": 2 << 30,
        "host_rss_bytes": 8 << 30, "raw_export_bytes": 32 << 20}
HEARTBEAT_WRITE_POLICY = {"maximum_replace_attempts": 5, "retry_wait_seconds": [.005, .01, .02, .04],
    "transient_windows_errors": [5, 32, 33], "same_inclusive_wall_deadline": True,
    "owned_stop_checked": True, "model_job_retries": 0, "persistent_failure": "FAIL_CLOSED"}
CLIPS = [
    {"clip": "1_wayne_0_22_22", "speaker": 0, "window_indices": list(range(2809, 2825)), "source_start_frame15": 100, "common_frames": 180},
    {"clip": "2_scott_0_101_101", "speaker": 1, "window_indices": list(range(9070, 9086)), "source_start_frame15": 100, "common_frames": 180},
    {"clip": "3_solomon_0_57_57", "speaker": 2, "window_indices": list(range(24792, 24808)), "source_start_frame15": 100, "common_frames": 180},
    {"clip": "4_lawrence_0_6_6", "speaker": 3, "window_indices": list(range(36554, 36570)), "source_start_frame15": 100, "common_frames": 180},
] + copy.deepcopy(legacy.CLIPS)
SEEDS = (144123, 244123)
SPEC = {"global_clip_slice": [0, 4], "original_batch_size": 4, "seed": 144123,
        "window_index": 0, "steps": 50, "solver": "rk4", "precision": "float32", "shape": [4, 34, 192],
        "prefix": None, "own_history": False, "warmups": 0, "repetitions": 1,
        "expected_field_calls": 200, "expected_output_raw_sha256": EXPECTED_RAW_SHA,
        "postprocessing": {"release_blend": 0, "angular_speed_limit": 0, "smoothing": 0},
        "optimizer_updates": 0, "training_authorized": False, "sealed_holdout_read": False,
        "automatic_retries": 0, "budget_extension": False, "new_full50_chain_gate_pass": False}
TIMING_SCOPE = ("Synchronized first original-batch4 sampling using precomputed Mel/HuBERT; includes "
    "first-sampling kernels and observer overhead; excludes loading, condition preparation, D2H "
    "and durable saves. All excluded stages remain in the inclusive 120-second wall budget.")
SCIENTIFIC_SCOPE = ("Only E148's four already-open characterize train clips in their original batch4 order, "
    "seed144123 window0 raw RK4/50. One-window identity/cost evidence only; not an entire50-chain replay, "
    "25vs50 quality/timing comparison, naturalness, generalization, or formal efficiency admission.")
BACKEND_IDENTITY_SCOPE = "Inherited83-source identity is only E9 config/checkpoint/current target; new6-bank validation and originalbatch4 replay are independent"
PACKET = {
    "expanded_inputs": (EXPAND_REL + "/expanded6_inputs_v1.npz", 24660208, "82e13b7ba841eb9614d4d78b39b5f648eeab0f27c3edc446affbb29f25471b30"),
    "expanded_e9_archive": (EXPAND_REL + "/expanded6_e9_archive_v1.npz", 2132774, "66849550ef8625e97cfd4490fd2d2acd26f8d061767dc96e979fe8c0ad0f5e28"),
    "expanded_data_card": (EXPAND_REL + "/data_card_v1.json", 31423, "b12ecac0bbc32d59a8c3144f26e9fff3904320d90f8b42530beed35ef0db2238"),
    "expanded_job_cards": (EXPAND_REL + "/job_cards_v1.json", 6111, "cb8500cfa6160950be33d3bfe7c236d34081a0c4cd2b2f2ed848868a0ce9fd8f"),
    "expanded_completion": (EXPAND_REL + "/completion.json", 11737, "da2fd952676ae53fc9aee4b857202db47323dca8618682467c7cb4ff2e7a5627"),
    "first_seed_provenance": (E170_REL + "/e148_first_seed_provenance_receipt_v1.json", 2126, "c9fe5aa454015f0ab0813fbe492b0ce12427d318687ebddd697c4bf65197aed8"),
}
READY_CONTEXT_PATHS = {
    "target_protocol": TARGET_REL + "/target_protocol_v1.json",
    "target_completion": TARGET_REL + "/target_preflight_completion_v1.json",
    "owned_stop_proof": TARGET_REL + "/owned_process_stop_proof_v1.json",
    "device_identity": TARGET_REL + "/device_probe_v1/device_identity.json",
    "device_supervision": TARGET_REL + "/device_probe_v1/supervisor_receipt.json",
    "wall_stop": TARGET_REL + "/wall_stop_v1/supervisor_receipt.json",
    "rss_stop": TARGET_REL + "/host_rss_stop_v1/supervisor_receipt.json",
    "outer_supervision": TARGET_REL + "/preflight_supervision_v1/supervisor_receipt.json",
}
TAILS = {
    "audio": ("float32", (16, 36266)), "mel": ("float32", (16, 34, 128)),
    "hubert": ("float32", (16, 34, 1024)), "speaker": ("int32", (16, 1)),
    "target": ("float32", (16, 34, 192)), "target_joined": ("float32", (184, 192)),
    "raw_gt_axis_angle": ("float64", (184, 141)), "raw_gt_face": ("float64", (184, 51)),
}
SHARED = {name: (dtype, shape) for name, (dtype, shape) in legacy.BANK_SPEC.items() if name not in TAILS}
INPUT_PATHS = {key: entry[0] for key, entry in PACKET.items()}


class ContractError(ValueError):
    pass


def require(value, message):
    if not value:
        raise ContractError(message)


def frozen_equal(left, right):
    return json.dumps(left, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(right, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path):
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, "Duplicate JSON field")
            result[key] = value
        return result
    require(Path(path).stat().st_size <= 1 << 20, "JSON byte cap")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=pairs,
                      parse_constant=lambda _: require(False, "Nonfinite JSON"))


def sha256_file(path, check=None):
    check = check or (lambda: None)
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
            check()
    return digest.hexdigest()


def relative_path(rel, root=ROOT):
    require(isinstance(rel, str) and "\\" not in rel and rel and Path(rel).as_posix() == rel and not Path(rel).is_absolute(), "relative path syntax")
    require(".." not in Path(rel).parts, "parent traversal")
    root = Path(root).resolve()
    path = root / rel
    require(path.resolve().is_relative_to(root) and path.resolve() == path.absolute(), "confined input path")
    return path


def binding(rel, root=ROOT, check=None):
    path = relative_path(rel, root)
    return {"path": rel, "bytes": path.stat().st_size, "sha256": sha256_file(path, check)}


def verify_binding(member, root=ROOT, check=None):
    require(isinstance(member, dict) and set(member) == {"path", "bytes", "sha256"}, "binding schema")
    require(type(member["bytes"]) is int and member["bytes"] >= 0 and isinstance(member["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", member["sha256"]), "binding identity")
    path = relative_path(member["path"], root)
    require(path.stat().st_size == member["bytes"] and sha256_file(path, check) == member["sha256"], "binding drift: " + member["path"])
    return path


def _packet_bindings():
    return {key: {"path": rel, "bytes": size, "sha256": digest} for key, (rel, size, digest) in PACKET.items()}


def _sealed_metadata(root=ROOT, check=None):
    packet = _packet_bindings()
    for key in ("expanded_completion", "expanded_data_card", "expanded_job_cards", "first_seed_provenance"):
        verify_binding(packet[key], root, check)
    complete, card, jobs, provenance = [read_json(relative_path(packet[key]["path"], root)) for key in ("expanded_completion", "expanded_data_card", "expanded_job_cards", "first_seed_provenance")]
    require(complete["schema"] == "e170_expanded6_cpu_completion_v1" and complete["status"] == "COMPLETE_CPU_INPUT_ASSEMBLY_ONLY", "E170 completion scope")
    require(card["schema"] == "e170_expanded6_cpu_data_card_v1" and card["status"] == "CPU_PREPARED_SCIENTIFIC_RUNTIME_PENDING", "E170 data card scope")
    require(complete["science_gate"] == card["science_gate"] and all(value is False for value in card["science_gate"].values()), "CPU inputs are not scientific model execution")
    require(len(complete["source_bindings"]) == 37 and complete["source_bindings"] == card["source_bindings"], "all37 frozen E170 source inputs")
    for key in ("expanded_inputs", "expanded_e9_archive", "expanded_data_card", "expanded_job_cards"):
        member = complete["artifacts"][Path(packet[key]["path"]).name]
        require(member == {k: packet[key][k] for k in ("bytes", "sha256")}, "E170 artifact/completion join")
    require(jobs["schema"] == "e170_expanded6_cpu_job_design_cards_v1" and jobs["status"] == "DESIGN_PENDING_NO_GPU_ENTRYPOINT", "E170 design only")
    require([(g["historical_batch_size"], g["global_clip_indices"]) for g in card["groups"]] == [(4, [0, 1, 2, 3]), (2, [4, 5])], "original batch4+batch2 layout")
    require(card["groups"][0]["historical_completion_available"] is False, "E148 has no historical completion")
    for observed, expected in zip(card["clips"], CLIPS):
        require({key: observed[key] for key in expected} == expected, "six original clips/indices/order")
    require(len(card["clips"]) == 6 and card["support"]["generated_commit_frames_per_clip"] == 180, "six-clip180 support")
    require(provenance["schema"] == "e170_e148_first_seed_provenance_supplement_v1" and provenance["status"] == "PASS_CPU_PROVENANCE_ONLY", "E148 first seed provenance")
    require(provenance["historical_batch_size"] == 4 and provenance["old_seed144123_copied_bitwise"] is True and provenance["old_conditions_and_stats_copied_bitwise"] is True, "E148 original4 provenance")
    require(provenance["new_gpu_replay_done"] is False and provenance["new_full50_gate_pass"] is False and provenance["sealed_reserved_outputs_read"] is False, "provenance scope")
    require(provenance["new_expanded6_completion"] == packet["expanded_completion"], "provenance/completion join")
    require(len(provenance["legacy_source_bindings"]) == 4, "four E144 open source bindings")
    return complete, card, provenance


def _backend_wrapper(root=ROOT, check=None):
    require(sha256_file(relative_path(BACKEND_WRAPPER_REL, root), check) == BACKEND_WRAPPER_SHA, "frozen83-source backend wrapper")
    wrapper = read_json(relative_path(BACKEND_WRAPPER_REL, root))
    require(wrapper["schema"] == "e9_single_window_cost_probe_v2" and wrapper["execution_ready"] is False and len(wrapper["source_hashes"]) == 83, "CPU backend wrapper identity")
    return wrapper


def _ready_context(backend, root=ROOT, verify_files=True, check=None):
    if not backend["execution_ready"]:
        return None
    proof_rel = backend["target_preflight"]["owned_process_stop_proof"]["path"]
    require(proof_rel == READY_CONTEXT_PATHS["owned_stop_proof"], "fresh batch4 preflight proof scope")
    members = {key: binding(rel, root, check) for key, rel in READY_CONTEXT_PATHS.items()}
    require(frozen_equal(backend, read_json(relative_path(READY_CONTEXT_PATHS["target_protocol"], root))), "nested backend equals this fresh target protocol")
    completion = read_json(relative_path(READY_CONTEXT_PATHS["target_completion"], root))
    require(completion["status"] == "TARGET_PREFLIGHT_COMPLETE_NO_MODEL_SAMPLING" and completion["checkpoint_loaded"] is False and completion["model_calls"] == 0 and completion["optimizer_updates"] == 0, "fresh preflight zero model work")
    require(completion["target_protocol"] == members["target_protocol"] and completion["outer_supervisor_receipt"] == members["outer_supervision"], "fresh preflight completion joins")
    require(completion["generator"] == {"path": TARGET_GENERATOR_REL, "bytes": 14465, "sha256": TARGET_GENERATOR_SHA}, "fresh generator identity")
    proof = read_json(relative_path(proof_rel, root))
    expected_receipts = [{"kind": kind, **members[key]} for kind, key in (("wall", "wall_stop"), ("host_rss", "rss_stop"))]
    require(proof["receipts"] == expected_receipts and proof["device_probe"] == members["device_identity"] and proof["device_probe_supervision"] == members["device_supervision"], "fresh proof receipt scopes")
    require(proof["generator"] == completion["generator"], "fresh generator/proof join")
    if verify_files:
        from assets import run_e9_solver_comparison as core
        core.require_execution_ready(backend)
        core.verify_target_stop_proof(backend, root=Path(root))
    return members


def make_protocol(backend_protocol=None, *, root=ROOT):
    wrapper = _backend_wrapper(root)
    backend = copy.deepcopy(wrapper["backend_identity_protocol"] if backend_protocol is None else backend_protocol)
    legacy.validate_structure(backend, root=root, verify_files=True)
    complete, _, provenance = _sealed_metadata(root)
    sources = dict(wrapper["source_hashes"])
    sources.update({rel: sha256_file(relative_path(rel, root)) for rel in NEW_SOURCES})
    require(sources[TARGET_GENERATOR_REL] == TARGET_GENERATOR_SHA, "new preflight generator drift")
    value = {"schema": SCHEMA, "experiment": "E-171", "output_dir": OUT_REL,
             "status": "FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN" if backend["execution_ready"] else "CPU_ONLY_PREPARED_NOT_EXECUTABLE",
             "execution_ready": backend["execution_ready"], "target_preflight": copy.deepcopy(backend["target_preflight"]),
             "spec": copy.deepcopy(SPEC), "resource_caps": copy.deepcopy(CAPS), "heartbeat_write_policy": copy.deepcopy(HEARTBEAT_WRITE_POLICY),
             "timing_scope": TIMING_SCOPE, "scientific_scope": SCIENTIFIC_SCOPE, "clips": copy.deepcopy(CLIPS[:4]),
             "input_bindings": _packet_bindings(), "expanded_source_bindings": copy.deepcopy(complete["source_bindings"]),
             "first_seed_source_bindings": copy.deepcopy(provenance["legacy_source_bindings"]),
             "backend_wrapper_binding": binding(BACKEND_WRAPPER_REL, root), "backend_identity_scope": BACKEND_IDENTITY_SCOPE,
             "backend_identity_protocol": backend, "source_hashes": sources,
             "ready_context_bindings": _ready_context(backend, root)}
    validate_protocol(value, root=root, verify_files=True)
    return value


def validate_protocol(path, *, root=ROOT, verify_files=True, check=None, require_ready=False):
    check = check or (lambda: None)
    check()
    value = copy.deepcopy(path) if isinstance(path, dict) else read_json(path)
    keys = {"schema", "experiment", "output_dir", "status", "execution_ready", "target_preflight", "spec", "resource_caps",
            "heartbeat_write_policy", "timing_scope", "scientific_scope", "clips", "input_bindings", "expanded_source_bindings",
            "first_seed_source_bindings", "backend_wrapper_binding", "backend_identity_scope", "backend_identity_protocol",
            "source_hashes", "ready_context_bindings"}
    require(set(value) == keys and value["schema"] == SCHEMA and value["experiment"] == "E-171" and value["output_dir"] == OUT_REL, "E171 protocol schema/scope")
    for key, expected in (("spec", SPEC), ("resource_caps", CAPS), ("heartbeat_write_policy", HEARTBEAT_WRITE_POLICY),
                          ("timing_scope", TIMING_SCOPE), ("scientific_scope", SCIENTIFIC_SCOPE), ("clips", CLIPS[:4]),
                          ("backend_identity_scope", BACKEND_IDENTITY_SCOPE), ("input_bindings", _packet_bindings())):
        require(frozen_equal(value[key], expected), "frozen batch4 field changed: " + key)
    complete, _, provenance = _sealed_metadata(root, check)
    require(value["expanded_source_bindings"] == complete["source_bindings"] and value["first_seed_source_bindings"] == provenance["legacy_source_bindings"], "fixed37+4 source input whitelist")
    wrapper = _backend_wrapper(root, check)
    require(value["backend_wrapper_binding"] == binding(BACKEND_WRAPPER_REL, root, check), "83-source wrapper binding")
    backend = value["backend_identity_protocol"]
    legacy.validate_structure(backend, root=root, verify_files=verify_files, check=check)
    expected_backend = copy.deepcopy(wrapper["backend_identity_protocol"])
    for key in ("status", "execution_ready", "target_preflight"):
        expected_backend[key] = backend[key]
    require(frozen_equal(backend, expected_backend), "frozen E9 backend identity; target fields only may change")
    require(type(value["execution_ready"]) is bool and value["execution_ready"] == backend["execution_ready"] and value["target_preflight"] == backend["target_preflight"], "top/nested readiness identity")
    require(value["status"] == ("FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN" if value["execution_ready"] else "CPU_ONLY_PREPARED_NOT_EXECUTABLE"), "readiness status")
    require(set(value["source_hashes"]) == set(wrapper["source_hashes"]) | set(NEW_SOURCES), "fixed83+new source whitelist")
    require({rel: value["source_hashes"][rel] for rel in wrapper["source_hashes"]} == wrapper["source_hashes"], "83 frozen inherited sources")
    require(value["source_hashes"][TARGET_GENERATOR_REL] == TARGET_GENERATOR_SHA, "fresh preflight generator source")
    for rel, digest in value["source_hashes"].items():
        relative_path(rel, root)
        require(isinstance(digest, str) and bool(re.fullmatch(r"[0-9a-f]{64}", digest)), "source digest")
    require(value["ready_context_bindings"] == _ready_context(backend, root, verify_files, check), "fixed fresh ready context")
    if require_ready:
        require(value["execution_ready"] is True, "Execution is not ready: fresh target preflight required")
    if verify_files:
        for member in list(value["input_bindings"].values()) + list(value["expanded_source_bindings"].values()) + list(value["first_seed_source_bindings"].values()) + list(backend["inputs"].values()):
            verify_binding(member, root, check)
        for rel, expected in value["source_hashes"].items():
            require(sha256_file(relative_path(rel, root), check) == expected, "source changed: " + rel)
    check()
    return value


def bitwise_equal(left, right):
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


def raw_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def first_window_expected_sha(protocol=None):
    if protocol is not None:
        require(protocol["spec"]["expected_output_raw_sha256"] == EXPECTED_RAW_SHA, "batch4 first-window hash")
    return EXPECTED_RAW_SHA


def _load_npz(path, names, max_bytes, check):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        require(len(entries) == len(names) and {entry.filename for entry in entries} == {name + ".npy" for name in names}, "NPZ exact member schema")
        require(sum(entry.file_size for entry in entries) <= max_bytes, "NPZ uncompressed cap")
        require(all(entry.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for entry in entries), "NPZ compression")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in names}
    check()
    return arrays


def validate_arrays(bank, archived, statistics, *, batch=6):
    require(type(batch) is int and batch in (4, 6), "only original4 or combined6")
    require(set(bank) == set(TAILS) | set(SHARED), "bank exact schema")
    for key, (dtype, tail) in {**TAILS, **SHARED}.items():
        shape = (batch,) + tail if key in TAILS else tail
        array = bank[key]
        require(isinstance(array, np.ndarray) and array.dtype == np.dtype(dtype) and array.shape == shape and np.isfinite(array).all(), "bank array identity: " + key)
    require(set(archived) == {"seed" + str(seed) for seed in SEEDS}, "both original archived seeds")
    for key, array in archived.items():
        require(array.dtype == np.float32 and array.shape == (batch, 16, 34, 192) and np.isfinite(array).all(), "archived raw shape/dtype/finite: " + key)
        require(bitwise_equal(array[:, 1:, :20], array[:, :-1, 10:30]), "archived own-history overlap")
    for ci, clip in enumerate(CLIPS[:batch]):
        require((bank["speaker"][ci, :, 0] == clip["speaker"]).all(), "original speaker/order")
    require(set(statistics) == {"aa_mean", "aa_std", "face_mean", "face_std"}, "current statistics schema")
    for key, values in statistics.items():
        shape = (141,) if key.startswith("aa_") else (51,)
        require(values.dtype == np.float32 and values.shape == shape and np.isfinite(values).all(), "current statistics array")
        effective = np.maximum(values, np.float32(.01)) if key == "aa_std" else values
        require(bitwise_equal(effective, bank[key]), "embedded/current statistics: " + key)
    require((bank["aa_std"] >= np.float32(.01)).all() and (bank["face_std"] > 0).all() and (bank["official_aa_std"] > 0).all() and (bank["official_face_std"] > 0).all(), "statistics std positivity")
    require(bitwise_equal(bank["target"][:, 1:, :24], bank["target"][:, :-1, 10:34]), "target contiguous34 overlap")
    joined = np.concatenate([bank["target"][:, 0, :30]] + [bank["target"][:, wi, 20:30] for wi in range(1, 16)] + [bank["target"][:, -1, 30:34]], axis=1)
    require(bitwise_equal(joined, bank["target_joined"]), "target joined184 provenance")
    face = joined[..., 141:].astype(np.float64) * bank["face_std"] + bank["face_mean"]
    require(float(np.max(np.abs(face - bank["raw_gt_face"]))) <= 1e-6, "raw51 face GT consistency")
    decoded = joined[..., :141].astype(np.float64) * bank["aa_std"] + bank["aa_mean"]
    def quaternion(vector):
        vector = vector.reshape(batch, 184, 47, 3)
        norm = np.linalg.norm(vector, axis=-1, keepdims=True)
        return np.concatenate((vector * .5 * np.sinc(norm / (2 * np.pi)), np.cos(norm / 2)), axis=-1)
    dots = np.clip(np.abs(np.sum(quaternion(decoded) * quaternion(bank["raw_gt_axis_angle"]), axis=-1)), 0, 1)
    require(float(np.max(2 * np.arccos(dots))) <= np.deg2rad(1e-4), "raw principal141 GT rotations")
    require(raw_sha256(archived["seed144123"][:4, 0]) == EXPECTED_RAW_SHA, "originalbatch4 first-window SHA")
    return bank, archived


def load_bank(protocol, *, root=ROOT, check=None):
    check = check or (lambda: None)
    value = validate_protocol(protocol, root=root, verify_files=False, check=check)
    for member in list(value["input_bindings"].values()) + list(value["expanded_source_bindings"].values()) + list(value["first_seed_source_bindings"].values()):
        verify_binding(member, root, check)
    bank = _load_npz(relative_path(INPUT_PATHS["expanded_inputs"], root), set(TAILS) | set(SHARED), 64 << 20, check)
    archived = _load_npz(relative_path(INPUT_PATHS["expanded_e9_archive"], root), {"seed" + str(seed) for seed in SEEDS}, 8 << 20, check)
    stats = {key: np.load(relative_path(value["backend_identity_protocol"]["inputs"][key]["path"], root), allow_pickle=False) for key in ("aa_mean", "aa_std", "face_mean", "face_std")}
    validate_arrays(bank, archived, stats, batch=6)
    selected = {key: array[:4].copy() if key in TAILS else array.copy() for key, array in bank.items()}
    selected_archive = {key: array[:4].copy() for key, array in archived.items()}
    validate_arrays(selected, selected_archive, stats, batch=4)
    original_rel = "bvh_output/official_diffsheg/paired_diagnostic_v1"
    original = _load_npz(relative_path(original_rel + "/inputs.npz", root), set(TAILS) | set(SHARED), 64 << 20, check)
    original_archive = _load_npz(relative_path(original_rel + "/e9_outputs.npz", root), set(selected_archive), 4 << 20, check)
    require(all(bitwise_equal(selected[key], original[key]) for key in selected), "selected originalbatch4 conditions/statistics bitwise")
    require(all(bitwise_equal(selected_archive[key], original_archive[key]) for key in selected_archive), "selected originalbatch4 archived arrays bitwise")
    check()
    return selected, selected_archive
