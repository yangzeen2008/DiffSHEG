"""E172 CPU-only contract for one original-batch4 full 50/25 comparison.

The archived E148 batch4 layout, E170 six-bank provenance and E171 input
contract remain frozen. Preparation does not import Torch, load a model, touch
the GPU, or write an execution protocol. Only a separately frozen fresh target
can admit one bounded read-only run; all full50 chains gate any step25 sampling.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re

import numpy as np

from assets import e9_batch4_cost_probe_contract_v1 as inherited

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "e9_batch4_quality_first_v1"
OUT_REL = "bvh_output/official_diffsheg/e9_batch4_quality_first_v1"
LOG_REL = "logs/e172_batch4_quality_first_20261011"
TARGET_REL = "logs/e167_solver_comparison_batch4_fullchain_20261011"
INHERITED_REL = "bvh_output/official_diffsheg/e9_batch4_cost_probe_v1/protocol.json"
INHERITED_BINDING = {"path": INHERITED_REL, "bytes": 54858,
    "sha256": "43a9b2c0db649169fd3c8dec97bdf451893f5465b9072ad8de241176efcb4e7a"}
TARGET_GENERATOR_REL = TARGET_REL + "/prepare_target_preflight_v1.py"
TARGET_GENERATOR_SHA = inherited.TARGET_GENERATOR_SHA
FROZEN_ADDITIONAL_SOURCES = (
    "assets/run_e9_solver_quality_first_v2.py",
    "assets/analyze_e9_solver_quality_first_v2.py",
    "tests/regression/e9_solver_quality_first_v2_checks.py",
    "tests/regression/e9_solver_quality_first_v2_metrics_checks.py",
    "assets/analyze_e9_solver_seams_v1.py",
    "tests/regression/e9_solver_seams_v1_checks.py",
)
FROZEN_ADDITIONAL_HASHES = {
    "assets/run_e9_solver_quality_first_v2.py": "a8cce41be31fef5c14b3da5694c165139d81fb44cc630e15f1adcb1dbdba8d03",
    "assets/analyze_e9_solver_quality_first_v2.py": "9ce98eb0c124bd607ef10b696c60b7ff9c63f497a44d75af758db3e839e6945f",
    "tests/regression/e9_solver_quality_first_v2_checks.py": "709408eed219bd6853eb482ac6d33c6dbecc1b7df8dcb8be7ad57906d1e51b8e",
    "tests/regression/e9_solver_quality_first_v2_metrics_checks.py": "6b28817e9bb3fa95c4e5cf3771103c17626fa58ebb76ab0a76bbd7d1dc06fc06",
    "assets/analyze_e9_solver_seams_v1.py": "4914f24eb0de1c88520b61f6d9523885f491cee8365415a23d4fa6de88b895e5",
    "tests/regression/e9_solver_seams_v1_checks.py": "abf5da494611185ca22ae750f53e6f03ca700e1853a9c5f270efda423076ffd4",
}
NEW_SOURCES = (
    "assets/e9_batch4_quality_first_contract_v1.py",
    "assets/run_e9_batch4_quality_first_v1.py",
    "assets/analyze_e9_batch4_quality_first_v1.py",
    "tests/regression/e9_batch4_quality_first_contract_v1_checks.py",
    "tests/regression/e9_batch4_quality_first_runtime_v1_checks.py",
    "tests/regression/e9_batch4_quality_first_metrics_v1_checks.py",
    TARGET_GENERATOR_REL,
)
CLIPS = copy.deepcopy(inherited.CLIPS[:4])
SEEDS = (144123, 244123)
STEPS = (50, 25)
SHAPE = (4, 34, 192)
OUTPUT_SHAPE = (2, 4, 16, 34, 192)
EXPECTED_CALLS = 9900
CAPS = {"wall_seconds": 900, "field_calls": 10000,
    "cuda_allocated_bytes": 2 << 30, "host_rss_bytes": 8 << 30,
    "raw_export_bytes": 32 << 20}
HEARTBEAT_WRITE_POLICY = copy.deepcopy(inherited.HEARTBEAT_WRITE_POLICY)
EXPECTED_ARCHIVE_SHA = {
    "seed144123": "76baac128c5a45602bbdb3e2d2ffd57190c6b9fe5442cc2181767ffa1a4f7361",
    "seed244123": "11cca0e8e62742b14ffd87d83b68dc226439fd52dd257c28b88d1431b37a6392",
}
SPEC = dict(solver="rk4", precision="float32", steps=list(STEPS), seeds=list(SEEDS),
    clips=[clip["clip"] for clip in CLIPS], batch_size=4, global_clip_slice=[0, 4],
    windows_per_chain=16, shape=list(SHAPE), output_shape=list(OUTPUT_SHAPE), repetitions=1,
    warmups=[50, 25], completed_windows=66, completed_chains=4,
    field_calls_quality=9600, field_calls_warmups=300, field_calls_expected=EXPECTED_CALLS,
    first_commit=[0, 30], later_commit=[20, 30], next_history=[10, 30], lookahead=[30, 34],
    committed_frames=180, paired_seed_rule="seed_base + window_index",
    schedule="50 warmup; both complete 50 chains; full bitwise replay gate; 25 warmup; both complete 25 chains",
    replay_gate="bitwise_all_windows_both_seeds_step50_before_any_step25", own_generated_history=True,
    archived50_chain_raw_sha256=copy.deepcopy(EXPECTED_ARCHIVE_SHA),
    postprocessing=dict(release_blend=0, angular_speed_limit=0, smoothing=0),
    optimizer_updates=0, training_authorized=False, sealed_holdout_read=False,
    automatic_retries=0, budget_extension=False, formal_main_table_admitted=False,
    default_promotion_authorized=False)
TIMING_SCOPE = ("Synchronized sampler using precomputed Mel/HuBERT; excludes "
    "loading, condition preparation, D2H and durable saves; includes observer "
    "overhead. All excluded stages consume the inclusive 900-second budget. "
    "One repetition is descriptive timing only, not end-to-end latency.")
SCIENTIFIC_SCOPE = ("Fixed E9, four already-open characterize training clips in their original batch4 order "
    "and two seeds; complete native RK4/50 and RK4/25 own-history chains, raw outputs. "
    "Windows and seeds are not independent source samples; no noninferiority, naturalness, "
    "population diversity, generalization or formal efficiency claim. The separate two-clip "
    "original-batch2 experiment is not rerun or pooled by this runtime.")
BACKEND_IDENTITY_SCOPE = ("Inherited88-source CPU contract proves E9 identity and originalbatch4 inputs; "
    "E171 one-window replay is not a full50-chain gate. Fresh target proof and new complete replay are required.")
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
ContractError = inherited.ContractError
require, frozen_equal, read_json = inherited.require, inherited.frozen_equal, inherited.read_json
sha256_file, relative_path = inherited.sha256_file, inherited.relative_path
binding, verify_binding = inherited.binding, inherited.verify_binding
bitwise_equal, raw_sha256 = inherited.bitwise_equal, inherited.raw_sha256
validate_arrays = inherited.validate_arrays


def _inherited_protocol(root=ROOT, check=None, verify_files=False):
    path = verify_binding(INHERITED_BINDING, root, check)
    value = inherited.validate_protocol(path, root=root, check=check, verify_files=verify_files)
    require(value["execution_ready"] is False and value["target_preflight"] is None
        and value["ready_context_bindings"] is None and len(value["source_hashes"]) == 88,
        "Frozen E171 CPU contract is unready and has exactly88 sources")
    return value


def _ready_context(backend, root=ROOT, verify_files=True, check=None):
    if not backend["execution_ready"]:
        return None
    require(backend["target_preflight"]["owned_process_stop_proof"]["path"]
        == READY_CONTEXT_PATHS["owned_stop_proof"], "Fresh E172 fullchain proof required")
    members = {key: binding(rel, root, check) for key, rel in READY_CONTEXT_PATHS.items()}
    require(frozen_equal(backend, read_json(relative_path(READY_CONTEXT_PATHS["target_protocol"], root))),
        "Nested backend equals this fresh fullchain target protocol")
    complete = read_json(relative_path(READY_CONTEXT_PATHS["target_completion"], root))
    require(complete["status"] == "TARGET_PREFLIGHT_COMPLETE_NO_MODEL_SAMPLING"
        and complete["checkpoint_loaded"] is False and complete["model_calls"] == 0
        and complete["optimizer_updates"] == 0, "Fresh preflight did zero model work")
    generator = {"path": TARGET_GENERATOR_REL, "bytes": 14465, "sha256": TARGET_GENERATOR_SHA}
    require(complete["generator"] == generator and complete["target_protocol"] == members["target_protocol"]
        and complete["outer_supervisor_receipt"] == members["outer_supervision"], "Fresh preflight completion joins")
    proof = read_json(relative_path(READY_CONTEXT_PATHS["owned_stop_proof"], root))
    expected = [{"kind": kind, **members[key]} for kind, key in (("wall", "wall_stop"), ("host_rss", "rss_stop"))]
    require(proof["receipts"] == expected and proof["device_probe"] == members["device_identity"]
        and proof["device_probe_supervision"] == members["device_supervision"]
        and proof["generator"] == generator, "Fresh stop/device proof joins")
    if verify_files:
        from assets import run_e9_solver_comparison as core
        core.require_execution_ready(backend)
        core.verify_target_stop_proof(backend, root=Path(root))
    return members


def make_protocol(backend_protocol=None, *, root=ROOT):
    """Return an in-memory protocol; default remains unready and writes nothing."""
    prior = _inherited_protocol(root)
    backend = copy.deepcopy(prior["backend_identity_protocol"] if backend_protocol is None else backend_protocol)
    sources = dict(prior["source_hashes"])
    sources.update(FROZEN_ADDITIONAL_HASHES)
    sources.update({rel: sha256_file(relative_path(rel, root)) for rel in NEW_SOURCES})
    require(sources[TARGET_GENERATOR_REL] == TARGET_GENERATOR_SHA, "Fresh preflight generator drift")
    value = dict(schema=SCHEMA, experiment="E-172", output_dir=OUT_REL,
        status="FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN" if backend["execution_ready"] else "CPU_ONLY_PREPARED_NOT_EXECUTABLE",
        execution_ready=backend["execution_ready"], target_preflight=copy.deepcopy(backend["target_preflight"]),
        spec=copy.deepcopy(SPEC), resource_caps=copy.deepcopy(CAPS), heartbeat_write_policy=copy.deepcopy(HEARTBEAT_WRITE_POLICY),
        timing_scope=TIMING_SCOPE, scientific_scope=SCIENTIFIC_SCOPE, clips=copy.deepcopy(CLIPS),
        input_bindings=copy.deepcopy(prior["input_bindings"]),
        expanded_source_bindings=copy.deepcopy(prior["expanded_source_bindings"]),
        first_seed_source_bindings=copy.deepcopy(prior["first_seed_source_bindings"]),
        inherited_input_contract_binding=copy.deepcopy(INHERITED_BINDING), backend_identity_scope=BACKEND_IDENTITY_SCOPE,
        backend_identity_protocol=backend, source_hashes=sources,
        ready_context_bindings=_ready_context(backend, root))
    validate_protocol(value, root=root, verify_files=True)
    return value


def validate_protocol(path_or_dict, *, root=ROOT, verify_files=True, check=None, require_ready=False):
    check = check or (lambda: None)
    check()
    value = copy.deepcopy(path_or_dict) if isinstance(path_or_dict, dict) else read_json(path_or_dict)
    keys = {"schema", "experiment", "output_dir", "status", "execution_ready", "target_preflight", "spec", "resource_caps",
        "heartbeat_write_policy", "timing_scope", "scientific_scope", "clips", "input_bindings", "expanded_source_bindings",
        "first_seed_source_bindings", "inherited_input_contract_binding", "backend_identity_scope", "backend_identity_protocol",
        "source_hashes", "ready_context_bindings"}
    require(set(value) == keys and value["schema"] == SCHEMA and value["experiment"] == "E-172"
        and value["output_dir"] == OUT_REL, "E172 protocol schema/scope")
    for key, expected in (("spec", SPEC), ("resource_caps", CAPS), ("heartbeat_write_policy", HEARTBEAT_WRITE_POLICY),
        ("timing_scope", TIMING_SCOPE), ("scientific_scope", SCIENTIFIC_SCOPE), ("clips", CLIPS),
        ("inherited_input_contract_binding", INHERITED_BINDING), ("backend_identity_scope", BACKEND_IDENTITY_SCOPE)):
        require(frozen_equal(value[key], expected), "Frozen batch4 fullchain field changed: " + key)
    prior = _inherited_protocol(root, check)
    for key in ("input_bindings", "expanded_source_bindings", "first_seed_source_bindings"):
        require(value[key] == prior[key], "Frozen E170/E171 input whitelist changed: " + key)
    backend = value["backend_identity_protocol"]
    inherited.legacy.validate_structure(backend, root=root, verify_files=verify_files, check=check)
    expected_backend = copy.deepcopy(prior["backend_identity_protocol"])
    for key in ("status", "execution_ready", "target_preflight"):
        expected_backend[key] = backend[key]
    require(frozen_equal(backend, expected_backend), "Frozen E9 backend identity; only fresh target fields may change")
    require(type(value["execution_ready"]) is bool and value["execution_ready"] == backend["execution_ready"]
        and value["target_preflight"] == backend["target_preflight"], "Top/nested admission identity")
    require(value["status"] == ("FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN" if value["execution_ready"]
        else "CPU_ONLY_PREPARED_NOT_EXECUTABLE"), "Readiness status")
    sources = value["source_hashes"]
    require(set(sources) == set(prior["source_hashes"]) | set(FROZEN_ADDITIONAL_SOURCES) | set(NEW_SOURCES),
        "Fixed inherited88 plus6 plus7 source whitelist")
    require({rel: sources[rel] for rel in prior["source_hashes"]} == prior["source_hashes"], "Inherited88 source digests")
    require({rel: sources[rel] for rel in FROZEN_ADDITIONAL_SOURCES} == FROZEN_ADDITIONAL_HASHES,
        "Frozen E169/E170 additional6 source digests")
    require(sources[TARGET_GENERATOR_REL] == TARGET_GENERATOR_SHA, "Fresh fullchain generator source")
    for rel, digest in sources.items():
        relative_path(rel, root)
        require(isinstance(digest, str) and bool(re.fullmatch(r"[0-9a-f]{64}", digest)), "Source digest syntax")
    require(value["ready_context_bindings"] == _ready_context(backend, root, verify_files, check), "Fresh ready context")
    if require_ready:
        require(value["execution_ready"] is True, "Execution is not ready: fresh E172 fullchain target required")
    if verify_files:
        for member in list(value["input_bindings"].values()) + list(value["expanded_source_bindings"].values()) + list(value["first_seed_source_bindings"].values()) + list(backend["inputs"].values()):
            verify_binding(member, root, check)
        for rel, expected in sources.items():
            require(sha256_file(relative_path(rel, root), check) == expected, "Source changed: " + rel)
    check()
    return value


def validate_archive(archived):
    require(set(archived) == set(EXPECTED_ARCHIVE_SHA), "Both originalbatch4 archived seeds")
    for name, digest in EXPECTED_ARCHIVE_SHA.items():
        array = archived[name]
        require(isinstance(array, np.ndarray) and array.dtype == np.float32
            and array.shape == (4, 16, 34, 192) and np.isfinite(array).all(), "Full batch4 archive dtype/shape/finite")
        require(bitwise_equal(array[:, 1:, :20], array[:, :-1, 10:30]), "Full batch4 archive own history")
        require(raw_sha256(array) == digest, "Full originalbatch4 archive raw hash: " + name)
    return archived


def load_bank(protocol, *, root=ROOT, check=None):
    """Verify complete sealed six-bank, then return the exact original4 slice."""
    check = check or (lambda: None)
    validate_protocol(protocol, root=root, verify_files=False, check=check)
    prior = _inherited_protocol(root, check)
    bank4, archive4 = inherited.load_bank(prior, root=root, check=check)
    validate_archive(archive4)
    check()
    return bank4, archive4
