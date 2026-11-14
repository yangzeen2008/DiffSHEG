"""E173 CPU JSON-only admission of fixed, independently audited E169/E172 reports.

This module has no array or training-framework imports, no model execution API,
and no GPU readiness field. It never reopens checkpoints or prediction NPZ.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "e9_six_source_cpu_summary_v1"
OUT_REL = "bvh_output/official_diffsheg/e9_six_source_cpu_summary_v1"
LOG_REL = "logs/e173_six_source_cpu_summary_20261011"
STATUS = "FROZEN_CPU_JSON_SUMMARY_NO_MODEL_EXECUTION"
CLIPS = ("1_wayne_0_22_22", "2_scott_0_101_101", "3_solomon_0_57_57",
         "4_lawrence_0_6_6", "2_scott_0_26_26", "4_lawrence_0_108_108")
SEEDS, STEPS = (144123, 244123), (50, 25)
STAGES = {"full": [0, 180], "first30": [0, 30], "later150": [30, 180]}
REPORT_SCHEMAS = {"E169": "e9_solver_quality_first_cpu_metrics_v2",
                  "E172": "e9_batch4_quality_first_cpu_metrics_v1"}
MODEL_HASH = "47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5"
CHECKPOINT_HASH = "7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9"
CAPS = {"wall_seconds": 60, "rss_bytes": 1024**3, "export_bytes": 32*1024**2}
SPEC = {"algorithm": "audited_json_sufficient_statistics_cpu_only", "clips": list(CLIPS),
        "speaker_ids_per_clip": [0, 1, 2, 3, 1, 3], "source_clip_count": 6, "speaker_count": 4,
        "seeds": list(SEEDS), "steps": list(STEPS), "stages": STAGES, "fps": 15,
        "committed_frames_per_clip": 180, "source_seed_chains_per_scheme": 12,
        "batch_widths": {"E169": 2, "E172": 4}, "timing_must_remain_stratified": True,
        "base_panel_scope": "clip_seed", "rms_pooling": "sum_count_times_squared_rms_before_square_root",
        "pooled_percentiles_from_json": False, "input_npz_read": False, "prediction_npz_read": False}
SCIENCE_SCOPE = {"descriptive_development_only": True, "new_six_clip_gpu_execution": False,
                 "formal_noninferiority": False, "naturalness": False, "population_generalization": False,
                 "end_to_end_latency": False, "default_promotion": False, "training_admission": False,
                 "seeds_nested_within_clip_and_speaker": True, "windows_or_stages_independent": False}
SOURCE_RELS = ("assets/e9_six_source_summary_contract_v1.py",
               "assets/analyze_e9_six_source_summary_v1.py",
               "tests/regression/e9_six_source_summary_contract_v1_checks.py",
               "tests/regression/e9_six_source_summary_v1_checks.py")

# Immutable digests are inserted once from the actual audited JSON catalogue,
# then checked independently of supplied protocol bindings or status strings.
PINNED_INPUTS = {
  "e169_report": {
    "path": "bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/quality_first_metrics.json",
    "bytes": 2562934,
    "sha256": "fa5f5971b057e2f047dd8906af9543e01e91c63d1653641958bb086902860465"
  },
  "e169_quality_completion": {
    "path": "bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/quality_first_metrics_completion.json",
    "bytes": 580,
    "sha256": "2864cc1dbfc2477edd9ce49d339954bd3f400665826e100514701d1cebfc732d"
  },
  "e169_ready": {
    "path": "logs/e167_solver_comparison_quality_first_v2_20261011/execution_protocol_v2.json",
    "bytes": 61899,
    "sha256": "50cced513294d93dfdad08a1e7e263c58bba586a2d0d996e6ec1a09c3283635d"
  },
  "e169_runtime_completion": {
    "path": "bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/runtime_completion.json",
    "bytes": 2495,
    "sha256": "9e48cd12ca54f814ec8ed15e5ea4c005a50bac9e2616b79aea94888a97309d02"
  },
  "e169_audit": {
    "path": "logs/e167_solver_comparison_quality_first_v2_20261011/independent_review_terminal_v2_verified.json",
    "bytes": 15202,
    "sha256": "b6a92ef408eaf61ff2b96e43e06561eef0303c68b2005d6614362ad28cfef038"
  },
  "e169_final": {
    "path": "logs/e167_solver_comparison_quality_first_v2_20261011/quality_comparison_final_receipt_v1.json",
    "bytes": 1083563,
    "sha256": "7ffff37da2e221c378771c18d952d0d0e70ac8a76deb2a52ad11180bf049fc69"
  },
  "e172_report": {
    "path": "bvh_output/official_diffsheg/e9_batch4_quality_first_v1/metrics_cpu_v1/batch4_quality_first_metrics.json",
    "bytes": 10184697,
    "sha256": "08108122eb28336d748b8f71ab4a1146536a6399141f3ea18564a1d00bbd698e"
  },
  "e172_quality_completion": {
    "path": "bvh_output/official_diffsheg/e9_batch4_quality_first_v1/metrics_cpu_v1/batch4_quality_first_metrics_completion.json",
    "bytes": 590,
    "sha256": "c33464de6fbae0ec01ef43ae0236464f479c4fe93db7f58407a5d3cec030c6df"
  },
  "e172_ready": {
    "path": "logs/e172_batch4_quality_first_20261011/execution_protocol_v1.json",
    "bytes": 80358,
    "sha256": "158eccdc395c1f28c51250bd905cff0dc45b50693c8063da792f3a4b454b907b"
  },
  "e172_runtime_completion": {
    "path": "bvh_output/official_diffsheg/e9_batch4_quality_first_v1/runtime/runtime_completion.json",
    "bytes": 45936,
    "sha256": "82fcc4122a8dde024eedb83b2a2863c91c2f35b40e6fefcff94c9b23dca6ce0a"
  },
  "e172_graph": {
    "path": "logs/e172_batch4_quality_first_20261011/independent_batch4_full_graph_review_receipt_v1.json",
    "bytes": 82205,
    "sha256": "47891eb3ff504a13e4b2b8e0bb8ea9273eaac39ae02c7d7ee45760565dd3fdfd"
  },
  "e172_math": {
    "path": "logs/e172_batch4_quality_first_20261011/independent_joint_scalar_review_receipt_v1.json",
    "bytes": 83875,
    "sha256": "2bb7cd68cccc6d0510db4de2784ce74d19e35e6eb109c099c35af6dbf3243562"
  },
  "e172_final": {
    "path": "logs/e172_batch4_quality_first_20261011/batch4_quality_final_receipt_v1.json",
    "bytes": 790378,
    "sha256": "b375bf8b4042778ddfffd12954d2d8e9d83463b6dd86bb1c85adbd66ce6c1412"
  },
  "expanded_data_card": {
    "path": "logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_bank_v1/data_card_v1.json",
    "bytes": 31423,
    "sha256": "b12ecac0bbc32d59a8c3144f26e9fff3904320d90f8b42530beed35ef0db2238"
  },
  "expanded_completion": {
    "path": "logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_bank_v1/completion.json",
    "bytes": 11737,
    "sha256": "da2fd952676ae53fc9aee4b857202db47323dca8618682467c7cb4ff2e7a5627"
  },
  "first_seed_provenance": {
    "path": "logs/e170_solver_expansion_preparation_20261011/e148_first_seed_provenance_receipt_v1.json",
    "bytes": 2126,
    "sha256": "c9fe5aa454015f0ab0813fbe492b0ce12427d318687ebddd697c4bf65197aed8"
  },
  "compatibility_review": {
    "path": "logs/e173_six_source_cpu_summary_20261011/compatibility_review_v1.json",
    "bytes": 15601,
    "sha256": "cd5af4eb0873b010e485ffe25146d6cf3eee82670f434d608efc06c9bc62ce45"
  }
}
HISTORICAL_SOURCE_BINDINGS = [
  {
    "path": "assets/analyze_e9_solver_comparison.py",
    "bytes": 33482,
    "sha256": "4313c7b2eca085c70a6a5d7271274b74e733e9fc4c78155fb945b56176692b62"
  },
  {
    "path": "assets/analyze_official_pair_quality_regions.py",
    "bytes": 35479,
    "sha256": "77a37d12208a6255f741961f0fe70031af7d0266dfcacc0841f6676d3f2346b7"
  },
  {
    "path": "assets/analyze_e9_solver_quality_first_v2.py",
    "bytes": 21795,
    "sha256": "9ce98eb0c124bd607ef10b696c60b7ff9c63f497a44d75af758db3e839e6945f"
  },
  {
    "path": "assets/analyze_e9_batch4_quality_first_v1.py",
    "bytes": 35872,
    "sha256": "9955891a3c4a1d4b7a85c160236018f61909acb9cb5a6f4ab781cd9a68269d47"
  }
]


class ContractError(RuntimeError):
    pass


def require(condition, label):
    if not condition:
        raise ContractError(label)


def _same(actual, expected, label):
    require(json.dumps(actual, sort_keys=True, separators=(",", ":"), allow_nan=False) ==
            json.dumps(expected, sort_keys=True, separators=(",", ":"), allow_nan=False), label)


def safe_path(relative, *, root=ROOT):
    require(isinstance(relative, str) and relative and "\\" not in relative and ":" not in relative,
            "relative POSIX path required")
    require(not Path(relative).is_absolute() and all(part not in ("", ".", "..") for part in relative.split("/")),
            "unsafe or noncanonical path")
    root = Path(root).resolve()
    current = root
    for part in relative.split("/"):
        current = current / part
        require(not current.is_symlink(), "symlink evidence component")
    require(current.resolve().is_relative_to(root), "path outside root")
    return current


def file_binding(relative, *, root=ROOT):
    path = safe_path(relative, root=root)
    require(path.is_file(), "missing identity file: "+relative)
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024*1024):
            size += len(chunk)
            digest.update(chunk)
    return {"path": relative, "bytes": size, "sha256": digest.hexdigest()}


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(value):
        raise ContractError("nonfinite JSON constant: "+value)

    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "JSON must be a regular file")
    require(path.stat().st_size <= 16*1024**2, "input JSON cap exceeded")
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=reject_constant)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("invalid JSON") from exc


def validate_evidence(items):
    """Pure semantic joins; pins are checked separately before loading these JSONs."""
    require(set(items) == set(PINNED_INPUTS), "exact fixed JSON tags required")
    r2, r4 = items["e169_report"], items["e172_report"]
    p2, p4 = items["e169_ready"], items["e172_ready"]
    b2, b4 = p2["backend_identity_protocol"], p4["backend_identity_protocol"]
    for tag, report, ready, count in [("e169", r2, p2, 2), ("e172", r4, p4, 4)]:
        experiment = tag.upper()
        _same(report["schema"], REPORT_SCHEMAS[experiment], "report schema")
        require(report["status"] == "COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW", "report completion status")
        seal, completion = items[tag+"_quality_completion"], items[tag+"_runtime_completion"]
        require(seal["schema"] == report["schema"] and seal["metrics_sha256"] == PINNED_INPUTS[tag+"_report"]["sha256"] and
                type(seal["bytes"]) is int and seal["bytes"] == PINNED_INPUTS[tag+"_report"]["bytes"], "report publication SHA join")
        require(report["bindings"]["protocol_sha256"] == PINNED_INPUTS[tag+"_ready"]["sha256"] and
                report["bindings"]["completion_sha256"] == PINNED_INPUTS[tag+"_runtime_completion"]["sha256"], "report ready/completion SHA join")
        require(ready["execution_ready"] is True and ready["status"] == "FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN", "historical ready gate")
        expected_clips = list(CLIPS[4:]) if count == 2 else list(CLIPS[:4])
        _same(ready["spec"]["clips"], expected_clips, "historical original clip layout")
        for key, expected in {"batch_size": count, "committed_frames": 180, "windows_per_chain": 16,
                              "first_commit": [0, 30], "later_commit": [20, 30], "next_history": [10, 30],
                              "lookahead": [30, 34], "own_generated_history": True, "seeds": list(SEEDS),
                              "steps": list(STEPS), "precision": "float32", "solver": "rk4",
                              "replay_gate": "bitwise_all_windows_both_seeds_step50_before_any_step25"}.items():
            _same(ready["spec"][key], expected, "historical support/own-history identity: "+key)
        for key in ["scientific_admission", "formal_main_table_admitted", "default_changed", "training_authorized"]:
            require(report[key] is False, "report cannot grant scientific/model admission")
        require(report["optimizer_updates"] == 0 and report["model_calls_by_analyzer"] == 0 and report["gpu_calls_by_analyzer"] == 0,
                "CPU scoring has zero model work")
        require(completion["completed"] is True and completion["field_calls"] == 9900 and
                completion["completed_windows"] == 66 and completion["completed_chains"] == 4, "historical complete9900/66/4")
        require(completion["model_hash_before"] == completion["model_hash_after"] == MODEL_HASH and
                completion["optimizer_updates"] == 0 and completion["model_updates"] == 0, "same immutable E9 model/zero updates")
        expected = (42, 21, 6, 18) if count == 2 else (90, 45, 12, 30)
        _same([len(report["quality"][key]) for key in ["condition_panels", "paired_changes", "gt_identity_controls", "two_seed_responses"]],
              list(expected), "complete unfiltered quality inventory")
        base = [row for row in report["quality"]["condition_panels"] if row["scope"] == "clip_seed"]
        expected_keys = {(step, stage, clip, seed) for step in STEPS for stage in STAGES for clip in expected_clips for seed in SEEDS}
        observed = [(row["steps"], row["stage"], row["clip"], row["seed"]) for row in base]
        require(len(observed) == len(set(observed)) and set(observed) == expected_keys, "complete source/seed/stage base panels")
    for key in ["checkpoint", "aa_mean", "aa_std", "face_mean", "face_std"]:
        _same(b2["inputs"][key], b4["inputs"][key], "shared checkpoint/normalization binding")
    require(b2["inputs"]["checkpoint"]["sha256"] == CHECKPOINT_HASH, "fixed E9 checkpoint identity")
    for key in ["joint_names", "facial_names", "metric_support"]:
        _same(b2[key], b4[key], "shared physical/name schema")
    for key in ["pose_groups", "face_groups", "postprocessing", "stage_boundary_note"]:
        _same(r2["quality"][key], r4["quality"][key], "shared quality formula/support")

    audit, final = items["e169_audit"], items["e169_final"]
    require(audit["status"] == "PASS_INDEPENDENT_QUALITY_FIRST_RUNTIME" and
            audit["quality_scalar_review"]["status"] == "PASS_INDEPENDENT_SCALAR_RECALCULATION", "E169 independent audit status")
    _same(final["quality_metrics"], PINNED_INPUTS["e169_report"], "E169 reviewed report exact binding")
    _same(final["independent_review"], PINNED_INPUTS["e169_audit"], "E169 independent audit exact binding")
    _same(final["execution_protocol"], PINNED_INPUTS["e169_ready"], "E169 final ready join")
    require(audit["protocol_sha256"] == PINNED_INPUTS["e169_ready"]["sha256"] and
            audit["final_completion_sha256"] == PINNED_INPUTS["e169_runtime_completion"]["sha256"], "E169 audit completion/ready binding")
    require(audit["full_step50_replay"]["bitwise_both_seeds_all_windows"] is True and
            audit["full_step50_replay"]["actual_field_calls"] == 6600, "E169 exact complete50 gate")
    graph, maths = items["e172_graph"], items["e172_math"]
    require(graph["status"] == "PASS_INDEPENDENT_COMPLETE_BATCH4_GRAPH_AND_RAW_REPLAY" and
            maths["status"] == "PASS_INDEPENDENT_JOINT_SCALAR_RECALCULATION", "E172 independent graph/math status")
    require(PINNED_INPUTS["e172_report"] in graph["verified_bindings"] and PINNED_INPUTS["e172_report"] in maths["verified_bindings"],
            "E172 report must have been independently SHA-reviewed")
    require(graph["actual_field_calls"] == 9900 and graph["full50_gate_field_calls"] == 6600 and
            graph["completed_batched_windows"] == 66 and graph["completed_batched_chains"] == 4, "E172 complete gate support")
    require(items["e172_final"]["source_clip_count"] == 4 and items["e172_final"]["speaker_count"] == 4 and
            items["e172_final"]["actual_batched_field_calls"] == 9900, "E172 existing final identity")

    card = items["expanded_data_card"]
    _same([row["clip"] for row in card["clips"]], list(CLIPS), "six-source original4+2 order")
    _same([row["speaker"] for row in card["clips"]], SPEC["speaker_ids_per_clip"], "six clips/four speakers")
    require(card["identity"]["checkpoint_sha256_metadata_only"] == CHECKPOINT_HASH and
            card["identity"]["encoder_state_sha256_metadata_only"] == MODEL_HASH, "expanded fixed model identity")
    require(card["identity"]["cross_bank_statistics_bitwise"] is True and
            card["identity"]["embedded_current_statistics_bitwise"] is True, "expanded prior normalization identity")
    _same(card["identity"]["joint_names"], b2["joint_names"], "expanded joint schema")
    _same(card["identity"]["facial_names"], b2["facial_names"], "expanded facial schema")
    require(all(row["source_start_frame15"] == 100 and row["common_frames"] == 180 for row in card["clips"]), "raw GT source-frame identity")
    for key, width in [("raw_gt_axis_angle", 141), ("raw_gt_face", 51)]:
        _same(card["array_schema"][key], {"dtype": "float64", "shape": [6, 184, width]}, "GT schema/support")
    published = items["expanded_completion"]["artifacts"]["data_card_v1.json"]
    _same(published, {key: PINNED_INPUTS["expanded_data_card"][key] for key in ["bytes", "sha256"]}, "expanded data-card completion join")
    compatibility = items["compatibility_review"]
    require(compatibility["status"] == "PASS_AUDITED_JSON_COMPATIBILITY_FOR_DESCRIPTIVE_SIX_SOURCE_CPU_SUMMARY" and
            compatibility["issues"] == [] and compatibility["compatible_for_cpu_summary"] is True, "independent compatibility admission")
    _same(compatibility["clips_original4_then_original2"], list(CLIPS), "compatibility source layout")
    require(compatibility["speaker_count"] == 4, "compatibility speaker support")
    for tag, value in PINNED_INPUTS.items():
        if tag != "compatibility_review":
            require(value in compatibility["verified_bindings"], "compatibility current JSON digest coverage")


def make_protocol(*, root=ROOT):
    """Return the bounded CPU protocol in memory; never writes or samples."""
    protocol = {"schema": SCHEMA, "experiment": "E173", "status": STATUS, "output_dir": OUT_REL,
                "inputs": copy.deepcopy(PINNED_INPUTS), "historical_source_bindings": copy.deepcopy(HISTORICAL_SOURCE_BINDINGS),
                "source_hashes": {name: file_binding(name, root=root) for name in SOURCE_RELS},
                "spec": copy.deepcopy(SPEC), "resource_caps": copy.deepcopy(CAPS),
                "scientific_scope": copy.deepcopy(SCIENCE_SCOPE), "model_calls": 0, "gpu_calls": 0,
                "optimizer_updates": 0, "training_authorized": False, "sealed_holdout_read": False,
                "default_changed": False, "formal_main_table_admitted": False}
    return validate_protocol(protocol, root=root)


def validate_protocol(path_or_dict, *, root=ROOT, verify_files=True):
    if isinstance(path_or_dict, dict):
        protocol = copy.deepcopy(path_or_dict)
    else:
        path = Path(path_or_dict)
        path = path if path.is_absolute() else Path(root) / path
        require(path.resolve().is_relative_to(Path(root).resolve()) and not path.is_symlink(), "protocol outside root")
        protocol = read_json(path)
    fields = {"schema", "experiment", "status", "output_dir", "inputs", "historical_source_bindings", "source_hashes",
              "spec", "resource_caps", "scientific_scope", "model_calls", "gpu_calls", "optimizer_updates", "training_authorized",
              "sealed_holdout_read", "default_changed", "formal_main_table_admitted"}
    require(isinstance(protocol, dict) and set(protocol) == fields, "exact CPU-only protocol fields required")
    for key, expected in [("schema", SCHEMA), ("experiment", "E173"), ("status", STATUS), ("output_dir", OUT_REL),
                          ("inputs", PINNED_INPUTS), ("historical_source_bindings", HISTORICAL_SOURCE_BINDINGS),
                          ("spec", SPEC), ("resource_caps", CAPS), ("scientific_scope", SCIENCE_SCOPE)]:
        _same(protocol[key], expected, "frozen CPU protocol field: "+key)
    for key in ["model_calls", "gpu_calls", "optimizer_updates"]:
        require(type(protocol[key]) is int and protocol[key] == 0, "zero integer work counters")
    for key in ["training_authorized", "sealed_holdout_read", "default_changed", "formal_main_table_admitted"]:
        require(protocol[key] is False, "CPU summary cannot grant model/scientific admission")
    sources = protocol["source_hashes"]
    require(isinstance(sources, dict) and set(sources) == set(SOURCE_RELS), "exact new producer/contract source inventory")
    for name, value in sources.items():
        require(isinstance(value, dict) and set(value) == {"path", "bytes", "sha256"} and value["path"] == name and
                type(value["bytes"]) is int and value["bytes"] > 0 and isinstance(value["sha256"], str) and
                len(value["sha256"]) == 64 and all(c in "0123456789abcdef" for c in value["sha256"]), "source exact triple")
    if verify_files:
        for value in list(PINNED_INPUTS.values()) + list(sources.values()) + HISTORICAL_SOURCE_BINDINGS:
            _same(file_binding(value["path"], root=root), value, "current exact file identity: "+value["path"])
        items = {tag: read_json(safe_path(value["path"], root=root)) for tag, value in PINNED_INPUTS.items()}
        validate_evidence(items)
    return protocol


def load_reports(protocol, *, root=ROOT):
    protocol = validate_protocol(protocol, root=root)
    reports = {experiment: read_json(safe_path(protocol["inputs"][experiment.lower()+"_report"]["path"], root=root))
               for experiment in ("E169", "E172")}
    for experiment in reports:
        value = protocol["inputs"][experiment.lower()+"_report"]
        _same(file_binding(value["path"], root=root), value, "report changed during JSON load")
    return reports
