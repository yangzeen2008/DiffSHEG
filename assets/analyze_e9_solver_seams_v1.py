"""CPU-only commit-boundary diagnostics of the sealed E169 solver comparison.

Default validation never loads prediction arrays or scores them. ``--analyze``
reads only the fixed, fully sealed development run after SHA checks and writes
one new exclusive report. No model framework, GPU, training, or holdout reads.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_e9_solver_comparison as frozen
import analyze_e9_solver_quality_first_v2 as completed_metrics
import e9_solver_comparison_contract as contract

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "e9_solver_seam_diagnostics_cpu_v1"
OUT_REL = "bvh_output/official_diffsheg/"+SCHEMA
OLD_LOG = "logs/e167_solver_comparison_quality_first_v2_20261011"
OLD_RUN = completed_metrics.OUT_REL+"/runtime"
PROTO_REL = OLD_LOG+"/execution_protocol_v2.json"
NEW_SOURCES = ("assets/analyze_e9_solver_seams_v1.py", "tests/regression/e9_solver_seams_v1_checks.py")
INPUT_PATHS = {
    "quality_first_protocol": PROTO_REL,
    "runtime_completion": OLD_RUN+"/runtime_completion.json",
    **{key: OLD_RUN+"/"+value for key, value in completed_metrics.MEMBERS.items()},
    "quality_metrics": OLD_RUN+"/quality_first_metrics.json",
    "quality_metrics_completion": OLD_RUN+"/quality_first_metrics_completion.json",
    "terminal_manifest": OLD_RUN+"/terminal_manifest.json",
    "independent_review": OLD_LOG+"/independent_review_terminal_v2_verified.json",
    **{key: contract.INPUT_PATHS[key] for key in ("bank", "archived_e9", "aa_mean", "aa_std", "face_mean", "face_std")},
}
CAPS = {"wall_seconds": 60, "rss_bytes": 1024**3, "export_bytes": 16*1024**2}
BOUNDARIES = tuple(range(30, 180, 10))
CLIPS = tuple(row["clip"] for row in contract.CLIPS)
SPEC = {
    "steps": [50, 25], "seeds": list(contract.SEEDS), "clips": list(CLIPS), "stage": "full",
    "committed_frames": 180, "boundaries": list(BOUNDARIES), "boundary_case_count": 120,
    "boundary_edge": "b-1 to b", "jerk_stencil_starts": "b-3,b-2,b-1",
    "jerk_frames_per_stencil": 4, "jerk_stencils_per_boundary": 3,
    "all_stencils_per_chain": 177, "seam_stencils_per_chain": 45, "interior_stencils_per_chain": 132,
    "pose_jerk": "second difference of principal local SO3 increment components *15 *15^2",
    "face_jerk": "third difference of raw face coefficients *15^3",
    "pose_rms": "component RMS for jerk; principal angle norm RMS for boundary edge",
    "groups": {"pose": ["all", "arm", "finger", "left_finger", "right_finger"],
               "face": ["all", "upper_face", "mouth_jaw", "jawOpen", "brow"]},
    "ranking_groups": {"pose": ["arm", "finger"], "face": ["mouth_jaw"]},
    "ranking_metric": "prediction boundary jerk component RMS descending; boundary ascending tie break",
    "ratio_denominator_epsilon": 1e-12,
    "source_clip_summaries": "pool squared energies of the two seeds; retain source clip identity",
    "windows_or_boundaries_are_independent_samples": False,
    "postprocessing": {"release_blend": 0, "angular_speed_limit": 0, "smoothing": 0},
    "mechanism_or_causality_claim": False, "naturalness_claim": False, "formal_main_table_admitted": False,
}
REPORT_NAME = "seam_diagnostics.json"
REPORT_PENDING = "seam_diagnostics.pending.json"
SEAL_NAME = "seam_diagnostics_completion.json"
SEAL_PENDING = "seam_diagnostics_completion.pending.json"
STATUS = "COMPLETE_CPU_SEAM_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW"
MetricsError = frozen.MetricsError
require, sha_file, array_sha = frozen.require, frozen.sha_file, frozen.array_sha
regions = frozen.regions


def fixed_path(relative, root=ROOT, *, existing=True):
    require(isinstance(relative, str) and "\\" not in relative and ":" not in relative and
            all(part not in ("", ".", "..") for part in relative.split("/")), "safe relative POSIX path")
    require(not Path(relative).is_absolute(), "relative path required")
    root, result = Path(root), Path(root)/relative
    require(not root.is_symlink(), "regular root")
    cursor = root
    for part in Path(relative).parts:
        cursor = cursor/part
        require(not cursor.is_symlink(), "symlink path component")
    require(result.resolve().is_relative_to(root.resolve()), "confined path")
    if existing:
        require(result.is_file(), "missing fixed input: "+relative)
    return result


def read_json(path, check=lambda: None):
    check()
    value = regions.strict_json(Path(path), max_bytes=CAPS["export_bytes"])
    check()
    require(isinstance(value, dict), "JSON object required")
    return value


def binding(relative, root=ROOT, check=lambda: None):
    path = fixed_path(relative, root)
    check()
    return {"path": relative, "sha256": sha_file(path, check), "bytes": path.stat().st_size}


def verify_bindings(inputs, root=ROOT, check=lambda: None):
    require(isinstance(inputs, dict) and set(inputs) == set(INPUT_PATHS), "exact18 fixed input bindings")
    for key, relative in INPUT_PATHS.items():
        check()
        value = inputs[key]
        require(isinstance(value, dict) and set(value) == {"path", "sha256", "bytes"} and value["path"] == relative,
                "fixed input binding path/fields: "+key)
        path = fixed_path(relative, root)
        require(type(value["bytes"]) is int and path.stat().st_size == value["bytes"] <= CAPS["export_bytes"],
                "fixed input byte identity/cap: "+key)
        require(isinstance(value["sha256"], str) and sha_file(path, check) == value["sha256"], "fixed input SHA: "+key)


def validate_evidence_graph(inputs, root=ROOT, check=lambda: None):
    """Metadata/identity gates only; callers may decode arrays afterwards."""
    verify_bindings(inputs, root, check)
    import run_e9_solver_quality_first_v2 as old_runtime
    protocol_path = fixed_path(PROTO_REL, root)
    old_protocol = old_runtime.validate_protocol(protocol_path, root=root, verify_files=True, check=check)
    require(old_protocol.get("execution_ready") is True, "sealed E169 target-ready protocol")
    backend = old_protocol["backend_identity_protocol"]
    completion = read_json(fixed_path(INPUT_PATHS["runtime_completion"], root), check)
    completed_metrics.validate_artifact_inventory(Path(root)/OLD_RUN, completion, protocol_path, check)
    for key in ("bank", "archived_e9", "aa_mean", "aa_std", "face_mean", "face_std"):
        require(inputs[key] == backend["inputs"][key], "backend input identity join: "+key)
    metrics_path = fixed_path(INPUT_PATHS["quality_metrics"], root)
    seal = read_json(fixed_path(INPUT_PATHS["quality_metrics_completion"], root), check)
    require(seal.get("status") == "COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW" and
            seal.get("schema") == completed_metrics.SCHEMA and seal.get("metrics_path") == completed_metrics.REPORT_NAME,
            "sealed E169 CPU metrics status/schema/path")
    require(seal.get("metrics_sha256") == inputs["quality_metrics"]["sha256"] and
            type(seal.get("bytes")) is int and seal["bytes"] == inputs["quality_metrics"]["bytes"], "sealed E169 metrics SHA/bytes")
    quality = read_json(metrics_path, check)
    require(quality.get("status") == seal["status"] and quality.get("schema") == completed_metrics.SCHEMA,
            "E169 metrics report complete schema")
    joins = quality.get("bindings", {})
    require(joins.get("protocol_sha256") == inputs["quality_first_protocol"]["sha256"] and
            joins.get("completion_sha256") == inputs["runtime_completion"]["sha256"] and
            joins.get("runtime_artifact_hashes") == completion["hashes"], "metrics E169 completion/protocol/artifact join")
    require(quality.get("model_calls_by_analyzer") == 0 and quality.get("gpu_calls_by_analyzer") == 0 and
            quality.get("optimizer_updates") == 0 and quality.get("training_authorized") is False and
            quality.get("formal_main_table_admitted") is False, "E169 metrics read-only/no-admission gate")
    q = quality.get("quality", {})
    require([len(q.get(key, [])) for key in ("condition_panels", "paired_changes", "gt_identity_controls", "two_seed_responses")] ==
            [42, 21, 6, 18], "E169 complete quality support")
    terminal = read_json(fixed_path(INPUT_PATHS["terminal_manifest"], root), check)
    require(terminal.get("status") == completed_metrics.COMPLETE and terminal.get("completed") is True and
            terminal.get("cleanup_verified") is True and terminal.get("fixture_only") is False,
            "sealed parent terminal completion")
    require(terminal.get("actual_field_calls") == 9900 and terminal.get("completed_windows") == 66 and
            terminal.get("completed_chains") == 4 and terminal.get("protocol_sha256") == inputs["quality_first_protocol"]["sha256"],
            "parent terminal support/protocol join")
    review = read_json(fixed_path(INPUT_PATHS["independent_review"], root), check)
    require(review.get("status") == "PASS_INDEPENDENT_QUALITY_FIRST_RUNTIME" and review.get("fixture_only") is False and
            review.get("torch_imported") is False and review.get("model_calls") == 0 and review.get("cuda_calls") == 0,
            "independent E169 verified runtime gate")
    require(review.get("parent_terminal_sha256") == inputs["terminal_manifest"]["sha256"] and
            review.get("final_completion_sha256") == inputs["runtime_completion"]["sha256"] and
            review.get("protocol_sha256") == inputs["quality_first_protocol"]["sha256"], "independent E169 graph identity join")
    check()
    return old_protocol, completion


def make_protocol(root=ROOT, check=lambda: None):
    inputs = {key: binding(path, root, check) for key, path in INPUT_PATHS.items()}
    old, _ = validate_evidence_graph(inputs, root, check)
    sources = dict(old["source_hashes"])
    sources.update({path: sha_file(fixed_path(path, root), check) for path in NEW_SOURCES})
    return {"schema": SCHEMA, "output_dir": OUT_REL, "status": "FROZEN_CPU_ONLY_SEAM_ANALYSIS",
            "execution_ready": False, "cpu_analysis_authorized": True, "sealed_holdout_read": False,
            "spec": copy.deepcopy(SPEC), "resource_caps": copy.deepcopy(CAPS), "inputs": inputs,
            "source_hashes": sources}


def validate_protocol(path, root=ROOT, verify_files=True, check=lambda: None):
    value = read_json(path, check)
    require(set(value) == {"schema", "output_dir", "status", "execution_ready", "cpu_analysis_authorized",
                          "sealed_holdout_read", "spec", "resource_caps", "inputs", "source_hashes"}, "exact CPU protocol fields")
    require(value["schema"] == SCHEMA and value["output_dir"] == OUT_REL and
            value["status"] == "FROZEN_CPU_ONLY_SEAM_ANALYSIS", "fixed CPU protocol scope/status")
    require(value["execution_ready"] is False and value["cpu_analysis_authorized"] is True and
            value["sealed_holdout_read"] is False, "CPU-only analysis/noholdout gate")
    require(contract.frozen_equal(value["spec"], SPEC), "fixed seam scientific schedule/spec")
    require(contract.frozen_equal(value["resource_caps"], CAPS), "fixed CPU resource caps")
    require(isinstance(value["inputs"], dict) and set(value["inputs"]) == set(INPUT_PATHS), "exact18 input keys")
    for key, expected in INPUT_PATHS.items():
        item = value["inputs"][key]
        require(isinstance(item, dict) and set(item) == {"path", "sha256", "bytes"} and item["path"] == expected,
                "fixed input whitelist: "+key)
    if verify_files:
        old, _ = validate_evidence_graph(value["inputs"], root, check)
        sources = value["source_hashes"]
        require(isinstance(sources, dict) and set(sources) == set(old["source_hashes"]) | set(NEW_SOURCES), "exact frozen source union")
        require({key: sources[key] for key in old["source_hashes"]} == old["source_hashes"], "old E169 sources unchanged")
        for relative, expected in sources.items():
            require(sha_file(fixed_path(relative, root), check) == expected, "frozen CPU source SHA: "+relative)
    check()
    return value


def stencil_masks():
    starts = np.arange(177)
    masks = {b: (starts >= b-3) & (starts < b) for b in BOUNDARIES}
    seam = np.logical_or.reduce(list(masks.values()))
    require(all(mask.sum() == 3 for mask in masks.values()) and seam.sum() == 45 and (~seam).sum() == 132,
            "exact nonoverlapping boundary stencil support")
    return masks, seam


def ratio(a, b):
    require(math.isfinite(a) and math.isfinite(b), "finite ratio operands")
    return None if abs(b) <= SPEC["ratio_denominator_epsilon"] else float(a/b)


def energy(value):
    value = np.asarray(value, dtype=np.float64)
    require(value.size > 0 and np.isfinite(value).all(), "finite nonempty group energy")
    ss = float(np.square(value).sum())
    return {"sum_squares": ss, "component_count": int(value.size), "rms": float(math.sqrt(ss/value.size))}


def jerk_row(prediction, gt, *, interior_rms=None):
    p, g, e = energy(prediction), energy(gt), energy(prediction-gt)
    require(p["component_count"] == g["component_count"] == e["component_count"], "matched jerk component support")
    result = {"stencil_count": int(prediction.shape[0]), "component_count": p["component_count"],
              "prediction_rms": p["rms"], "gt_rms": g["rms"], "matched_error_rms": e["rms"],
              "prediction_sum_squares": p["sum_squares"], "gt_sum_squares": g["sum_squares"],
              "matched_error_sum_squares": e["sum_squares"], "ratio_to_gt": ratio(p["rms"], g["rms"])}
    if interior_rms is not None:
        result["prediction_over_chain_interior_rms"] = ratio(p["rms"], interior_rms)
    return result


def split_jerk(prediction, gt, seam):
    rows = {name: jerk_row(prediction[mask], gt[mask]) for name, mask in
            (("all", np.ones(len(seam), bool)), ("seam", seam), ("interior", ~seam))}
    shares = {}
    for kind in ("prediction", "gt", "matched_error"):
        key = kind+"_sum_squares"
        a, s, i = [rows[name][key] for name in ("all", "seam", "interior")]
        residual = a-s-i
        require(math.isclose(a, s+i, rel_tol=1e-12, abs_tol=1e-9), "seam/interior energy decomposition")
        shares[kind] = {"all_sum_squares": a, "seam_sum_squares": s, "interior_sum_squares": i,
                        "seam_energy_fraction": ratio(s, a), "interior_energy_fraction": ratio(i, a),
                        "decomposition_residual": residual, "decomposition_verified": True}
    return {"jerk": rows, "energy": shares, "seam_stencil_count": int(seam.sum()),
            "interior_stencil_count": int((~seam).sum()), "all_stencil_count": len(seam)}


def pose_edge(prediction, gt, b, ids):
    p = np.rad2deg(frozen.local_relative(prediction[b-1, ids], prediction[b, ids]))
    g = np.rad2deg(frozen.local_relative(gt[b-1, ids], gt[b, ids]))
    p_norm, g_norm = np.linalg.norm(p, axis=-1), np.linalg.norm(g, axis=-1)
    return {"joint_count": len(ids), "prediction_angle_rms_deg": float(np.sqrt(np.square(p_norm).mean())),
            "prediction_angle_max_deg": float(p_norm.max()), "gt_angle_rms_deg": float(np.sqrt(np.square(g_norm).mean())),
            "gt_angle_max_deg": float(g_norm.max())}


def face_edge(prediction, gt, b, ids):
    p, g = prediction[b, ids]-prediction[b-1, ids], gt[b, ids]-gt[b-1, ids]
    return {"channel_count": len(ids), "prediction_delta_rms": energy(p)["rms"], "prediction_delta_max_abs": float(np.abs(p).max()),
            "gt_delta_rms": energy(g)["rms"], "gt_delta_max_abs": float(np.abs(g).max())}


def paired_scalars(a, b):
    """Retain both values, absolute change, and defined 25/50 ratios."""
    result = {}
    for key in a:
        if (key in b and key not in ("stencil_count", "component_count", "joint_count", "channel_count", "decomposition_residual") and
                (a[key] is None or type(a[key]) in (int, float)) and (b[key] is None or type(b[key]) in (int, float))):
            x, y = a[key], b[key]
            result[key] = {"step50": x, "step25": y, "difference": None if x is None or y is None else y-x,
                           "ratio_25_over_50": None if x is None or y is None else ratio(y, x)}
    return result


def build_report(arrays, bank, joint_names, facial_names, clips, budget=None):
    budget = regions.Budget({"wall_seconds": CAPS["wall_seconds"], "rss_bytes": CAPS["rss_bytes"]}) if budget is None else budget
    started = time.monotonic()
    budget.check()
    require(set(arrays) == {"step_50", "step_25"}, "exact normalized solver keys")
    for value in arrays.values():
        frozen.validate_own_history(value)
    archived = frozen.finite_array(bank["archived_e9"], (2, 2, 16, 34, 192), "archived50", dtype="float32")
    require(array_sha(arrays["step_50"]) == array_sha(archived), "full50 exact bitwise archived replay")
    require(list(clips) == list(CLIPS), "fixed already-open source clips")
    pose_groups, face_groups = regions.groups_from_names(joint_names, facial_names)
    gta = frozen.finite_array(bank["raw_gt_axis_angle"], (2, 184, 141), "raw GT AA").astype(np.float64)[:, :180].reshape(2, 180, 47, 3)
    gtf = frozen.finite_array(bank["raw_gt_face"], (2, 184, 51), "raw GT face").astype(np.float64)[:, :180]
    masks, seam = stencil_masks()
    cases, chains, rankings, dynamic_index = [], [], [], {}
    for steps in contract.STEPS:
        budget.check()
        aa, face = frozen.decode(arrays["step_"+str(steps)], bank)
        aa = aa.reshape(2, 2, 180, 47, 3)
        for si, seed in enumerate(contract.SEEDS):
            for ci, clip in enumerate(clips):
                budget.check()
                p, pf, g, gf = aa[si, ci], face[si, ci], gta[ci], gtf[ci]
                pv, gv = [np.rad2deg(frozen.local_relative(x[:-1], x[1:]))*15 for x in (p, g)]
                pj, gj = [np.diff(x, n=2, axis=0)*15**2 for x in (pv, gv)]
                pfj, gfj = [np.diff(x, n=3, axis=0)*15**3 for x in (pf, gf)]
                require(pj.shape == gj.shape == (177, 47, 3) and pfj.shape == gfj.shape == (177, 51), "full180 chain jerk shape")
                dynamic_index[(steps, si, ci)] = (pj, gj, pfj, gfj)
                chain = {"steps": steps, "seed": seed, "clip": clip, "pose": {}, "face": {},
                         "chain_count": 1, "stage": "full", "frame_range": [0, 180]}
                for kind, groups, pred, gt in (("pose", pose_groups, pj, gj), ("face", face_groups, pfj, gfj)):
                    for name, ids in groups.items():
                        chain[kind][name] = split_jerk(pred[:, ids], gt[:, ids], seam)
                chains.append(chain)
                local_cases = []
                for b in BOUNDARIES:
                    budget.check()
                    case = {"steps": steps, "seed": seed, "clip": clip, "boundary_frame": b, "boundary_edge": [b-1, b],
                            "jerk_stencil_starts": [b-3, b-2, b-1], "stencil_frames": [[t, t+1, t+2, t+3] for t in range(b-3, b)],
                            "pose": {}, "face": {}, "stage": "full", "frame_range": [0, 180]}
                    for kind, groups, pred, gt in (("pose", pose_groups, pj, gj), ("face", face_groups, pfj, gfj)):
                        for name, ids in groups.items():
                            case[kind][name] = {"jerk": jerk_row(pred[masks[b]][:, ids], gt[masks[b]][:, ids],
                                interior_rms=chain[kind][name]["jerk"]["interior"]["prediction_rms"]),
                                "edge": pose_edge(p, g, b, ids) if kind == "pose" else face_edge(pf, gf, b, ids)}
                    cases.append(case); local_cases.append(case)
                for kind, names in SPEC["ranking_groups"].items():
                    for name in names:
                        ordered = sorted(local_cases, key=lambda row: (-row[kind][name]["jerk"]["prediction_rms"], row["boundary_frame"]))
                        rankings.append({"steps": steps, "seed": seed, "clip": clip, "kind": kind, "group": name,
                            "metric": "prediction_boundary_jerk_component_rms", "unit": "deg/s^3 proxy" if kind == "pose" else "coefficient/s^3",
                            "maximum": ordered[0][kind][name]["jerk"]["prediction_rms"], "maximum_boundary_frame": ordered[0]["boundary_frame"],
                            "ranked_boundaries": [{"rank": i+1, "boundary_frame": row["boundary_frame"],
                                "prediction_rms": row[kind][name]["jerk"]["prediction_rms"],
                                "gt_rms": row[kind][name]["jerk"]["gt_rms"],
                                "prediction_over_chain_interior_rms": row[kind][name]["jerk"]["prediction_over_chain_interior_rms"]}
                                for i, row in enumerate(ordered)]})
    source_summaries = []
    pooled_seam = np.tile(seam, 2)
    for steps in contract.STEPS:
        for ci, clip in enumerate(clips):
            budget.check()
            pooled = [np.concatenate([dynamic_index[(steps, si, ci)][i] for si in range(2)], axis=0) for i in range(4)]
            row = {"steps": steps, "clip": clip, "seeds": list(contract.SEEDS), "chain_count": 2,
                   "aggregation": "sum squared energies across seeds before RMS; no cross-chain derivative stencil",
                   "pose": {}, "face": {}}
            for kind, groups, pred, gt in (("pose", pose_groups, pooled[0], pooled[1]), ("face", face_groups, pooled[2], pooled[3])):
                for name, ids in groups.items():
                    row[kind][name] = split_jerk(pred[:, ids], gt[:, ids], pooled_seam)
            source_summaries.append(row)
    case_index = {(r["steps"], r["seed"], r["clip"], r["boundary_frame"]): r for r in cases}
    paired_boundaries = []
    for row in cases:
        if row["steps"] != 25:
            continue
        baseline = case_index[(50, row["seed"], row["clip"], row["boundary_frame"])]
        paired = {key: row[key] for key in ("seed", "clip", "boundary_frame")}
        for kind, groups in (("pose", pose_groups), ("face", face_groups)):
            paired[kind] = {name: {field: paired_scalars(baseline[kind][name][field], row[kind][name][field])
                                  for field in ("jerk", "edge")} for name in groups}
        paired_boundaries.append(paired)
    chain_index = {(r["steps"], r["seed"], r["clip"]): r for r in chains}
    paired_chains = []
    for row in chains:
        if row["steps"] != 25:
            continue
        baseline = chain_index[(50, row["seed"], row["clip"])]
        paired = {key: row[key] for key in ("seed", "clip")}
        for kind, groups in (("pose", pose_groups), ("face", face_groups)):
            paired[kind] = {name: {"jerk": {part: paired_scalars(baseline[kind][name]["jerk"][part], row[kind][name]["jerk"][part])
                                            for part in ("all", "seam", "interior")},
                                  "energy": {part: paired_scalars(baseline[kind][name]["energy"][part], row[kind][name]["energy"][part])
                                             for part in ("prediction", "gt", "matched_error")}} for name in groups}
        paired_chains.append(paired)
    require((len(cases), len(chains), len(source_summaries), len(paired_boundaries), len(paired_chains), len(rankings)) ==
            (120, 8, 4, 60, 4, 24), "complete seam diagnostic support")
    budget.check()
    return {"schema": SCHEMA, "status": STATUS, "experiment": "E-170", "spec": copy.deepcopy(SPEC),
            "boundary_cases": cases, "chain_summaries": chains, "source_clip_summaries": source_summaries,
            "paired_boundary_changes": paired_boundaries, "paired_chain_changes": paired_chains, "rankings": rankings,
            "pose_groups": pose_groups, "face_groups": face_groups,
            "support": {"boundary_cases": 120, "paired_boundary_cases": 60, "source_clips": 2, "speakers": 2,
                        "seeds": 2, "solver_steps": [50, 25], "chains": 8, "boundaries_per_chain": 15,
                        "stencils_per_chain": {"all": 177, "seam": 45, "interior": 132},
                        "boundaries_are_independent_source_samples": False, "cross_chain_stencils": 0},
            "full50_archive_replay_accepted": True, "training_authorized": False, "optimizer_updates": 0,
            "model_calls": 0, "cuda_calls": 0, "torch_imported": "torch" in sys.modules,
            "scientific_admission": False, "formal_main_table_admitted": False, "default_changed": False,
            "interpretation": "within-chain seam localization on two already-open training sources; no mechanism, causality, naturalness or population claim",
            "resources": {"analysis_seconds": time.monotonic()-started, "peak_rss_bytes": budget.peak_rss,
                          "control": "shared cooperative60sec/1GiB observations; no OS hard-stop/RSS claim"}}


def publish_report(output, report, budget):
    output = Path(output)
    require(output.is_dir() and not any(p.is_symlink() for p in (output, *output.parents)), "regular new report directory")
    target, pending, seal, seal_pending = [output/name for name in (REPORT_NAME, REPORT_PENDING, SEAL_NAME, SEAL_PENDING)]
    require(not any(path.exists() for path in (target, pending, seal, seal_pending)), "new seam report refuses overwrite")
    budget.check()
    report["resources"]["shared_cli_seconds_before_serialization"] = budget.clock()-budget.started
    report["resources"]["shared_cli_peak_rss_bytes"] = budget.peak_rss
    encoded = json.dumps(report, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    require(len(encoded) <= CAPS["export_bytes"], "seam report encoded export cap")
    budget.check()
    linked = sealed = False
    with pending.open("xb") as stream:
        stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
    try:
        budget.check()
        os.link(pending, target); linked = True
        budget.check()
        receipt = {"schema": SCHEMA, "status": STATUS, "report_path": REPORT_NAME, "report_sha256": sha_file(target, budget.check),
                   "bytes": len(encoded), "shared_cli_seconds_before_seal": budget.clock()-budget.started,
                   "peak_rss_bytes": budget.peak_rss, "cpu_only": True, "model_calls": 0, "cuda_calls": 0,
                   "budget_scope": "all input/source/checkpoint identities, decoding, statistics, rechecks, serialization and publication",
                   "resource_control": "cooperative60sec/1GiB; no hard OS limit claim"}
        payload = json.dumps(receipt, allow_nan=False, separators=(",", ":")).encode("utf-8")
        existing = sum(p.stat().st_size for p in output.iterdir() if p.is_file() and p not in (target, pending))
        require(existing+2*len(encoded)+2*len(payload) <= CAPS["export_bytes"], "all new encoded files share16MiB export cap")
        budget.check()
        with seal_pending.open("xb") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        budget.check()
        os.link(seal_pending, seal); sealed = True
        budget.check()
        return receipt
    except BaseException:
        if sealed and seal.exists() and os.path.samefile(seal, seal_pending):
            seal.unlink()
        if linked and target.exists() and os.path.samefile(target, pending):
            target.unlink()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args(argv)
    budget = regions.Budget({"wall_seconds": CAPS["wall_seconds"], "rss_bytes": CAPS["rss_bytes"]})
    protocol = validate_protocol(args.protocol, check=budget.check)
    if not args.analyze:
        print(json.dumps({"status": "VALIDATED_ONLY_NO_ARRAY_SCORING", "schema": SCHEMA, "model_calls": 0,
                          "cuda_calls": 0, "torch_imported": "torch" in sys.modules,
                          "elapsed_seconds": budget.clock()-budget.started, "peak_rss_bytes": budget.peak_rss}))
        return 0
    output = fixed_path(OUT_REL, existing=False)
    require(not (output/REPORT_NAME).exists(), "new seam report refuses overwrite")
    arrays = completed_metrics.load_normalized(fixed_path(INPUT_PATHS["normalized_outputs"]), budget.check)
    old = read_json(fixed_path(PROTO_REL), budget.check)
    backend = old["backend_identity_protocol"]
    bank = contract.load_bank(backend, check=budget.check)
    completion = read_json(fixed_path(INPUT_PATHS["runtime_completion"]), budget.check)
    timing = read_json(fixed_path(INPUT_PATHS["timing"]), budget.check)
    completed_metrics.timing_report(timing, arrays, completion, budget.check)
    report = build_report(arrays, bank, backend["joint_names"], backend["facial_names"], [r["clip"] for r in backend["clips"]], budget)
    report["bindings"] = {"protocol_sha256": sha_file(args.protocol, budget.check), "inputs": protocol["inputs"],
                          "source_hashes": protocol["source_hashes"], "e169_encoder_state_sha256": completed_metrics.MODEL_HASH}
    require(validate_protocol(args.protocol, check=budget.check) == protocol, "frozen protocol changed during analysis")
    output.mkdir(parents=True, exist_ok=True)
    receipt = publish_report(output, report, budget)
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
