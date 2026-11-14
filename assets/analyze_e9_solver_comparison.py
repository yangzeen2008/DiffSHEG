"""E167 joint quality and all-repeat timing on completed read-only samples.

The default command validates the frozen contract only.  ``--execute`` requires
the completed owned worker, its replay gate, immutable output inventory, and all
12 timing repetitions.  This module has no model/training-framework imports.
Array helpers can be used by synthetic tests; they do not establish real runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation
import analyze_official_pair_quality_regions as regions

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "e9_solver_comparison_cpu_metrics_v1"
SEEDS = (144123, 244123)
STEPS = (50, 25)
STAGES = {"full": (0, 180), "first30": (0, 30), "later150": (30, 180)}
EXPECTED_CALLS = 29100
TIMING_SCOPE = ("Synchronized model sampling with precomputed mel/HuBERT; "
                "includes observer-hook overhead, excludes condition preparation, "
                "checkpoint loading, audio preprocessing, D2H and rendering")


class MetricsError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise MetricsError(message)


def sha_file(path, check=lambda: None):
    check()
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            check()
            digest.update(block)
    check()
    return digest.hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    require(value.dtype == np.dtype("float32"), "raw-repeat hash requires float32")
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def finite_array(value, shape, label, *, dtype=None):
    result = np.asarray(value)
    require(result.shape == shape, label + " shape")
    require(result.dtype.kind == "f" and np.isfinite(result).all(), label + " finite floats")
    if dtype is not None:
        require(result.dtype == np.dtype(dtype), label + " dtype")
    return result


def join_windows(normalized):
    """Commit cold 0:30 and subsequent 20:30 without lookahead/prefix duplication."""
    value = np.asarray(normalized)
    require(value.ndim == 5 and value.shape == (2, 2, 16, 34, 192), "normalized chain shape")
    require(value.dtype == np.dtype("float32") and np.isfinite(value).all(), "normalized chain dtype/finite")
    # Each clip/seed stays its own temporal axis.  Never join their boundaries.
    return np.concatenate((value[:, :, 0, :30], value[:, :, 1:, 20:30].reshape(2, 2, 150, 192)), axis=2)


def validate_own_history(value):
    finite_array(value, (2, 2, 16, 34, 192), "closed-loop own history", dtype="float32")
    require(np.ascontiguousarray(value[:, :, 1:, :20]).tobytes() ==
            np.ascontiguousarray(value[:, :, :-1, 10:30]).tobytes(), "bitwise own immediately previous history")


def decode(normalized, bank):
    joined = join_windows(normalized).astype(np.float64)
    stats = {key: finite_array(bank[key], (141 if key.startswith("aa_") else 51,), key)
             .astype(np.float64) for key in ("aa_mean", "aa_std", "face_mean", "face_std")}
    require((stats["aa_std"] >= .01 - 1e-8).all() and (stats["face_std"] > 0).all(), "frozen decode standard deviations")
    # Input bank already contains the original AA clamp.  Never re-clamp face,
    # clip coefficients, or substitute another dataset's statistics.
    aa = joined[..., :141]*stats["aa_std"] + stats["aa_mean"]
    face = joined[..., 141:]*stats["face_std"] + stats["face_mean"]
    return aa, face


def local_relative(reference, prediction):
    a, b = np.broadcast_arrays(np.asarray(reference, dtype=np.float64),
                               np.asarray(prediction, dtype=np.float64))
    return (Rotation.from_rotvec(a.copy().reshape(-1, 3)).inv()*
            Rotation.from_rotvec(b.copy().reshape(-1, 3))).as_rotvec().reshape(a.shape)


def safe_ratio(numerator, denominator):
    return None if abs(denominator) <= 1e-12 else float(numerator/denominator)


def rms(value, *, vector=False):
    value = np.asarray(value, dtype=np.float64)
    require(value.size > 0 and np.isfinite(value).all(), "nonempty finite RMS support")
    return float(np.sqrt(np.square(value).sum(-1).mean() if vector else np.square(value).mean()))


def dynamic_samples(aa, face, gta, gtf, start, end):
    """Differentiate each stage/chain first, then permit pooling its samples."""
    p, g = [np.asarray(x[start:end], dtype=np.float64).reshape(end-start, 47, 3) for x in (aa, gta)]
    pf, gf = [np.asarray(x[start:end], dtype=np.float64) for x in (face, gtf)]
    pv, gv = [np.rad2deg(local_relative(x[:-1], x[1:]))*15 for x in (p, g)]
    pj, gj = [np.diff(x, n=2, axis=0)*15**2 for x in (pv, gv)]
    starts = np.arange(end-start-3)+start
    seam = np.array([any(t < b <= t+3 for b in range(30, 180, 10)) for t in starts])
    require(start % 30 == 0 and (end-start) % 30 == 0, "complete fixed30 amplitude blocks")
    anchors = np.arange(end-start)//30*30
    pa, ga = [np.rad2deg(local_relative(x[anchors], x)) for x in (p, g)]
    return {"p_speed": pv, "g_speed": gv, "p_jerk": pj, "g_jerk": gj,
            "p_amplitude": pa, "g_amplitude": ga, "seam": seam,
            "p_face_speed": np.diff(pf, axis=0)*15, "g_face_speed": np.diff(gf, axis=0)*15,
            "p_face_jerk": np.diff(pf, n=3, axis=0)*15**3,
            "g_face_jerk": np.diff(gf, n=3, axis=0)*15**3,
            "p_face_amplitude": pf-pf[anchors], "g_face_amplitude": gf-gf[anchors]}


def energy_row(p, g, *, vector=False):
    if not p.size:
        return {"sample_count": 0, "prediction_rms": None, "gt_rms": None,
                "ratio_to_gt": None, "matched_error_rms": None}
    a, b = rms(p, vector=vector), rms(g, vector=vector)
    return {"sample_count": int(np.prod(p.shape[:-1]) if vector else p.size),
            "prediction_rms": a, "gt_rms": b, "ratio_to_gt": safe_ratio(a, b),
            "matched_error_rms": rms(p-g, vector=vector)}


def summarize_dynamics(samples, pose_groups, face_groups, budget):
    # Only already differentiated values are concatenated.  No synthetic
    # adjacent step, jerk stencil, or amplitude anchor crosses a chain/stage.
    values = {key: np.concatenate([row[key] for row in samples], axis=0) for key in samples[0]}
    result = {"pose": {}, "face": {}, "cross_chain_stencils": 0,
              "velocity_definition": "principal local SO3 increment components *15; component RMS in deg/s",
              "jerk_definition": "second difference of local increment velocity *15^2; component RMS deg/s^3 proxy, not covariant jerk",
              "amplitude_definition": "principal geodesic displacement norm RMS from each fixed30 block's first frame",
              "face_amplitude_definition": "raw coefficient displacement from each fixed30 block's first frame",
              "seam_stencil_definition": "global t..t+3 with t < b <= t+3 for b=30,40,...170"}
    for group, indices in pose_groups.items():
        budget.check()
        row = {}
        for name in ("speed", "jerk", "amplitude"):
            row[name] = energy_row(values["p_"+name][:, indices], values["g_"+name][:, indices], vector=name == "amplitude")
        for name, mask in (("seam_jerk", values["seam"]), ("interior_jerk", ~values["seam"])):
            row[name] = energy_row(values["p_jerk"][mask][:, indices], values["g_jerk"][mask][:, indices])
        result["pose"][group] = row
    for group, indices in face_groups.items():
        budget.check()
        row = {}
        for name in ("speed", "jerk", "amplitude"):
            row[name] = energy_row(values["p_face_"+name][:, indices], values["g_face_"+name][:, indices])
        for name, mask in (("seam_jerk", values["seam"]), ("interior_jerk", ~values["seam"])):
            row[name] = energy_row(values["p_face_jerk"][mask][:, indices], values["g_face_jerk"][mask][:, indices])
        result["face"][group] = row
    return result


def validate_completion(completion):
    require(completion.get("status") == "COMPLETE_READONLY_SAMPLING_REQUIRES_SCIENTIFIC_REVIEW", "runtime completion status")
    require(completion.get("field_calls") == EXPECTED_CALLS, "complete exact 29100 calls")
    require(completion.get("model_updates") == 0 and completion.get("optimizer_updates") == 0,
            "zero model/optimizer updates")
    require(completion.get("training_authorized") is False and completion.get("replay_accepted") is True,
            "read-only authorization and archived50 replay gate")


def require_scientific_runtime_ready(protocol):
    """Prepared CPU contracts cannot create or score a production completion."""
    require(protocol.get("execution_ready") is True and
            protocol.get("status") == "FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN",
            "CPU prepared protocol cannot score production runtime; frozen target readiness required")
    preflight = protocol.get("target_preflight")
    require(isinstance(preflight, dict) and preflight.get("status") == "FROZEN_TARGET_PREFLIGHT_READY" and
            preflight.get("readonly_inference_authorized") is True, "frozen target preflight/read-only inference gate")


def timing_report(timing, arrays, completion):
    validate_completion(completion)
    require(set(arrays) == {"step_50", "step_25"}, "fixed complete normalized output keys")
    for value in arrays.values():
        validate_own_history(value)
    require(timing.get("status") == "WORKER_TIMING_DESCRIPTIVE_ONLY", "timing status")
    require(timing.get("actual_field_calls") == EXPECTED_CALLS and timing.get("model_updates") == 0 and
            timing.get("replay_accepted") is True, "timing complete/replay/update gate")
    rows = timing.get("repetitions")
    require(isinstance(rows, list) and len(rows) == 12, "all12 timing repetitions")
    order = [(steps, seed, rep) for rep, pair in enumerate(((50, 25), (25, 50), (50, 25)))
             for steps in pair for seed in SEEDS]
    require([(r.get("steps"), r.get("seed"), r.get("repetition")) for r in rows] == order,
            "allrepeat predeclared timing order/replay-first gate")
    seen, indexed, total_calls = set(), {}, 0
    for row in rows:
        steps, seed, repetition = row.get("steps"), row.get("seed"), row.get("repetition")
        key = (steps, seed, repetition)
        require(steps in STEPS and seed in SEEDS and type(repetition) is int and repetition in range(3), "fixed timing case")
        require(key not in seen, "duplicate timing repetition")
        seen.add(key)
        seconds = np.asarray(row.get("window_seconds"), dtype=np.float64)
        require(seconds.shape == (16,) and np.isfinite(seconds).all() and (seconds > 0).all(), "all16 positive measured timings")
        calls = row.get("window_field_calls")
        require(isinstance(calls, list) and calls == [steps*4]*16 and all(type(x) is int for x in calls), "observed perwindow RK4 field calls")
        for field, value in (("sampling_seconds", seconds.sum()), ("first_window_seconds", seconds[0]),
                             ("later_windows_seconds", seconds[1:].sum())):
            actual = row.get(field)
            require(type(actual) in (int, float) and math.isfinite(actual) and
                    math.isclose(actual, float(value), rel_tol=1e-9, abs_tol=1e-9), "timing total accounting: "+field)
        require(row.get("normalized_sha256") == array_sha(arrays["step_"+str(steps)][SEEDS.index(seed)]), "allrepeat raw outputs bitwise match exported repeat0")
        indexed[key] = row
        total_calls += sum(calls)
    require(seen == {(s, seed, rep) for s in STEPS for seed in SEEDS for rep in range(3)}, "fixed complete timing cross product")
    warmups = timing.get("warmups")
    require(isinstance(warmups, list) and len(warmups) == 2, "both warmups retained")
    require([r.get("steps") for r in warmups] == [50, 25], "warmup replay-first order")
    warmup_seen = set()
    for row in warmups:
        steps = row.get("steps")
        require(steps in STEPS and steps not in warmup_seen and row.get("seed") == SEEDS[0] and
                row.get("window_index") == 0 and row.get("field_calls") == steps*4, "fixed warmup accounting")
        value = row.get("sampling_seconds")
        require(type(value) in (int, float) and math.isfinite(value) and value > 0, "positive warmup timing")
        warmup_seen.add(steps)
        total_calls += row["field_calls"]
    require(total_calls == EXPECTED_CALLS, "allrepeat+warmup exact field call sum")
    pairs = []
    for seed in SEEDS:
        for rep in range(3):
            a, b = indexed[(50, seed, rep)], indexed[(25, seed, rep)]
            result = {"seed": seed, "repetition": rep, "steps_numerator": 25, "steps_denominator": 50}
            for field in ("sampling_seconds", "first_window_seconds", "later_windows_seconds"):
                result[field+"_25_over_50"] = b[field]/a[field]
                result[field+"_50_over_25"] = a[field]/b[field]
            result["window_seconds_25_over_50"] = (np.asarray(b["window_seconds"])/np.asarray(a["window_seconds"])).tolist()
            pairs.append(result)
    aggregates = []
    for steps in STEPS:
        support = [indexed[(steps, seed, rep)] for seed in SEEDS for rep in range(3)]
        aggregates.append({"steps": steps, "repetition_count": 6,
                           "sum_sampling_seconds": sum(x["sampling_seconds"] for x in support),
                           "arithmetic_mean_sampling_seconds": float(np.mean([x["sampling_seconds"] for x in support])),
                           "median_sampling_seconds": float(np.median([x["sampling_seconds"] for x in support])),
                           "analytic_nfe_per_batched_window": steps*4,
                           "observed_calls_excluding_warmup": steps*4*16*6,
                           "clip_slots_per_batch": 2})
    return {"scope": TIMING_SCOPE, "reported_worker_scope": timing.get("timing_scope"),
            "end_to_end_latency_claim": False, "warmups_excluded_from_sampling_comparison": warmups,
            "all_repetitions": rows, "paired_25_50_ratios": pairs, "aggregates": aggregates,
            "select_best_repetition": False, "actual_field_calls_including_warmup": total_calls,
            "repeat_outputs_bitwise_equal": True, "timing_instrumentation_overhead_included": True}


def two_seed_response(aa, face, groups, face_groups):
    angles = regions.rotation_angles(aa[0].reshape(-1, 47, 3), aa[1].reshape(-1, 47, 3))
    return {"pose_distance_rms_deg": {name: float(np.rad2deg(np.sqrt(np.square(angles[:, ids]).mean())))
                                     for name, ids in groups.items()},
            "face_distance_rmse": {name: rms((face[0]-face[1])[..., ids]) for name, ids in face_groups.items()},
            "pair_count": 1, "descriptive_only": True, "population_diversity_claim": False}


def quality_report(arrays, bank, joint_names, facial_names, clips, budget):
    require(set(arrays) == {"step_50", "step_25"}, "closed-loop output keys")
    pose_groups, face_groups = regions.groups_from_names(joint_names, facial_names)
    gta = finite_array(bank["raw_gt_axis_angle"], (2, 184, 141), "raw GT AA").astype(np.float64)[:, :180]
    gtf = finite_array(bank["raw_gt_face"], (2, 184, 51), "raw GT face").astype(np.float64)[:, :180]
    require(isinstance(clips, list) and len(clips) == 2 and all(isinstance(c, str) for c in clips), "fixed two clip names")
    panels, responses = [], []
    for steps in STEPS:
        budget.check()
        aa, face = decode(arrays["step_"+str(steps)], bank)
        for stage, (start, end) in STAGES.items():
            cases = {}
            for si, seed in enumerate(SEEDS):
                for ci, clip in enumerate(clips):
                    budget.check()
                    cases[(si, ci)] = (regions.sequence_samples(aa[si, ci], face[si, ci], gta[ci], gtf[ci], start, end),
                                       dynamic_samples(aa[si, ci], face[si, ci], gta[ci], gtf[ci], start, end))
            scopes = [("clip_seed", [(si, ci)], {"clip": clips[ci], "seed": SEEDS[si]})
                      for si in range(2) for ci in range(2)]
            scopes += [("clip_pooled_seeds", [(si, ci) for si in range(2)], {"clip": clips[ci]}) for ci in range(2)]
            scopes += [("pooled", list(cases), {})]
            for scope, keys, identity in scopes:
                sequences, dynamics = [cases[key][0] for key in keys], [cases[key][1] for key in keys]
                panels.append({"steps": steps, "stage": stage, "frame_range": [start, end], "scope": scope,
                               **identity, "clip_seed_chain_count": len(keys), "unique_gt_frames": len(set(ci for _, ci in keys))*(end-start),
                               "statistics": regions.summarize_samples(sequences, pose_groups, face_groups, facial_names, budget),
                               "dynamics": summarize_dynamics(dynamics, pose_groups, face_groups, budget)})
            for ci, clip in enumerate(clips):
                responses.append({"steps": steps, "stage": stage, "scope": "clip", "clip": clip,
                                  **two_seed_response(aa[:, ci, start:end], face[:, ci, start:end], pose_groups, face_groups)})
            responses.append({"steps": steps, "stage": stage, "scope": "pooled",
                              **two_seed_response(aa[:, :, start:end], face[:, :, start:end], pose_groups, face_groups)})
    controls = []
    for stage, (start, end) in STAGES.items():
        for ci, clip in enumerate(clips):
            controls.append({"stage": stage, "clip": clip,
                             "statistics": regions.summarize_samples([regions.sequence_samples(gta[ci], gtf[ci], gta[ci], gtf[ci], start, end)],
                                                                     pose_groups, face_groups, facial_names, budget),
                             "dynamics": summarize_dynamics([dynamic_samples(gta[ci], gtf[ci], gta[ci], gtf[ci], start, end)],
                                                           pose_groups, face_groups, budget)})
    pairs = []
    index = {(r["steps"], r["stage"], r["scope"], r.get("clip"), r.get("seed")): r for r in panels}
    for row in panels:
        if row["steps"] != 25:
            continue
        baseline = index[(50, row["stage"], row["scope"], row.get("clip"), row.get("seed"))]
        outcomes = {}
        for group in pose_groups:
            for metric in ("pck_strict", "pose_rms_deg", "pose_angle_p95_deg", "pose_angle_max_deg",
                           "physical_angle_step_p95_deg", "physical_angle_step_max_deg"):
                a, b = row["statistics"]["pose"][group][metric], baseline["statistics"]["pose"][group][metric]
                outcomes["pose/"+group+"/"+metric] = {"step25": a, "step50": b, "difference": a-b, "ratio_25_over_50": safe_ratio(a, b)}
        for group in face_groups:
            a, b = row["statistics"]["face"][group]["rmse"], baseline["statistics"]["face"][group]["rmse"]
            outcomes["face/"+group+"/rmse"] = {"step25": a, "step50": b, "difference": a-b, "ratio_25_over_50": safe_ratio(a, b)}
        for kind, groups in (("pose", pose_groups), ("face", face_groups)):
            for group in groups:
                for metric in ("speed", "jerk", "amplitude", "seam_jerk", "interior_jerk"):
                    for stat in ("prediction_rms", "matched_error_rms", "ratio_to_gt"):
                        a, b = row["dynamics"][kind][group][metric][stat], baseline["dynamics"][kind][group][metric][stat]
                        outcomes["dynamics/"+kind+"/"+group+"/"+metric+"/"+stat] = {"step25": a, "step50": b,
                            "difference": None if a is None or b is None else a-b,
                            "ratio_25_over_50": None if a is None or b is None else safe_ratio(a, b)}
        pairs.append({"stage": row["stage"], "scope": row["scope"], **{k: row[k] for k in ("clip", "seed") if k in row},
                      "metrics": outcomes, "noninferiority_or_acceptance_gate": False})
    return {"condition_panels": panels, "paired_changes": pairs, "gt_identity_controls": controls,
            "two_seed_responses": responses, "pose_groups": pose_groups, "face_groups": face_groups,
            "full_pooled_support_per_condition": {"generated_frame_slots": 720, "unique_gt_frames": 360,
                "clips": 2, "speakers": 2, "seeds": 2, "arm_pck_denominator": 5760,
                "windows_are_independent_samples": False},
            "postprocessing": {"release_blend": 0, "angular_speed_limit": 0, "smoothing": 0},
            "stage_boundary_note": "full includes 29->30; later150 omits that edge and every stencil reaching earlier frames"}


def build_metrics(arrays, bank, timing, completion, joint_names, facial_names, clips, budget=None):
    budget = regions.Budget({"wall_seconds": 60, "rss_bytes": 1024**3}) if budget is None else budget
    started = time.monotonic()
    # Gate timing and completion before numerical quality work.
    timing_result = timing_report(timing, arrays, completion)
    archived = finite_array(bank["archived_e9"], (2, 2, 16, 34, 192), "archived50 replay", dtype="float32")
    require(array_sha(arrays["step_50"]) == array_sha(archived), "actual exported50 replays archived E9 bytes")
    quality = quality_report(arrays, bank, joint_names, facial_names, clips, budget)
    budget.check()
    return {"schema": SCHEMA, "status": "COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW",
            "experiment": "E-167", "quality": quality, "timing": timing_result,
            "scientific_admission": False, "formal_main_table_admitted": False,
            "default_changed": False, "training_authorized": False, "optimizer_updates": 0,
            "model_calls_by_analyzer": 0, "gpu_calls_by_analyzer": 0,
            "scope": "fixed E9, two already-open training clips; native RK4 50/25 self-history, raw outputs",
            "interpretation": "descriptive developer evidence; no population noninferiority, naturalness or end-to-end latency claim",
            "resources": {"analysis_seconds": time.monotonic()-started, "peak_rss_bytes": budget.peak_rss,
                          "checks": "cooperative CPU wall/RSS observations"}}


def validate_artifact_inventory(run_dir, completion, protocol_path, check=lambda: None):
    """Reject partial/failure/forged status and recheck every completed artifact."""
    run_dir = Path(run_dir)
    check()
    validate_completion(completion)
    require(not any((run_dir/name).exists() for name in ("failure.json", "parent_failure.json", "worker_cleanup_failure.json",
                                                      "partial_export_failure.json", "analysis_failure.json",
                                                      "partial_outputs.npz", "partial.npz")),
            "failure/partial marker forbids scientific report")
    hashes = completion.get("hashes")
    expected = {"normalized_outputs": "normalized_outputs.npz", "timing": "timing.json",
                "worker_report": "worker_report.json", "supervisor_receipt": "supervisor_receipt.json",
                "protocol": Path(protocol_path).name}
    require(isinstance(hashes, dict) and set(hashes) == set(expected), "complete exact artifact inventory")
    paths = {}
    for key, filename in expected.items():
        path = Path(protocol_path) if key == "protocol" else run_dir/filename
        require(path.is_file() and not path.is_symlink(), "missing completed artifact: "+key)
        require(path.stat().st_size <= 32*1024**2, "completed artifact byte cap")
        require(sha_file(path, check) == hashes[key], "completed artifact SHA: "+key)
        paths[key] = path
    inventory = completion.get("inventory")
    expected_members = {"normalized_outputs.npz", "timing.json", "worker_report.json",
                        "worker_finish.json", "supervisor_receipt.json", "heartbeat.json"}
    require(isinstance(inventory, dict) and set(inventory) == expected_members, "complete six-member runtime inventory")
    for name, binding in inventory.items():
        path = run_dir/name
        require(isinstance(binding, dict) and set(binding) == {"path", "sha256", "bytes"} and binding["path"] == name,
                "runtime inventory path/fields")
        require(path.is_file() and not path.is_symlink() and type(binding["bytes"]) is int and
                path.stat().st_size == binding["bytes"] <= 32*1024**2, "runtime inventory byte identity")
        require(sha_file(path, check) == binding["sha256"], "runtime inventory SHA: "+name)
    require(completion.get("protocol_sha256") == hashes["protocol"], "completion protocol SHA join")
    worker = regions.strict_json(paths["worker_report"])
    require(worker.get("status") == "WORKER_COMPLETE_REQUIRES_REVIEW" and worker.get("field_calls") == EXPECTED_CALLS
            and worker.get("replay_accepted") is True, "worker complete replay/call gate")
    require(worker.get("state_unchanged") is True and worker.get("gradients_absent") is True, "worker unchanged state/absent gradients")
    require(worker.get("model_hash_before") == worker.get("model_hash_after") and
            isinstance(worker.get("model_hash_before"), str) and len(worker["model_hash_before"]) == 64, "model identity unchanged")
    require(worker.get("model_updates") == 0 and worker.get("optimizer_updates") == 0 and
            worker.get("optimizer_constructed") is False and worker.get("training_authorized") is False,
            "worker zero updates/no optimizer")
    protocol = regions.strict_json(protocol_path)
    require(worker["model_hash_before"] == protocol["historical_identity"]["encoder_state_sha256"] and
            worker.get("protocol_sha256") == hashes["protocol"], "worker historical model and protocol identity")
    resources = worker.get("resources")
    require(isinstance(resources, dict) and resources.get("actual_field_calls") == EXPECTED_CALLS and
            type(resources.get("raw_export_bytes")) is int and 0 < resources["raw_export_bytes"] <= 32*1024**2,
            "worker observed calls/export cap")
    for key, maximum in (("peak_cuda_allocated_bytes", 2*1024**3), ("peak_host_rss_bytes", 8*1024**3)):
        require(type(resources.get(key)) is int and 0 <= resources[key] <= maximum, "worker observed resource cap: "+key)
    elapsed = resources.get("inclusive_elapsed_seconds")
    require(type(elapsed) in (int, float) and math.isfinite(elapsed) and 0 < elapsed < 900, "worker inclusive wall cap")
    supervisor = regions.strict_json(paths["supervisor_receipt"])
    require(supervisor.get("status") == "WORKER_COMPLETE_REQUIRES_REVIEW" and supervisor.get("completed") is True
            and supervisor.get("cleanup_verified") is True, "owned supervisor complete/cleanup gate")
    require(supervisor.get("optimizer_updates") == 0 and supervisor.get("training_authorized") is False, "supervisor read-only gate")
    finish = run_dir/"worker_finish.json"
    require(finish.is_file() and not finish.is_symlink() and sha_file(finish, check) == supervisor.get("finish_sha256"), "supervisor binds actual worker finish")
    parent_elapsed = completion.get("inclusive_elapsed_seconds")
    require(type(parent_elapsed) in (int, float) and math.isfinite(parent_elapsed) and 0 < parent_elapsed < 900,
            "inclusive parent completion wall cap")
    check()
    return paths


def load_normalized(path, check=lambda: None):
    # Check uncompressed member sizes before NumPy allocation; file-size limits
    # alone do not stop a compressed object with enormous declared arrays.
    check()
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        require(len(members) == 2 and {m.filename for m in members} == {"step_50.npy", "step_25.npy"}, "normalized archive members")
        require(all(not m.flag_bits & 1 and m.file_size <= 2*2*16*34*192*4+65536 for m in members),
                "uncompressed normalized member cap")
    with np.load(path, allow_pickle=False, max_header_size=16384) as archive:
        arrays = {}
        for name in archive.files:
            check()
            arrays[name] = finite_array(archive[name], (2, 2, 16, 34, 192), name, dtype="float32")
            check()
        return arrays


def publish_report(target, report, budget):
    """Retain a staged candidate but remove our own publication on resource stop.

    Link creation is exclusive, and a final budget observation happens after
    both metrics and receipt close.  Checks are cooperative, not OS hard limits.
    """
    target = Path(target)
    pending = target.with_name("quality_metrics.pending.json")
    seal = target.with_name("quality_metrics_completion.json")
    require(not any(p.exists() for p in (target, pending, seal)), "metrics publication refuses overwrite")
    budget.check()
    report["resources"].update(shared_cli_seconds_before_serialization=budget.clock()-budget.started,
                               shared_cli_peak_rss_bytes_before_serialization=budget.peak_rss)
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    require(len(encoded) <= 32*1024**2, "metrics export cap")
    budget.check()
    with pending.open("xb") as stream:
        stream.write(encoded)
    linked, sealed = False, False
    try:
        budget.check()
        # Hard link is an exclusive atomic new name, including on POSIX where
        # rename would otherwise overwrite a concurrently created destination.
        os.link(pending, target)
        linked = True
        budget.check()
        receipt = {"status": "COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW",
                   "metrics_sha256": sha_file(target, budget.check), "bytes": len(encoded),
                   "shared_cli_seconds_after_metrics_publish_before_seal": budget.clock()-budget.started,
                   "shared_cli_peak_rss_bytes": budget.peak_rss,
                   "budget_scope": "CLI validation, all checkpoint/source hashes, loads, scoring, identity rechecks, serialization and publication",
                   "resource_control": "cooperative observations, no hard RSS or OS forced-stop claim"}
        with seal.open("xb") as stream:
            sealed = True
            stream.write(json.dumps(receipt, allow_nan=False, separators=(",", ":")).encode("utf-8"))
        budget.check()
        receipt["shared_cli_seconds_after_seal_observation"] = budget.clock()-budget.started
        return receipt
    except BaseException:
        # Only names exclusively created here may be removed.  The staged
        # candidate remains inspectable and has no successful completion seal.
        if sealed:
            seal.unlink()
        if linked and target.exists() and os.path.samefile(target, pending):
            target.unlink()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--execute", action="store_true", help="CPU score completed runtime artifacts; never samples")
    args = parser.parse_args(argv)
    budget = regions.Budget({"wall_seconds": 60, "rss_bytes": 1024**3})
    budget.check()
    import e9_solver_comparison_contract as contract
    protocol = contract.validate_protocol(args.protocol, check=budget.check)
    budget.check()
    if not args.execute:
        print(json.dumps({"status": "VALIDATED_ONLY_NO_MODEL_OR_METRICS_EXECUTION", "experiment": "E-167",
                          "shared_cli_seconds": budget.clock()-budget.started, "peak_rss_bytes": budget.peak_rss}))
        return 0
    require_scientific_runtime_ready(protocol)
    run_dir = ROOT/protocol["output_dir"]/"runtime"
    require(run_dir.is_dir() and not run_dir.is_symlink() and run_dir.resolve().is_relative_to(ROOT.resolve()), "confined completed run directory")
    target = run_dir/"quality_metrics.json"
    require(not target.exists(), "metrics publication refuses overwrite")
    completion = regions.strict_json(run_dir/"runtime_completion.json")
    paths = validate_artifact_inventory(run_dir, completion, args.protocol, budget.check)
    completion_sha = sha_file(run_dir/"runtime_completion.json", budget.check)
    arrays = load_normalized(paths["normalized_outputs"], budget.check)
    timing = regions.strict_json(paths["timing"])
    bank = contract.load_bank(protocol, check=budget.check)
    clips = [row["clip"] for row in protocol["clips"]]
    report = build_metrics(arrays, bank, timing, completion, protocol["joint_names"], protocol["facial_names"], clips, budget)
    report["bindings"] = {"protocol_sha256": sha_file(args.protocol, budget.check), "completion_sha256": completion_sha,
                          "runtime_artifact_hashes": completion["hashes"], "analyzer_sha256": sha_file(Path(__file__), budget.check)}
    # Close identities again before publishing one exclusive new metrics file.
    contract.validate_protocol(args.protocol, check=budget.check)
    validate_artifact_inventory(run_dir, completion, args.protocol, budget.check)
    require(sha_file(run_dir/"runtime_completion.json", budget.check) == completion_sha, "completion changed during analysis")
    receipt = publish_report(target, report, budget)
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
