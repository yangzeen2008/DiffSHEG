"""CPU-only joint quality and boundary diagnostics of completed E172 batch4.

Default validation never samples, loads predictions or publishes a report.
Only --analyze admits the fresh, completed and cleaned-up 9900-NFE runtime.
The four source clips retain their original layout and every derivative is
computed inside one committed source/seed chain before pooling. Formula helpers
are frozen E169/E170 imports; old batch2 shape-dependent routines are not called.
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
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_e9_solver_comparison as frozen
import analyze_e9_solver_quality_first_v2 as old_metrics
import analyze_e9_solver_seams_v1 as old_seams

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "e9_batch4_quality_first_cpu_metrics_v1"
RUNTIME_SCHEMA = "e9_batch4_quality_first_v1"
OUT_REL = "bvh_output/official_diffsheg/e9_batch4_quality_first_v1"
METRICS_REL = OUT_REL+"/metrics_cpu_v1"
COMPLETE = "COMPLETE_BATCH4_QUALITY_FIRST_READONLY_SAMPLING_REQUIRES_SCIENTIFIC_REVIEW"
EXPECTED_CALLS = 9900
MODEL_HASH = old_metrics.MODEL_HASH
SEEDS, STEPS, STAGES = frozen.SEEDS, frozen.STEPS, frozen.STAGES
ORDER = tuple((steps, seed, 0) for steps in STEPS for seed in SEEDS)
SHAPE = (2, 4, 16, 34, 192)
BATCH_SIZE = 4
MAX_EXPORT_BYTES = 32*1024**2
REPORT_NAME = "batch4_quality_first_metrics.json"
PENDING_NAME = "batch4_quality_first_metrics.pending.json"
SEAL_NAME = "batch4_quality_first_metrics_completion.json"
SEAL_PENDING_NAME = "batch4_quality_first_metrics_completion.pending.json"
BOUNDARIES = old_seams.BOUNDARIES
SEAM_SPEC = copy.deepcopy(old_seams.SPEC)
SEAM_SPEC.update(boundary_case_count=240, clips=["1_wayne_0_22_22", "2_scott_0_101_101", "3_solomon_0_57_57", "4_lawrence_0_6_6"])
MetricsError = frozen.MetricsError
require, sha_file, array_sha = frozen.require, frozen.sha_file, frozen.array_sha
regions = frozen.regions
finite_array, safe_ratio = frozen.finite_array, frozen.safe_ratio
dynamic_samples, summarize_dynamics = frozen.dynamic_samples, frozen.summarize_dynamics
two_seed_response = frozen.two_seed_response
stencil_masks, split_jerk = old_seams.stencil_masks, old_seams.split_jerk
jerk_row, pose_edge, face_edge = old_seams.jerk_row, old_seams.pose_edge, old_seams.face_edge
paired_scalars = old_seams.paired_scalars
exact_int, positive_seconds = old_metrics.exact_int, old_metrics.positive_seconds
strict_json, regular_file = old_metrics.strict_json, old_metrics.regular_file


def validate_own_history(value):
    finite_array(value, SHAPE, "batch4 own-history output", dtype="float32")
    require(np.ascontiguousarray(value[:, :, 1:, :20]).tobytes() ==
            np.ascontiguousarray(value[:, :, :-1, 10:30]).tobytes(),
            "bitwise own immediately previous history")


def join_windows(value):
    validate_own_history(value)
    return np.concatenate((value[:, :, 0, :30], value[:, :, 1:, 20:30].reshape(2, 4, 150, 192)), axis=2)


def decode(normalized, bank):
    joined = join_windows(normalized).astype(np.float64)
    stats = {key: finite_array(bank[key], (141 if key.startswith("aa_") else 51,), key).astype(np.float64)
             for key in ("aa_mean", "aa_std", "face_mean", "face_std")}
    require((stats["aa_std"] >= .01-1e-8).all() and (stats["face_std"] > 0).all(), "frozen effective decode standard deviations")
    return joined[..., :141]*stats["aa_std"]+stats["aa_mean"], joined[..., 141:]*stats["face_std"]+stats["face_mean"]


def validate_completion(value):
    require(isinstance(value, dict) and value.get("status") == COMPLETE, "E172 completed runtime status")
    for key, expected in (("field_calls", 9900), ("model_updates", 0), ("optimizer_updates", 0),
                          ("completed_windows", 66), ("completed_chains", 4)):
        exact_int(value.get(key), expected, "complete exact "+key)
    require(value.get("training_authorized") is False and value.get("replay_accepted") is True and
            value.get("state_unchanged") is True, "read-only full50 replay and unchanged-state gate")
    require(value.get("model_hash_before") == MODEL_HASH == value.get("model_hash_after"), "unchanged historical E9 identity")
    positive_seconds(value.get("inclusive_elapsed_seconds"), "inclusive parent900 wall cap", 900)


def load_normalized(path, check=lambda: None):
    path = regular_file(path)
    check()
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        require(len(members) == 2 and {m.filename for m in members} == {"step_50.npy", "step_25.npy"}, "exact normalized archive members")
        require(all(not m.flag_bits & 1 and m.file_size <= np.prod(SHAPE)*4+16384 for m in members), "normalized uncompressed member cap")
    with np.load(path, allow_pickle=False, max_header_size=16384) as archive:
        result = {}
        for key in archive.files:
            check()
            result[key] = finite_array(archive[key], SHAPE, key, dtype="float32")
            validate_own_history(result[key])
            check()
    return result


def timing_report(timing, arrays, completion, check=lambda: None):
    validate_completion(completion)
    require(set(arrays) == {"step_50", "step_25"}, "complete normalized output keys")
    for value in arrays.values():
        check()
        validate_own_history(value)
    require(isinstance(timing, dict) and timing.get("status") == "WORKER_TIMING_DESCRIPTIVE_ONLY", "timing status")
    exact_int(timing.get("actual_field_calls"), EXPECTED_CALLS, "timing exact 9900 calls")
    exact_int(timing.get("model_updates"), 0, "timing zero updates")
    require(timing.get("replay_accepted") is True, "timing archived50 replay gate")
    require(timing.get("timing_scope") == canonical_timing_scope(), "canonical synchronized sampling timing scope")
    rows = timing.get("repetitions")
    require(isinstance(rows, list) and len(rows) == 4 and all(isinstance(r, dict) for r in rows),
            "all4 single-repetition quality chains")
    require(tuple((r.get("steps"), r.get("seed"), r.get("repetition")) for r in rows) == ORDER,
            "quality-first fixed 50-first timing order")
    indexed, total_calls = {}, 0
    for row in rows:
        check()
        steps, seed, repetition = row.get("steps"), row.get("seed"), row.get("repetition")
        require(type(steps) is int and steps in STEPS and type(seed) is int and seed in SEEDS and
                type(repetition) is int and repetition == 0, "fixed timing case and single repetition")
        raw_seconds = row.get("window_seconds")
        require(isinstance(raw_seconds, list) and len(raw_seconds) == 16 and
                all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in raw_seconds),
                "all16 strictly positive measured window timings")
        seconds = np.asarray(raw_seconds, dtype=np.float64)
        calls = row.get("window_field_calls")
        require(isinstance(calls, list) and calls == [steps*4]*16 and all(type(v) is int for v in calls),
                "all16 observed RK4 perwindow calls")
        for field, expected in (("sampling_seconds", seconds.sum()), ("first_window_seconds", seconds[0]),
                                ("later_windows_seconds", seconds[1:].sum())):
            value = row.get(field)
            positive_seconds(value, "positive timing total: "+field)
            require(math.isclose(value, float(expected), rel_tol=1e-9, abs_tol=1e-9),
                    "exact timing total accounting: "+field)
        require(row.get("normalized_sha256") == array_sha(arrays["step_"+str(steps)][SEEDS.index(seed)]),
                "timing row binds its full exported raw chain")
        indexed[(steps, seed)] = row
        total_calls += sum(calls)
    warmups = timing.get("warmups")
    require(isinstance(warmups, list) and len(warmups) == 2 and all(isinstance(r, dict) for r in warmups) and
            [r.get("steps") for r in warmups] == [50, 25], "both warmups in replay-first order")
    for row in warmups:
        check()
        steps = row["steps"]
        exact_int(steps, steps, "integer warmup steps")
        exact_int(row.get("seed"), SEEDS[0], "fixed warmup seed")
        exact_int(row.get("window_index"), 0, "cold warmup window0")
        exact_int(row.get("field_calls"), steps*4, "observed warmup calls")
        positive_seconds(row.get("sampling_seconds"), "positive warmup sampling timing")
        total_calls += row["field_calls"]
    exact_int(total_calls, EXPECTED_CALLS, "formal9600 plus warmup300 exact calls")
    pairs = []
    for seed in SEEDS:
        a, b = indexed[(50, seed)], indexed[(25, seed)]
        row = {"seed": seed, "repetition": 0, "steps_numerator": 25, "steps_denominator": 50}
        for field in ("sampling_seconds", "first_window_seconds", "later_windows_seconds"):
            row[field+"_25_over_50"], row[field+"_50_over_25"] = b[field]/a[field], a[field]/b[field]
        row["window_seconds_25_over_50"] = (np.asarray(b["window_seconds"])/np.asarray(a["window_seconds"])).tolist()
        pairs.append(row)
    aggregates = []
    for steps in STEPS:
        support = [indexed[(steps, seed)] for seed in SEEDS]
        aggregates.append({"steps": steps, "chain_count": 2, "repetitions_per_seed": 1,
                           "sum_sampling_seconds": sum(r["sampling_seconds"] for r in support),
                           "arithmetic_mean_sampling_seconds": float(np.mean([r["sampling_seconds"] for r in support])),
                           "analytic_nfe_per_batched_window": steps*4,
                           "observed_calls_excluding_warmup": steps*4*16*2, "clip_slots_per_batch": 4})
    check()
    return {"scope": canonical_timing_scope(), "reported_worker_scope": timing.get("timing_scope"),
            "end_to_end_latency_claim": False, "warmups_excluded_from_sampling_comparison": warmups,
            "all_repetitions": rows, "paired_25_50_ratios": pairs, "aggregates": aggregates,
            "select_best_repetition": False, "actual_field_calls_including_warmup": total_calls,
            "repeated_timing_consistency_evaluated": False, "steady_state_timing_claim": False,
            "timing_instrumentation_overhead_included": True,
            "interpretation": "one ordered sampling measurement per solver and seed; descriptive only"}



def quality_report(arrays, bank, joint_names, facial_names, clips, budget):
    require(set(arrays) == {"step_50", "step_25"}, "closed-loop output keys")
    pose_groups, face_groups = regions.groups_from_names(joint_names, facial_names)
    gta = finite_array(bank["raw_gt_axis_angle"], (4, 184, 141), "raw GT AA").astype(np.float64)[:, :180]
    gtf = finite_array(bank["raw_gt_face"], (4, 184, 51), "raw GT face").astype(np.float64)[:, :180]
    require(isinstance(clips, list) and len(clips) == 4 and len(set(clips)) == 4 and all(isinstance(c, str) for c in clips), "fixed four distinct clip names")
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
                      for si in range(2) for ci in range(4)]
            scopes += [("clip_pooled_seeds", [(si, ci) for si in range(2)], {"clip": clips[ci]}) for ci in range(4)]
            scopes += [("seed_pooled_clips", [(si, ci) for ci in range(4)], {"seed": SEEDS[si]}) for si in range(2)]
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
            "full_pooled_support_per_condition": {"generated_frame_slots": 1440, "unique_gt_frames": 720,
                "clips": 4, "speakers": 4, "seeds": 2, "arm_pck_denominator": 11520,
                "windows_are_independent_samples": False, "seeds_are_nested_within_source": True,
                "independent_source_count": 4, "population_inference": False},
            "postprocessing": {"release_blend": 0, "angular_speed_limit": 0, "smoothing": 0},
            "stage_boundary_note": "full includes 29->30; later150 omits that edge and every stencil reaching earlier frames"}



def build_seam_report(arrays, bank, joint_names, facial_names, clips, budget=None):
    budget = regions.Budget({"wall_seconds": 60, "rss_bytes": 1024**3}) if budget is None else budget
    started = time.monotonic()
    budget.check()
    require(set(arrays) == {"step_50", "step_25"}, "exact normalized solver keys")
    for value in arrays.values():
        validate_own_history(value)
    archived = frozen.finite_array(bank["archived_e9"], SHAPE, "archived50", dtype="float32")
    require(array_sha(arrays["step_50"]) == array_sha(archived), "full50 exact bitwise archived replay")
    require(len(clips) == 4 and len(set(clips)) == 4, "four distinct open source clips")
    pose_groups, face_groups = regions.groups_from_names(joint_names, facial_names)
    gta = frozen.finite_array(bank["raw_gt_axis_angle"], (4, 184, 141), "raw GT AA").astype(np.float64)[:, :180].reshape(4, 180, 47, 3)
    gtf = frozen.finite_array(bank["raw_gt_face"], (4, 184, 51), "raw GT face").astype(np.float64)[:, :180]
    masks, seam = stencil_masks()
    cases, chains, rankings, dynamic_index = [], [], [], {}
    for steps in STEPS:
        budget.check()
        aa, face = decode(arrays["step_"+str(steps)], bank)
        aa = aa.reshape(2, 4, 180, 47, 3)
        for si, seed in enumerate(SEEDS):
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
                for kind, names in SEAM_SPEC["ranking_groups"].items():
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
    for steps in STEPS:
        for ci, clip in enumerate(clips):
            budget.check()
            pooled = [np.concatenate([dynamic_index[(steps, si, ci)][i] for si in range(2)], axis=0) for i in range(4)]
            row = {"steps": steps, "clip": clip, "seeds": list(SEEDS), "chain_count": 2,
                   "aggregation": "sum squared energies across seeds before RMS; no cross-chain derivative stencil",
                   "pose": {}, "face": {}}
            for kind, groups, pred, gt in (("pose", pose_groups, pooled[0], pooled[1]), ("face", face_groups, pooled[2], pooled[3])):
                for name, ids in groups.items():
                    row[kind][name] = split_jerk(pred[:, ids], gt[:, ids], pooled_seam)
            source_summaries.append(row)
    pooled_summaries = []
    for steps in STEPS:
        scopes = [("seed_pooled_clips", [(si, ci) for ci in range(4)], {"seed": SEEDS[si]}) for si in range(2)]
        scopes += [("pooled", [(si, ci) for si in range(2) for ci in range(4)], {})]
        for scope, keys, identity in scopes:
            budget.check()
            values = [np.concatenate([dynamic_index[(steps, si, ci)][i] for si, ci in keys], axis=0) for i in range(4)]
            row = {"steps": steps, "scope": scope, **identity, "chain_count": len(keys),
                   "source_count": 4, "unique_gt_frames": 720,
                   "aggregation": "within-chain derivatives first; pool squared component energies across nested seeds and sources",
                   "pose": {}, "face": {}}
            for kind, groups, pred, gt in (("pose", pose_groups, values[0], values[1]), ("face", face_groups, values[2], values[3])):
                for name, ids in groups.items():
                    row[kind][name] = split_jerk(pred[:, ids], gt[:, ids], np.tile(seam, len(keys)))
            pooled_summaries.append(row)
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
    paired_pooled = []
    pooled_index = {(row["steps"], row["scope"], row.get("seed")): row for row in pooled_summaries}
    for row in pooled_summaries:
        if row["steps"] != 25:
            continue
        baseline = pooled_index[(50, row["scope"], row.get("seed"))]
        paired = {"scope": row["scope"], **({"seed": row["seed"]} if "seed" in row else {})}
        for kind, groups in (("pose", pose_groups), ("face", face_groups)):
            paired[kind] = {name: {"jerk": {part: paired_scalars(baseline[kind][name]["jerk"][part], row[kind][name]["jerk"][part])
                                            for part in ("all", "seam", "interior")},
                                  "energy": {part: paired_scalars(baseline[kind][name]["energy"][part], row[kind][name]["energy"][part])
                                             for part in ("prediction", "gt", "matched_error")}} for name in groups}
        paired_pooled.append(paired)
    require((len(cases), len(chains), len(source_summaries), len(paired_boundaries), len(paired_chains), len(rankings)) ==
            (240, 16, 8, 120, 8, 48), "complete seam diagnostic support")
    require((len(pooled_summaries), len(paired_pooled)) == (6, 3), "complete nested seam aggregate support")
    budget.check()
    return {"schema": "e9_batch4_seam_diagnostics_cpu_v1", "status": "COMPLETE_CPU_SEAM_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW", "experiment": "E-172", "spec": copy.deepcopy(SEAM_SPEC),
            "boundary_cases": cases, "chain_summaries": chains, "source_clip_summaries": source_summaries,
            "pooled_summaries": pooled_summaries, "paired_pooled_changes": paired_pooled,
            "paired_boundary_changes": paired_boundaries, "paired_chain_changes": paired_chains, "rankings": rankings,
            "pose_groups": pose_groups, "face_groups": face_groups,
            "support": {"boundary_cases": 240, "paired_boundary_cases": 120, "source_clips": 4, "speakers": 4,
                        "seeds": 2, "solver_steps": [50, 25], "chains": 16, "boundaries_per_chain": 15,
                        "stencils_per_chain": {"all": 177, "seam": 45, "interior": 132},
                        "boundaries_are_independent_source_samples": False, "cross_chain_stencils": 0,
                        "pooled_summaries": 6, "paired_pooled_summaries": 3, "seeds_are_nested_within_source": True},
            "full50_archive_replay_accepted": True, "training_authorized": False, "optimizer_updates": 0,
            "model_calls": 0, "cuda_calls": 0, "torch_imported": "torch" in sys.modules,
            "scientific_admission": False, "formal_main_table_admitted": False, "default_changed": False,
            "interpretation": "within-chain seam localization on four already-open training sources; no mechanism, causality, naturalness or population claim",
            "resources": {"analysis_seconds": time.monotonic()-started, "peak_rss_bytes": budget.peak_rss,
                          "control": "shared cooperative60sec/1GiB observations; no OS hard-stop/RSS claim"}}



def publish_report(target, report, budget):
    target = Path(target)
    require(target.name == REPORT_NAME, "fixed new metrics filename")
    pending, seal, seal_pending = [target.with_name(n) for n in (PENDING_NAME, SEAL_NAME, SEAL_PENDING_NAME)]
    require(not any(p.exists() for p in (target, pending, seal, seal_pending)), "metrics publication refuses overwrite")
    budget.check()
    report["resources"].update(shared_cli_seconds_before_serialization=budget.clock()-budget.started,
                               shared_cli_peak_rss_bytes_before_serialization=budget.peak_rss)
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    require(len(encoded) <= MAX_EXPORT_BYTES, "metrics export byte cap")
    budget.check()
    with pending.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    linked = sealed = False
    try:
        budget.check()
        os.link(pending, target)
        linked = True
        budget.check()
        receipt = {"status": "COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW", "schema": SCHEMA,
                   "metrics_path": REPORT_NAME, "metrics_sha256": sha_file(target, budget.check), "bytes": len(encoded),
                   "shared_cli_seconds_after_metrics_publish_before_seal": budget.clock()-budget.started,
                   "shared_cli_peak_rss_bytes": budget.peak_rss,
                   "budget_scope": "validation, source/checkpoint hashes, loads, scoring, identity rechecks, serialization and publication",
                   "resource_control": "60-second/1GiB cooperative observations; no hard OS stop or RSS claim"}
        receipt_bytes = json.dumps(receipt, allow_nan=False, separators=(",", ":")).encode("utf-8")
        require(len(encoded)+len(receipt_bytes) <= MAX_EXPORT_BYTES, "shared metrics/receipt export cap")
        budget.check()
        with seal_pending.open("xb") as stream:
            stream.write(receipt_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        budget.check()
        os.link(seal_pending, seal)
        sealed = True
        budget.check()
        return receipt
    except BaseException:
        # Only remove exclusive publications created here; staged candidates
        # retain diagnostic evidence without a success seal.
        if sealed and seal.exists() and os.path.samefile(seal, seal_pending):
            seal.unlink()
        if linked and target.exists() and os.path.samefile(target, pending):
            target.unlink()
        raise




def canonical_timing_scope():
    import e9_batch4_quality_first_contract_v1 as contract
    return contract.TIMING_SCOPE


def build_metrics(arrays, bank, timing, completion, joint_names, facial_names, clips, budget=None):
    budget = regions.Budget({"wall_seconds": 60, "rss_bytes": 1024**3}) if budget is None else budget
    started = time.monotonic()
    budget.check()
    measured = timing_report(timing, arrays, completion, budget.check)
    archived = finite_array(bank["archived_e9"], SHAPE, "complete originalbatch4 archived50", dtype="float32")
    require(array_sha(arrays["step_50"]) == array_sha(archived), "complete all-seed50 bitwise replay before any quality scoring")
    budget.check()
    quality = quality_report(arrays, bank, joint_names, facial_names, clips, budget)
    require(tuple(len(quality[key]) for key in ("condition_panels", "paired_changes", "gt_identity_controls", "two_seed_responses")) ==
            (90, 45, 12, 30), "complete batch4 nested scientific support")
    boundary = build_seam_report(arrays, bank, joint_names, facial_names, clips, budget)
    budget.check()
    return {"schema": SCHEMA, "runtime_schema": RUNTIME_SCHEMA, "experiment": "E-172",
            "status": "COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW", "quality": quality,
            "seams": boundary, "timing": measured, "scientific_admission": False,
            "formal_main_table_admitted": False, "default_changed": False, "training_authorized": False,
            "optimizer_updates": 0, "model_calls_by_analyzer": 0, "gpu_calls_by_analyzer": 0,
            "scope": "fixed E9; four already-open training clips in originalbatch4; two nested seeds; native RK4 50/25 with own history",
            "interpretation": "descriptive developer evidence; jerk reduction must be considered with activity/pose/fingers/expression/diversity; no naturalness, noninferiority, population or end-to-end latency claim",
            "resources": {"analysis_seconds": time.monotonic()-started, "peak_rss_bytes": budget.peak_rss,
                          "checks": "cooperative shared60-second/1GiB CPU wall/RSS observations; no OS hard-stop claim"}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--analyze", action="store_true", help="CPU score fresh sealed outputs; never inference")
    args = parser.parse_args(argv)
    budget = regions.Budget({"wall_seconds": 60, "rss_bytes": 1024**3})
    budget.check()
    import e9_batch4_quality_first_contract_v1 as contract
    protocol = contract.validate_protocol(args.protocol, root=ROOT, verify_files=True, check=budget.check)
    require(protocol.get("schema") == RUNTIME_SCHEMA and protocol.get("output_dir") == OUT_REL, "fixed new protocol scope")
    if not args.analyze:
        print(json.dumps({"status": "VALIDATED_ONLY_NO_MODEL_OR_METRICS_EXECUTION", "schema": SCHEMA,
                          "framework_imported": "torch" in sys.modules, "gpu_executed": False,
                          "model_calls_by_analyzer": 0, "shared_cli_seconds": budget.clock()-budget.started,
                          "peak_rss_bytes": budget.peak_rss}))
        return 0
    require(protocol.get("execution_ready") is True, "prepared CPU protocol cannot score production runtime")
    import run_e9_batch4_quality_first_v1 as runtime
    run_dir = ROOT/OUT_REL/"runtime"
    require(run_dir.resolve().is_relative_to(ROOT.resolve()), "confined fresh completed runtime")
    metrics_dir = ROOT/METRICS_REL
    require(metrics_dir.resolve().is_relative_to(ROOT.resolve()) and not metrics_dir.exists(), "fresh confined CPU metrics directory required")
    require(not any(parent.is_symlink() for parent in metrics_dir.parents), "CPU metrics ancestor symlink")
    target = metrics_dir/REPORT_NAME
    completion_path = regular_file(run_dir/"runtime_completion.json")
    completion = strict_json(completion_path, budget.check)
    validate_completion(completion)
    completion_sha = sha_file(completion_path, budget.check)
    evidence = runtime.validate_completed_runtime(run_dir, completion, args.protocol, check=budget.check)
    require(evidence["protocol"] == protocol, "strict runtime protocol join")
    arrays, timing = evidence["arrays"], evidence["timing"]
    for value in arrays.values():
        budget.check()
        validate_own_history(value)
    bank, archive = contract.load_bank(protocol, root=ROOT, check=budget.check)
    bank = {**bank, "archived_e9": np.stack([archive["seed"+str(seed)] for seed in SEEDS])}
    backend = protocol["backend_identity_protocol"]
    clips = [row["clip"] for row in protocol["clips"]]
    report = build_metrics(arrays, bank, timing, completion, backend["joint_names"], backend["facial_names"], clips, budget)
    report["bindings"] = {"protocol_sha256": sha_file(args.protocol, budget.check), "completion_sha256": completion_sha,
                          "runtime_artifact_hashes": completion["hashes"], "analyzer_sha256": sha_file(Path(__file__), budget.check)}
    contract.validate_protocol(args.protocol, root=ROOT, verify_files=True, check=budget.check)
    runtime.validate_completed_runtime(run_dir, completion, args.protocol, check=budget.check)
    require(sha_file(completion_path, budget.check) == completion_sha, "completion changed during CPU scoring")
    budget.check()
    metrics_dir.mkdir(exist_ok=False)
    receipt = publish_report(target, report, budget)
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
