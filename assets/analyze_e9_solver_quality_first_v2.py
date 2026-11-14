"""CPU scoring of a sealed E9 quality-first 50/25 closed-loop comparison.

The default command validates its new protocol only. ``--analyze`` requires the
complete 9900-call owned run and immutable receipt graph. It reuses the frozen
quality calculations, but does not use the old three-repeat admission or timing
gate. No model or training-framework imports are made here.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_e9_solver_comparison as frozen

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "e9_solver_quality_first_cpu_metrics_v2"
RUNTIME_SCHEMA = "e9_solver_closed_loop_quality_first_v2"
OUT_REL = "bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2"
COMPLETE = "COMPLETE_QUALITY_FIRST_READONLY_SAMPLING_REQUIRES_SCIENTIFIC_REVIEW"
EXPECTED_CALLS = 9900
MODEL_HASH = "47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5"
SEEDS, STEPS = frozen.SEEDS, frozen.STEPS
ORDER = tuple((steps, seed, 0) for steps in STEPS for seed in SEEDS)
MAX_EXPORT_BYTES = 32*1024**2
MEMBERS = {"normalized_outputs": "normalized_outputs.npz", "timing": "timing.json",
           "worker_report": "worker_report.json", "resources": "resources.json",
           "worker_finished": "worker_finish.json", "supervisor": "supervisor_receipt.json"}
REPORT_NAME = "quality_first_metrics.json"
PENDING_NAME = "quality_first_metrics.pending.json"
SEAL_NAME = "quality_first_metrics_completion.json"
SEAL_PENDING_NAME = "quality_first_metrics_completion.pending.json"
MetricsError = frozen.MetricsError
require, sha_file, array_sha = frozen.require, frozen.sha_file, frozen.array_sha
regions = frozen.regions
load_normalized = frozen.load_normalized


def exact_int(value, expected, label):
    require(type(value) is int and value == expected, label)


def positive_seconds(value, label, maximum=None):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0 and
            (maximum is None or value <= maximum), label)


def validate_completion(completion):
    require(isinstance(completion, dict) and completion.get("status") == COMPLETE,
            "quality-first runtime completion status")
    exact_int(completion.get("field_calls"), EXPECTED_CALLS, "complete exact 9900 calls")
    for key in ("model_updates", "optimizer_updates"):
        exact_int(completion.get(key), 0, "zero "+key)
    require(completion.get("training_authorized") is False and completion.get("replay_accepted") is True and
            completion.get("state_unchanged") is True, "read-only replay and unchanged-state gate")
    require(completion.get("model_hash_before") == MODEL_HASH and completion.get("model_hash_after") == MODEL_HASH,
            "unchanged historical E9 model identity")
    exact_int(completion.get("completed_windows"), 66, "all64 formal plus2 warmup windows")
    exact_int(completion.get("completed_chains"), 4, "all4 complete quality chains")
    positive_seconds(completion.get("inclusive_elapsed_seconds"), "inclusive parent wall cap", 900)


def timing_report(timing, arrays, completion, check=lambda: None):
    validate_completion(completion)
    require(set(arrays) == {"step_50", "step_25"}, "complete normalized output keys")
    for value in arrays.values():
        check()
        frozen.validate_own_history(value)
    require(isinstance(timing, dict) and timing.get("status") == "WORKER_TIMING_DESCRIPTIVE_ONLY", "timing status")
    exact_int(timing.get("actual_field_calls"), EXPECTED_CALLS, "timing exact 9900 calls")
    exact_int(timing.get("model_updates"), 0, "timing zero updates")
    require(timing.get("replay_accepted") is True, "timing archived50 replay gate")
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
                           "observed_calls_excluding_warmup": steps*4*16*2, "clip_slots_per_batch": 2})
    check()
    return {"scope": frozen.TIMING_SCOPE, "reported_worker_scope": timing.get("timing_scope"),
            "end_to_end_latency_claim": False, "warmups_excluded_from_sampling_comparison": warmups,
            "all_repetitions": rows, "paired_25_50_ratios": pairs, "aggregates": aggregates,
            "select_best_repetition": False, "actual_field_calls_including_warmup": total_calls,
            "repeated_timing_consistency_evaluated": False, "steady_state_timing_claim": False,
            "timing_instrumentation_overhead_included": True,
            "interpretation": "one ordered sampling measurement per solver and seed; descriptive only"}


def build_metrics(arrays, bank, timing, completion, joint_names, facial_names, clips, budget=None):
    budget = regions.Budget({"wall_seconds": 60, "rss_bytes": 1024**3}) if budget is None else budget
    started = time.monotonic()
    budget.check()
    measured = timing_report(timing, arrays, completion, budget.check)
    archived = frozen.finite_array(bank["archived_e9"], (2, 2, 16, 34, 192), "archived50 replay", dtype="float32")
    require(array_sha(arrays["step_50"]) == array_sha(archived), "exported50 bitwise replays all archived E9 windows")
    budget.check()
    # This is the unchanged frozen scorer. Only completion/timing admission is new.
    quality = frozen.quality_report(arrays, bank, joint_names, facial_names, clips, budget)
    require(tuple(len(quality[key]) for key in ("condition_panels", "paired_changes", "gt_identity_controls", "two_seed_responses")) ==
            (42, 21, 6, 18), "complete frozen scientific metric support")
    budget.check()
    return {"schema": SCHEMA, "runtime_schema": RUNTIME_SCHEMA,
            "status": "COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW", "experiment": "QUALITY_FIRST_V2",
            "quality": quality, "timing": measured, "scientific_admission": False,
            "formal_main_table_admitted": False, "default_changed": False, "training_authorized": False,
            "optimizer_updates": 0, "model_calls_by_analyzer": 0, "gpu_calls_by_analyzer": 0,
            "scope": "fixed E9; two already-open training clips; two seeds; native RK4 50/25 with own history",
            "interpretation": "descriptive developer evidence; no population noninferiority, naturalness or end-to-end latency claim",
            "resources": {"analysis_seconds": time.monotonic()-started, "peak_rss_bytes": budget.peak_rss,
                          "checks": "cooperative CPU wall/RSS observations"}}


def strict_json(path, check):
    check()
    value = regions.strict_json(Path(path), max_bytes=MAX_EXPORT_BYTES)
    check()
    require(isinstance(value, dict), "JSON object required")
    return value


def regular_file(path):
    path = Path(path)
    require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), "regular file without symlink components")
    require(path.stat().st_size <= MAX_EXPORT_BYTES, "artifact byte cap")
    return path


def validate_resources(resources):
    require(isinstance(resources, dict), "resource snapshot")
    exact_int(resources.get("actual_field_calls"), EXPECTED_CALLS, "resource actual9900 calls")
    require(type(resources.get("raw_export_bytes")) is int and 0 < resources["raw_export_bytes"] <= MAX_EXPORT_BYTES,
            "observed aggregate raw export byte cap")
    for key, maximum in (("peak_cuda_allocated_bytes", 2*1024**3), ("peak_host_rss_bytes", 8*1024**3)):
        require(type(resources.get(key)) is int and 0 <= resources[key] <= maximum, "observed resource cap: "+key)
    positive_seconds(resources.get("inclusive_elapsed_seconds"), "worker inclusive900 wall cap", 900)


def validate_artifact_inventory(run_dir, completion, protocol_path, check=lambda: None):
    check()
    run_dir, protocol_path = Path(run_dir), Path(protocol_path)
    validate_completion(completion)
    require(run_dir.is_dir() and not any(p.is_symlink() for p in (run_dir, *run_dir.parents)), "regular runtime directory")
    markers = ("failure.json", "parent_failure.json", "worker_cleanup_failure.json", "partial_export_failure.json",
               "analysis_failure.json", "stop_requested.json", "partial_outputs.npz", "partial.npz", "partial_manifest.json")
    require(not any((run_dir/name).exists() for name in markers), "failure/partial marker forbids scientific report")
    hashes, inventory = completion.get("hashes"), completion.get("inventory")
    require(isinstance(hashes, dict) and set(hashes) == set(MEMBERS) | {"protocol"}, "exact seven-alias artifact hashes")
    require(isinstance(inventory, dict) and set(inventory) == set(MEMBERS.values()), "exact six-member runtime inventory")
    paths, total_bytes = {}, 0
    for alias, name in MEMBERS.items():
        check()
        path = regular_file(run_dir/name)
        binding = inventory[name]
        require(isinstance(binding, dict) and set(binding) == {"path", "sha256", "bytes"} and binding["path"] == name,
                "runtime inventory path/fields")
        require(type(binding["bytes"]) is int and path.stat().st_size == binding["bytes"], "runtime inventory byte identity")
        actual_sha = sha_file(path, check)
        require(actual_sha == binding["sha256"] == hashes[alias], "runtime inventory/alias SHA: "+name)
        paths[alias] = path
        total_bytes += binding["bytes"]
    require(total_bytes <= MAX_EXPORT_BYTES, "aggregate completed inventory byte cap")
    paths["protocol"] = regular_file(protocol_path)
    require(sha_file(protocol_path, check) == hashes["protocol"] == completion.get("protocol_sha256"), "completion protocol SHA join")
    protocol = strict_json(protocol_path, check)
    require(protocol.get("schema") == RUNTIME_SCHEMA and protocol.get("output_dir") == OUT_REL, "new quality-first protocol scope")
    backend = protocol.get("backend_identity_protocol")
    require(isinstance(backend, dict) and backend.get("historical_identity", {}).get("encoder_state_sha256") == MODEL_HASH,
            "protocol historical E9 identity")
    worker = strict_json(paths["worker_report"], check)
    require(worker.get("status") == "WORKER_COMPLETE_REQUIRES_REVIEW", "worker completed status")
    for key, expected in (("field_calls", EXPECTED_CALLS), ("model_updates", 0), ("optimizer_updates", 0),
                          ("completed_windows", 66), ("completed_chains", 4)):
        exact_int(worker.get(key), expected, "worker complete count: "+key)
    require(worker.get("replay_accepted") is True and worker.get("state_unchanged") is True and
            worker.get("gradients_absent") is True, "worker full replay/unchanged state/absent gradients")
    require(worker.get("model_hash_before") == MODEL_HASH == worker.get("model_hash_after"), "worker unchanged historical E9 identity")
    require(worker.get("optimizer_constructed") is False and worker.get("training_authorized") is False,
            "worker no optimizer/training")
    require(worker.get("protocol_sha256") == hashes["protocol"], "worker protocol SHA join")
    validate_resources(worker.get("resources"))
    validate_resources(strict_json(paths["resources"], check))
    supervisor = strict_json(paths["supervisor"], check)
    require(supervisor.get("status") == "WORKER_COMPLETE_REQUIRES_REVIEW" and supervisor.get("completed") is True and
            supervisor.get("cleanup_verified") is True, "owned supervisor completed/cleanup gate")
    exact_int(supervisor.get("optimizer_updates"), 0, "supervisor zero updates")
    require(supervisor.get("training_authorized") is False, "supervisor read-only gate")
    # Frozen supervisor failures use *_pids; some external stop receipts use
    # the shorter aliases. Missing successful arrays mean empty, never ignore
    # either explicitly populated spelling.
    for field in ("remaining_running_pids", "remaining_zombie_pids", "remaining_running", "remaining_zombie", "cleanup_errors"):
        value = supervisor.get(field, [])
        require(type(value) is list and not value, "supervisor cleanup failure: "+field)
    require(supervisor.get("finish_sha256") == hashes["worker_finished"], "supervisor binds actual worker finish")
    finish = strict_json(paths["worker_finished"], check)
    require(finish.get("status") == "WORKER_COMPLETE_REQUIRES_REVIEW", "actual worker finish status")
    exact_int(finish.get("optimizer_updates"), 0, "worker finish zero updates")
    require(finish.get("training_authorized") is False, "worker finish read-only gate")
    check()
    return paths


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--analyze", action="store_true", help="CPU score sealed outputs; never performs inference")
    args = parser.parse_args(argv)
    budget = regions.Budget({"wall_seconds": 60, "rss_bytes": 1024**3})
    budget.check()
    import run_e9_solver_quality_first_v2 as runtime
    protocol = runtime.validate_protocol(args.protocol, root=ROOT, verify_files=True, check=budget.check)
    budget.check()
    require(protocol.get("schema") == RUNTIME_SCHEMA and protocol.get("output_dir") == OUT_REL, "fixed new protocol scope")
    if not args.analyze:
        print(json.dumps({"status": "VALIDATED_ONLY_NO_MODEL_OR_METRICS_EXECUTION", "schema": SCHEMA,
                          "framework_imported": "torch" in sys.modules, "gpu_executed": False,
                          "model_calls_by_analyzer": 0, "shared_cli_seconds": budget.clock()-budget.started,
                          "peak_rss_bytes": budget.peak_rss}))
        return 0
    require(protocol.get("execution_ready") is True, "prepared CPU protocol cannot score production runtime")
    backend = protocol["backend_identity_protocol"]
    frozen.require_scientific_runtime_ready(backend)
    run_dir = ROOT/OUT_REL/"runtime"
    require(run_dir.resolve().is_relative_to(ROOT.resolve()), "confined completed runtime scope")
    target = run_dir/REPORT_NAME
    require(not target.exists(), "metrics publication refuses overwrite")
    completion_path = regular_file(run_dir/"runtime_completion.json")
    completion = strict_json(completion_path, budget.check)
    paths = validate_artifact_inventory(run_dir, completion, args.protocol, budget.check)
    completion_sha = sha_file(completion_path, budget.check)
    arrays = load_normalized(paths["normalized_outputs"], budget.check)
    timing = strict_json(paths["timing"], budget.check)
    bank = runtime.core.contract_module().load_bank(backend, root=ROOT, check=budget.check)
    clips = [row["clip"] for row in backend["clips"]]
    report = build_metrics(arrays, bank, timing, completion, backend["joint_names"], backend["facial_names"], clips, budget)
    report["experiment"] = protocol.get("experiment", report["experiment"])
    report["bindings"] = {"protocol_sha256": sha_file(args.protocol, budget.check), "completion_sha256": completion_sha,
                          "runtime_artifact_hashes": completion["hashes"], "analyzer_sha256": sha_file(Path(__file__), budget.check)}
    runtime.validate_protocol(args.protocol, root=ROOT, verify_files=True, check=budget.check)
    validate_artifact_inventory(run_dir, completion, args.protocol, budget.check)
    require(sha_file(completion_path, budget.check) == completion_sha, "completion changed during analysis")
    receipt = publish_report(target, report, budget)
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
