"""Bounded, descriptive CPU rescoring of the frozen E149 physical outputs.

The default CLI only validates identities.  Explicit --execute reads the 14
already generated physical arrays; it never runs a model or re-normalizes them.
Region and threshold summaries are post-result diagnostics, not an admission
rule or independent-sample evidence.  The resource checks are cooperative.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "official_pair_quality_regions_cpu_v1"
MODELS = ("official", "e9", "gesture_only")
SEEDS = (144123, 244123)
STAGES = {"full": [0, 180], "first30": [0, 30], "later150": [30, 180]}
INPUTS = ("physical_outputs", "historical_protocol", "historical_metrics",
          "historical_verification", "historical_independent_audit", "historical_completion")
SOURCES = ("assets/analyze_official_pair_quality_regions.py",
           "tests/regression/official_pair_quality_regions_checks.py",
           "datasets/beat_bvh_layout.py", "utils/deployment_contract.py")
OUT_DIR = "bvh_output/official_diffsheg/shared_speaker_quality_regions_cpu_v1"
MAX_CAPS = {"wall_seconds": 30, "rss_bytes": 1024**3, "output_bytes": 4*1024**2}
MAX_INPUT_BYTES = 16*1024**2
MAX_ARRAY_BYTES = 8*1024**2
HEX = re.compile(r"[0-9a-f]{64}\Z")


class ContractError(ValueError):
    pass


class ResourceStop(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def strict_json(path, max_bytes=MAX_INPUT_BYTES):
    require(path.stat().st_size <= max_bytes, "JSON byte cap")

    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key: " + key)
            result[key] = value
        return result

    def integer(value):
        require(len(value.lstrip("-")) <= 20, "oversized JSON integer")
        return int(value)

    def floating(value):
        number = float(value)
        require(math.isfinite(number), "nonfinite JSON number")
        return number

    def constant(value):
        raise ContractError("nonfinite JSON constant: " + value)

    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                          parse_int=integer, parse_float=floating, parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("invalid strict JSON") from exc


def confined_path(relative, *, existing=True):
    require(isinstance(relative, str) and relative and "\\" not in relative,
            "path must be a relative POSIX path")
    path = Path(relative)
    require(not path.is_absolute() and ":" not in relative and
            all(part not in ("", ".", "..") for part in relative.split("/")), "unsafe path")
    target = ROOT / path
    cursor = ROOT
    require(not cursor.is_symlink(), "symlink repository root")
    for part in path.parts:
        cursor = cursor / part
        require(not cursor.is_symlink(), "symlink path component")
    require(target.resolve().is_relative_to(ROOT.resolve()), "path leaves repository")
    if existing:
        require(target.is_file(), "missing regular file: " + relative)
    return target


def peak_rss_bytes():
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        require(bool(psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)),
                "RSS observation failed")
        return int(counters.PeakWorkingSetSize)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value*1024)


class Budget:
    """One sticky, shared wall/RSS budget from validation through publication."""
    def __init__(self, caps=None, *, clock=time.monotonic, rss=peak_rss_bytes):
        self.clock, self.rss = clock, rss
        self.started = clock()
        self.caps = dict(MAX_CAPS if caps is None else caps)
        self.peak_rss = 0
        self.stopped = False

    def check(self):
        if self.stopped:
            raise ResourceStop("sticky resource stop")
        try:
            if self.clock()-self.started >= self.caps["wall_seconds"]:
                raise ResourceStop("shared wall deadline")
            self.peak_rss = max(self.peak_rss, self.rss())
            if self.peak_rss > self.caps["rss_bytes"]:
                raise ResourceStop("cooperative RSS cap")
        except BaseException:
            self.stopped = True
            raise


def file_sha256(path, budget):
    budget.check()
    require(path.is_file() and not path.is_symlink(), "not a regular identity file")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            data = stream.read(1024**2)
            if not data:
                break
            budget.check()
            digest.update(data)
    budget.check()
    return digest.hexdigest()


def literal_names(path, symbol):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    matches = [node.value for node in tree.body if isinstance(node, ast.Assign) and
               any(isinstance(target, ast.Name) and target.id == symbol for target in node.targets)]
    require(len(matches) == 1, "canonical names assignment missing/ambiguous")
    names = ast.literal_eval(matches[0])
    require(isinstance(names, tuple) and all(isinstance(name, str) for name in names), "invalid literal names")
    require(len(set(names)) == len(names), "duplicate names")
    return list(names)


def groups_from_names(joint_names, facial_names):
    arms = {side+bone for side in ("R", "L") for bone in ("Shoulder", "Arm", "Arm1", "Hand")}
    fingers = [i for i, name in enumerate(joint_names)
               if name.startswith(("RHand", "LHand")) and name not in ("RHand", "LHand")]
    pose = {"all": list(range(len(joint_names))),
            "arm": [i for i, name in enumerate(joint_names) if name in arms],
            "finger": fingers,
            "left_finger": [i for i in fingers if joint_names[i].startswith("L")],
            "right_finger": [i for i in fingers if joint_names[i].startswith("R")]}
    mouth = [i for i, name in enumerate(facial_names) if name.startswith(("mouth", "jaw"))]
    face = {"all": list(range(len(facial_names))),
            "upper_face": [i for i in range(len(facial_names)) if i not in mouth],
            "mouth_jaw": mouth,
            "jawOpen": [i for i, name in enumerate(facial_names) if name == "jawOpen"],
            "brow": [i for i, name in enumerate(facial_names) if name.startswith("brow")]}
    require([len(pose[k]) for k in pose] == [47, 8, 36, 18, 18], "canonical pose region sizes")
    require([len(face[k]) for k in face] == [51, 24, 27, 1, 5], "canonical face region sizes")
    return pose, face


def _protocol_path(path):
    path = Path(path)
    if path.is_absolute():
        try:
            relative = path.relative_to(ROOT).as_posix()
        except ValueError as exc:
            raise ContractError("protocol outside repository") from exc
    else:
        relative = path.as_posix()
    return confined_path(relative)


def _validate(path, budget):
    budget.check()
    path = _protocol_path(path)
    digest = file_sha256(path, budget)
    protocol = strict_json(path, 4*1024**2)
    require(isinstance(protocol, dict), "protocol must be an object")
    require(protocol.get("schema") == SCHEMA, "wrong schema")
    require(protocol.get("experiment") == "E-166", "wrong experiment")
    require(protocol.get("status") == "FROZEN_CPU_PREPARED_NOT_EXECUTED", "not a frozen CPU protocol")
    for key in ("accepted", "scientific_passed", "training_authorized"):
        require(protocol.get(key) is False, "forbidden admission/promotion: " + key)
    require(type(protocol.get("optimizer_updates")) is int and protocol["optimizer_updates"] == 0,
            "updates must be integer zero")
    require(type(protocol.get("model_calls")) is int and protocol["model_calls"] == 0,
            "model calls must be integer zero")
    require(protocol.get("read_sealed_holdout") is False, "sealed holdout access forbidden")
    if "automatic_retry" in protocol:
        require(protocol["automatic_retry"] is False, "automatic retry forbidden")
    if "automatic_budget_extension" in protocol:
        require(protocol["automatic_budget_extension"] is False, "budget extension forbidden")
    require(protocol.get("models") == list(MODELS), "all three ordered models required")
    require(protocol.get("seeds") == list(SEEDS) and all(type(x) is int for x in protocol["seeds"]), "seeds mismatch")
    require(protocol.get("stages") == STAGES and all(type(x) is int for a in protocol["stages"].values() for x in a), "stages mismatch")
    require(type(protocol.get("pck_threshold_rad")) in (int, float) and protocol["pck_threshold_rad"] == .5,
            "strict 0.5-radian PCK required")
    require(type(protocol.get("coefficient_diagnostic_tolerance")) in (int, float) and
            protocol["coefficient_diagnostic_tolerance"] == .01, "diagnostic tolerance must remain 0.01")
    caps = protocol.get("resource_caps")
    require(isinstance(caps, dict) and set(caps) == set(MAX_CAPS), "resource caps missing/extra")
    require(all(type(caps[k]) is int and 0 < caps[k] <= MAX_CAPS[k] for k in MAX_CAPS), "expanded/invalid resource cap")
    budget.caps = dict(caps)
    budget.check()
    entries = protocol.get("inputs")
    require(isinstance(entries, dict) and set(entries) == set(INPUTS), "six bound inputs required")
    files, identities = {}, {}
    for name in INPUTS:
        entry = entries[name]
        require(isinstance(entry, dict) and set(entry) == {"path", "sha256", "bytes"}, "input identity schema")
        require(isinstance(entry["sha256"], str) and HEX.fullmatch(entry["sha256"]), "invalid input SHA")
        require(type(entry["bytes"]) is int and 0 < entry["bytes"] <= MAX_INPUT_BYTES, "invalid input bytes")
        target = confined_path(entry["path"])
        require(target.stat().st_size == entry["bytes"], "input byte mismatch: " + name)
        require(file_sha256(target, budget) == entry["sha256"], "input SHA mismatch: " + name)
        files[name], identities[name] = target, dict(entry)
    require(len(set(file.as_posix().casefold() for file in files.values())) == len(files), "colliding input paths")
    source_hashes = protocol.get("source_hashes")
    require(isinstance(source_hashes, dict) and set(source_hashes) == set(SOURCES), "four bound sources required")
    for relative, expected in source_hashes.items():
        require(isinstance(expected, str) and HEX.fullmatch(expected), "invalid source SHA")
        require(file_sha256(confined_path(relative), budget) == expected, "source SHA mismatch: " + relative)
    canonical = literal_names(confined_path("datasets/beat_bvh_layout.py"), "CANONICAL_SPINE_NECK_141_JOINTS")
    facial = literal_names(confined_path("utils/deployment_contract.py"), "FACIAL_CHANNELS")
    require(protocol.get("joint_names") == canonical and protocol.get("facial_names") == facial, "canonical channel order mismatch")
    pose_groups, face_groups = groups_from_names(canonical, facial)
    history = {name: strict_json(files[name]) for name in INPUTS if name != "physical_outputs"}
    require(all(isinstance(value, dict) for value in history.values()), "historical JSON objects required")
    old, metrics, verification, audit, completion = [history[name] for name in INPUTS[1:]]
    require(old.get("experiment") == "E-149" and old.get("status") == "FROZEN_BEFORE_NEW_MODEL_OUTPUTS", "historical E149 frozen scope")
    require(old.get("joint_names") == canonical and old.get("seed_bases") == list(SEEDS), "historical channel/seed mismatch")
    selected = protocol.get("selected_clips")
    require(isinstance(selected, list) and len(selected) == 2 and all(isinstance(row, dict) and
            set(row) == {"clip", "speaker"} and isinstance(row["clip"], str) and type(row["speaker"]) is int for row in selected),
            "two selected clip/speaker rows required")
    sources = old.get("sources")
    require(isinstance(sources, list) and len(sources) == 2 and all(isinstance(row, dict) for row in sources), "historical sources must be two")
    require(selected == [{"clip": row.get("clip"), "speaker": row.get("speaker")} for row in sources], "clip/speaker binding mismatch")
    require(len({row["clip"] for row in selected}) == len({row["speaker"] for row in selected}) == 2, "distinct clip/speaker counts")
    require(all(type(row.get("common_frames")) is int and row["common_frames"] == 180 and
                type(row.get("source_start_frame15")) is int and row["source_start_frame15"] >= 0 for row in sources), "historical physical frame support")
    require(metrics.get("status") == "DESCRIPTIVE_COMPARISON_COMPLETE" and
            metrics.get("physical_outputs_sha256") == identities["physical_outputs"]["sha256"], "historical physical-output SHA chain")
    require(verification.get("status") == "PASS" and verification.get("metrics_sha256") == identities["historical_metrics"]["sha256"] and
            verification.get("same_face_fm_models") is True and verification.get("common_frames_per_clip") == 180 and
            verification.get("clips") == 2 and verification.get("seeds") == 2 and verification.get("models") == 3, "historical verification chain")
    require(audit.get("status") == "PASS" and audit.get("facial_order_matches_official") is True and
            audit.get("protocol_sha256") == identities["historical_protocol"]["sha256"] and
            audit.get("metrics_sha256") == identities["historical_metrics"]["sha256"], "historical independent audit chain")
    require(completion.get("status") == "COMPLETE" and type(completion.get("training_updates")) is int and
            completion["training_updates"] == 0 and completion.get("sealed_or_reserved_outputs_read") is False, "historical completion scope")
    require(isinstance(completion.get("sha256"), dict), "historical completion identity inventory")
    for name in INPUTS[1:-1]:
        require(completion["sha256"].get(files[name].name) == identities[name]["sha256"], "historical completion subset SHA chain")
    require(file_sha256(path, budget) == digest, "protocol changed during validation")
    budget.check()
    return {"protocol": protocol, "protocol_path": path, "protocol_sha256": digest, "files": files,
            "inputs": identities, "pose_groups": pose_groups, "face_groups": face_groups, "sources": sources}


def validate_protocol(path):
    budget = Budget()
    context = _validate(path, budget)
    return {"status": "VALIDATED_NOT_EXECUTED", "protocol_sha256": context["protocol_sha256"],
            "bound_input_count": len(INPUTS), "bound_source_count": len(SOURCES),
            "physical_arrays_loaded": False, "optimizer_updates": 0, "accepted": False,
            "scientific_passed": False, "training_authorized": False}


def expected_keys():
    return {"gt_aa", "gt_face"} | {f"{model}_{seed}_{kind}" for model in MODELS for seed in SEEDS for kind in ("aa", "face")}


def load_physical(path, budget):
    import numpy as np
    keys = expected_keys()
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        require(len(members) == len(keys) and {row.filename for row in members} == {key+".npy" for key in keys}, "NPZ exact 14-key inventory")
        require(all(not row.is_dir() and row.file_size <= MAX_ARRAY_BYTES for row in members) and
                sum(row.file_size for row in members) <= MAX_INPUT_BYTES, "NPZ decompressed byte cap")
    arrays, metadata = {}, {}
    with np.load(path, allow_pickle=False) as bank:
        require(set(bank.files) == keys and len(bank.files) == len(keys), "NPZ duplicate/missing keys")
        for key in sorted(keys):
            budget.check()
            value = bank[key]
            shape = (2, 180, 141 if key.endswith("_aa") else 51)
            dtype = np.dtype("float64" if key.startswith(("gt_", "official_")) else "float32")
            require(value.shape == shape and value.dtype == dtype and value.flags.c_contiguous, "physical array shape/dtype/order: " + key)
            require(bool(np.isfinite(value).all()), "nonfinite physical array: " + key)
            arrays[key] = value
            metadata[key] = {"shape": list(value.shape), "dtype": str(value.dtype), "bytes": value.nbytes,
                             "calculation_dtype": "float64", "c_contiguous": True, "finite": True}
            budget.check()
    for seed in SEEDS:
        require(arrays[f"e9_{seed}_face"].tobytes(order="C") == arrays[f"gesture_only_{seed}_face"].tobytes(order="C"),
                "historical identical-face control changed")
    return arrays, metadata


def rotation_angles(reference, prediction):
    import numpy as np
    from scipy.spatial.transform import Rotation
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    require(a.shape == b.shape and a.shape[-1] == 3 and np.isfinite(a).all() and np.isfinite(b).all(), "finite equal-shape rotvec inputs")
    # magnitude is the principal [0, pi] SO(3) angle, invariant to rotvec wraps.
    relative = Rotation.from_rotvec(a.reshape(-1, 3)).inv()*Rotation.from_rotvec(b.reshape(-1, 3))
    return relative.magnitude().reshape(a.shape[:-1])


def angular_statistics(angles, threshold=.5):
    import numpy as np
    value = np.asarray(angles, dtype=np.float64).reshape(-1)
    require(value.size > 0 and bool(np.isfinite(value).all()) and bool((value >= 0).all()), "nonempty finite nonnegative angles")
    within = int(np.count_nonzero(value < threshold))
    return {"angle_sample_count": int(value.size), "pck_strict": within/value.size,
            "pck_matched_count": within, "pck_unmatched_count": int(value.size)-within,
            "pck_threshold_rad": threshold, "pck_comparison": "strict_less_than",
            "pose_rms_deg": float(np.rad2deg(np.sqrt(np.mean(value*value)))),
            "pose_angle_p95_deg": float(np.rad2deg(np.percentile(value, 95, method="linear"))),
            "pose_angle_max_deg": float(np.rad2deg(np.max(value)))}


def coefficient_statistics(prediction, reference, channel_names, tolerance=.01):
    import numpy as np
    p, g = np.asarray(prediction, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    require(p.shape == g.shape and p.ndim == 2 and p.shape[0] > 0 and p.shape[1] == len(channel_names) > 0 and
            bool(np.isfinite(p).all()) and bool(np.isfinite(g).all()), "finite coefficient shape")
    error = p-g

    def bounds(low, high):
        below, above = int(np.count_nonzero(p < low)), int(np.count_nonzero(p > high))
        return {"lower": low, "upper": high, "boundary_included": True,
                "below_count": below, "above_count": above, "outside_count": below+above,
                "coefficient_count": int(p.size), "outside_fraction": (below+above)/p.size,
                "is_acceptance_gate": False}

    channels = []
    for index, name in enumerate(channel_names):
        e, raw = error[:, index], p[:, index]
        channels.append({"name": name, "frame_count": len(p), "rmse": float(np.sqrt(np.mean(e*e))),
                         "mean_bias": float(np.mean(e)), "raw_min": float(raw.min()), "raw_max": float(raw.max()),
                         "strict_outside_count": int(np.count_nonzero((raw < 0) | (raw > 1))),
                         "diagnostic_outside_count": int(np.count_nonzero((raw < -tolerance) | (raw > 1+tolerance)))})
    biases = np.mean(error, axis=0)
    return {"channel_count": p.shape[1], "frame_slots": p.shape[0], "coefficient_count": int(p.size),
            "rmse": float(np.sqrt(np.mean(error*error))), "mean_bias": float(np.mean(error)),
            "channel_mean_bias_rms": float(np.sqrt(np.mean(biases*biases))),
            "raw_min": float(p.min()), "raw_max": float(p.max()), "gt_raw_min": float(g.min()), "gt_raw_max": float(g.max()),
            "strict_0_1": bounds(0, 1), "existing_diagnostic_tolerance": tolerance,
            "diagnostic_tolerance_range": bounds(-tolerance, 1+tolerance),
            "max_strict_overshoot": float(max(0., -p.min(), p.max()-1)), "per_channel": channels}


def sequence_samples(aa, face, gta, gtf, start, end):
    import numpy as np
    p, g = [np.asarray(value[start:end], dtype=np.float64).reshape(end-start, 47, 3) for value in (aa, gta)]
    return {"error_angles": rotation_angles(g, p), "pred_step_angles": rotation_angles(p[:-1], p[1:]),
            "gt_step_angles": rotation_angles(g[:-1], g[1:]),
            "face": np.asarray(face[start:end], dtype=np.float64), "gt_face": np.asarray(gtf[start:end], dtype=np.float64)}


def summarize_samples(samples, pose_groups, face_groups, facial_names, budget):
    import numpy as np
    require(len(samples) > 0, "no sample sequences")
    # Concatenate already computed within-sequence steps, never trajectories.
    values = {key: np.concatenate([sample[key] for sample in samples], axis=0) for key in samples[0]}
    result = {"sequence_slots": len(samples), "frame_slots": int(values["error_angles"].shape[0]),
              "adjacent_frame_pairs": int(values["pred_step_angles"].shape[0]), "pose": {}, "face": {}}
    for name, indices in pose_groups.items():
        budget.check()
        row = angular_statistics(values["error_angles"][:, indices])
        row.update({"joint_count": len(indices), "frame_slots": result["frame_slots"],
                    "adjacent_frame_pairs": result["adjacent_frame_pairs"],
                    "step_angle_sample_count": result["adjacent_frame_pairs"]*len(indices),
                    "physical_angle_step_unit": "degrees_per_adjacent_frame", "cross_sequence_pairs": 0})
        for prefix, key in (("", "pred_step_angles"), ("gt_", "gt_step_angles")):
            angles = values[key][:, indices].reshape(-1)
            row[prefix+"physical_angle_step_p95_deg"] = float(np.rad2deg(np.percentile(angles, 95, method="linear")))
            row[prefix+"physical_angle_step_max_deg"] = float(np.rad2deg(angles.max()))
        result["pose"][name] = row
    for name, indices in face_groups.items():
        budget.check()
        result["face"][name] = coefficient_statistics(values["face"][:, indices], values["gt_face"][:, indices],
                                                     [facial_names[i] for i in indices])
    budget.check()
    return result


def _support(protocol, sources, stage, case_indices, seeds):
    start, end = protocol["stages"][stage]
    clips = [protocol["selected_clips"][ci]["clip"] for ci in case_indices]
    speakers = [protocol["selected_clips"][ci]["speaker"] for ci in case_indices]
    return {"stage": stage, "local_frame_range_half_open": [start, end], "frames_per_sequence": end-start,
            "adjacent_pairs_per_sequence": end-start-1, "distinct_source_clips": len(set(clips)),
            "distinct_source_speakers": len(set(speakers)), "source_clips": clips, "source_speakers": speakers,
            "seed_values": list(seeds), "seed_count": len(seeds), "unique_gt_frame_count": len(case_indices)*(end-start),
            "gt_reuse_per_source_frame": len(seeds), "independent_sample_count": None,
            "source_frame_ranges_half_open": [{"clip": sources[ci]["clip"],
                "frame_start15": sources[ci]["source_start_frame15"]+start,
                "frame_end15_exclusive": sources[ci]["source_start_frame15"]+end} for ci in case_indices]}


def _compute(context, arrays, metadata, budget):
    import numpy as np
    import scipy
    protocol = context["protocol"]
    pose_groups, face_groups = context["pose_groups"], context["face_groups"]
    names = protocol["facial_names"]
    cache, rows, pooled, clip_pooled, controls = {}, [], [], [], []
    for model in MODELS:
        for seed in SEEDS:
            for ci, source in enumerate(context["sources"]):
                for stage, (start, end) in STAGES.items():
                    budget.check()
                    sample = sequence_samples(arrays[f"{model}_{seed}_aa"][ci], arrays[f"{model}_{seed}_face"][ci],
                                              arrays["gt_aa"][ci], arrays["gt_face"][ci], start, end)
                    cache[model, seed, ci, stage] = sample
                    panel = summarize_samples([sample], pose_groups, face_groups, names, budget)
                    rows.append({"model": model, "seed": seed, "clip": source["clip"], "speaker": source["speaker"],
                                 **_support(protocol, context["sources"], stage, [ci], [seed]), **panel})
        for stage in STAGES:
            budget.check()
            samples = [cache[model, seed, ci, stage] for seed in SEEDS for ci in range(2)]
            pooled.append({"model": model, **_support(protocol, context["sources"], stage, [0, 1], SEEDS),
                           **summarize_samples(samples, pose_groups, face_groups, names, budget)})
            for ci, source in enumerate(context["sources"]):
                samples = [cache[model, seed, ci, stage] for seed in SEEDS]
                clip_pooled.append({"model": model, "clip": source["clip"], "speaker": source["speaker"],
                                    **_support(protocol, context["sources"], stage, [ci], SEEDS),
                                    **summarize_samples(samples, pose_groups, face_groups, names, budget)})
    for ci, source in enumerate(context["sources"]):
        for stage, (start, end) in STAGES.items():
            sample = sequence_samples(arrays["gt_aa"][ci], arrays["gt_face"][ci], arrays["gt_aa"][ci], arrays["gt_face"][ci], start, end)
            panel = summarize_samples([sample], pose_groups, face_groups, names, budget)
            require(all(row["pose_rms_deg"] < 1e-10 and row["pck_strict"] == 1 for row in panel["pose"].values()) and
                    all(row["rmse"] == 0 and row["mean_bias"] == 0 for row in panel["face"].values()), "GT identity control failed")
            controls.append({"clip": source["clip"], "speaker": source["speaker"], "stage": stage,
                             "identity_control_passed": True, **panel})
    budget.check()
    return {"schema": SCHEMA, "experiment": "E-166", "status": "COMPLETED_CPU_REGION_METRICS_DIAGNOSTIC_ONLY",
            "accepted": False, "scientific_passed": False, "training_authorized": False, "optimizer_updates": 0,
            "model_calls": 0, "field_calls": 0, "parameter_vjp_calls": 0, "checkpoint_loads": 0,
            "sealed_or_reserved_outputs_read": False, "gpu_used": False,
            "protocol_sha256": context["protocol_sha256"], "inputs": context["inputs"],
            "source_hashes": protocol["source_hashes"], "physical_array_metadata": metadata,
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
            "groups": {"pose": {name: {"indices": ids, "names": [protocol["joint_names"][i] for i in ids], "joint_count": len(ids)} for name, ids in pose_groups.items()},
                       "face": {name: {"indices": ids, "names": [names[i] for i in ids], "channel_count": len(ids)} for name, ids in face_groups.items()}},
            "definitions": {"pose_angle": "principal SO(3) magnitude of R_gt^-1 R_pred; radians before degree conversion",
                "pck": "count(theta < 0.5 rad)/(frame slots * joints); equality is unmatched",
                "rms": "sqrt(sum(theta^2)/(frame slots * joints)); no division by 3",
                "quantile": "numpy percentile 95, method=linear, pooled raw angle samples",
                "physical_step": "principal SO(3) angle between adjacent frames within each clip/seed/stage; degrees per frame, not angular velocity",
                "stage_edges": "later150 excludes the 29->30 edge; full includes it; no cross-clip or cross-seed edges",
                "face_error": "raw physical coefficients, prediction minus GT; RMSE and signed mean bias; no clipping",
                "upper_face": "complement of names starting mouth or jaw; includes brows, eyes, cheeks and nose",
                "range": "strict raw [0,1] and existing diagnostic [-0.01,1.01]; inclusive boundaries; neither is an acceptance or naturalness gate",
                "pooling": "all four paired clip/seed slots; GT duplicated once per seed to preserve matched support; also two-seed summaries within each source clip",
                "historical_completion": "four bound JSON members cross-checked against its SHA inventory; entire ten-member historical inventory is outside this analyzer's verification scope"},
            "per_clip_seed_stage": rows, "pooled": pooled, "per_clip_pooled": clip_pooled,
            "gt_identity_controls": controls,
            "controls": {"gt_identity_count": len(controls), "same_face_fm_models_bitwise": True,
                         "exact_physical_key_count": len(arrays), "all_models_seeds_clips_stages_present": len(rows) == 36},
            "limits": ["Two already observed development/training source clips and two speakers; frames/windows/seeds are not independent population samples.",
                "Descriptive post-result region/threshold rescoring; no change to E149 directional hypotheses or original decision.",
                "Budgets and model training are unmatched; no formal model superiority, significance, distributional metric, generalization or naturalness claim.",
                "SO(3) PCK can conceal amplitude/temporal defects; interpret together with preserved dynamics, amplitude, expression and tail evidence.",
                "Existing physical arrays only; no new network inference, source-label construction or independent pose/face synchronization test."],
            "resources": {"caps": dict(budget.caps), "supervision": "cooperative wall/RSS checks; no hard RSS, pidfd, process-tree or forced-stop proof",
                          "automatic_retry": False, "automatic_budget_extension": False,
                          "elapsed_seconds_before_export": budget.clock()-budget.started, "peak_rss_bytes_observed": budget.peak_rss}}


def _identities_unchanged(context, budget):
    require(file_sha256(context["protocol_path"], budget) == context["protocol_sha256"], "protocol changed during analysis")
    for name, identity in context["inputs"].items():
        target = confined_path(identity["path"])
        require(target.stat().st_size == identity["bytes"] and file_sha256(target, budget) == identity["sha256"], "input changed during analysis: " + name)
    for relative, expected in context["protocol"]["source_hashes"].items():
        require(file_sha256(confined_path(relative), budget) == expected, "source changed during analysis")


def _output_path(out):
    path = Path(out)
    if path.is_absolute():
        try:
            path = path.relative_to(ROOT)
        except ValueError as exc:
            raise ContractError("output outside repository") from exc
    require(path.parent.as_posix() == OUT_DIR and path.name == "metrics.json", "output must be the new E166 metrics.json")
    target = confined_path(path.as_posix(), existing=False)
    require(target.parent.is_dir(), "new protocol output directory missing")
    require(not target.exists() and not target.with_name(target.name+".partial").exists(), "fresh output required; no overwrite")
    return target


def publish_json(target, report, budget):
    budget.check()
    data = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8")
    if len(data) > budget.caps["output_bytes"]:
        budget.stopped = True
        raise ResourceStop("output byte cap")
    partial = target.with_name(target.name+".partial")
    published = False
    try:
        with partial.open("xb") as stream:
            for start in range(0, len(data), 64*1024):
                budget.check()
                stream.write(data[start:start+64*1024])
            stream.flush()
            os.fsync(stream.fileno())
        budget.check()
        os.link(partial, target)  # exclusive final name, never replace an old result
        published = True
        budget.check()
        partial.unlink()
    except BaseException:
        if published and target.exists() and partial.exists() and os.path.samefile(partial, target):
            target.unlink()
        # An interrupted .partial is not a completed scientific artifact.
        raise
    return {"path": target.relative_to(ROOT).as_posix(), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def analyze_protocol(path, out=None, execute=False):
    if not execute:
        return validate_protocol(path)
    budget = Budget()
    target = _output_path(OUT_DIR+"/metrics.json" if out is None else out)
    context = _validate(path, budget)
    arrays, metadata = load_physical(context["files"]["physical_outputs"], budget)
    report = _compute(context, arrays, metadata, budget)
    _identities_unchanged(context, budget)
    budget.check()
    report["resources"]["elapsed_seconds_before_export"] = budget.clock()-budget.started
    report["resources"]["peak_rss_bytes_observed"] = budget.peak_rss
    receipt = publish_json(target, report, budget)
    return {"status": report["status"], "output": receipt, "optimizer_updates": 0, "accepted": False,
            "scientific_passed": False, "training_authorized": False,
            "elapsed_seconds_including_export": budget.clock()-budget.started,
            "peak_rss_bytes_observed": budget.peak_rss}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out", default=OUT_DIR+"/metrics.json")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = analyze_protocol(args.protocol, args.out, execute=args.execute)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        return 0
    except (ContractError, ResourceStop, OSError, ValueError) as exc:
        print(json.dumps({"status": "RESOURCE_STOP" if isinstance(exc, ResourceStop) else "REJECTED",
                          "reason": str(exc), "accepted": False, "scientific_passed": False,
                          "training_authorized": False, "optimizer_updates": 0}, ensure_ascii=False), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
