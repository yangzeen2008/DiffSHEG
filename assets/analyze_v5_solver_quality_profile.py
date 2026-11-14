"""E165: bounded CPU analysis of archived E14 local RK4 continuations.

No sampling, checkpoint, model, torch, dataset or holdout is loaded.  Local
rotation increments are compared in their bone-local coordinates; their second
difference is deliberately not called a geometrically covariant jerk.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
OUT_REL = "bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v1"
DEFAULT_PROTOCOL = ROOT / OUT_REL / "protocol.json"
SCHEMA = "diffsheg_solver_quality_profile_cpu_v1"
STEPS = (50, 25, 100)
OFFSETS = (1, 5, 10, 15)
ARTIFACT_ROLES = ("e115_protocol", "e115_run", "paired_outputs", "e114_protocol",
                  "e114_run", "rollouts", "axis_angle_mean", "axis_angle_std")
BASE_REL = "bvh_output/root_motion_validation/principal_v5_temporalA"
CACHE_REL = "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
ARTIFACT_PATHS = {"e115_protocol": BASE_REL + "/solver_steps_brow_v1/protocol.json",
                  "e115_run": BASE_REL + "/solver_steps_brow_v1/run.json",
                  "paired_outputs": BASE_REL + "/solver_steps_brow_v1/paired_outputs.npz",
                  "e114_protocol": BASE_REL + "/causal_brow_state_screen_v1/protocol.json",
                  "e114_run": BASE_REL + "/causal_brow_state_screen_v1/run.json",
                  "rollouts": BASE_REL + "/causal_brow_state_screen_v1/rollouts.npz",
                  "axis_angle_mean": CACHE_REL + "/axis_angle_mean.npy",
                  "axis_angle_std": CACHE_REL + "/axis_angle_std.npy"}
OUTPUTS = ("summary.json", "profile.csv", "paired_changes.csv", "completion.json")
CHECKPOINT_SHA = "236b6653b3dbc3576190407c4e274f61d98218b54c3eb65929b0d6abf2f54d7b"
MODEL_SHA = "9f3e063c11fc01cfe81968b5a25f374a3588b2061aacdac80258bfef41b910f9"
JOINT_NAMES = ("Spine", "Neck", "Neck1", "RShoulder", "RArm", "RArm1", "RHand",
               "RHandM1", "RHandM2", "RHandM3", "RHandR", "RHandR1", "RHandR2", "RHandR3",
               "RHandP", "RHandP1", "RHandP2", "RHandP3", "RHandI", "RHandI1", "RHandI2", "RHandI3",
               "RHandT1", "RHandT2", "RHandT3", "LShoulder", "LArm", "LArm1", "LHand",
               "LHandM1", "LHandM2", "LHandM3", "LHandR", "LHandR1", "LHandR2", "LHandR3",
               "LHandP", "LHandP1", "LHandP2", "LHandP3", "LHandI", "LHandI1", "LHandI2", "LHandI3",
               "LHandT1", "LHandT2", "LHandT3")
FACE_NAMES = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
              "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
              "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
              "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
              "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
              "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
              "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
              "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
              "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
              "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight")


class AuditFailure(RuntimeError):
    pass


class ResourceStop(AuditFailure):
    pass


def require(condition, message):
    if not condition:
        raise AuditFailure(message)


def digest(path, check=lambda: None):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            check()
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def exclusive_json(path, value, compact=False):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=None if compact else 2,
                  separators=(",", ":") if compact else None)
        stream.write("\n")


def confined(root, relative):
    require(isinstance(relative, str) and not Path(relative).is_absolute(), "relative input path required")
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), "input escapes repository")
    require(path.is_file() and not (root / relative).is_symlink(), "missing or symbolic input")
    return path


def no_model_imports():
    forbidden = [name for name in sys.modules if name.split(".")[0] in
                 {"torch", "models", "datasets", "trainers", "tensorflow"}]
    require(not forbidden, "model/framework import forbidden: " + ",".join(forbidden[:4]))


def peak_rss_bytes():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        api = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        api.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        require(api(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb), "RSS observation failed")
        return int(counters.PeakWorkingSetSize)
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == "darwin" else 1024)


def validate_protocol(p, root=ROOT, check=lambda: None):
    require(p.get("schema") == SCHEMA and p.get("experiment") == "E165", "protocol identity")
    require(p.get("diagnostic_only") is True and p.get("training_authorized") is False
            and p.get("read_sealed_holdout") is False, "scope declarations")
    require(tuple(p.get("steps_order", ())) == STEPS and tuple(p.get("offsets", ())) == OFFSETS,
            "condition order")
    require(p.get("sampling_hz") == 15 and p.get("ratio_denominator_epsilon") == 1e-12,
            "fixed physical units and ratio threshold")
    require(p.get("output_dir") == OUT_REL, "new output directory only")
    limits = p.get("limits", {})
    require(limits.get("wall_seconds") == 30 and limits.get("rss_bytes") == 2 << 30
            and limits.get("export_bytes") == 16 << 20 and limits.get("model_calls") == 0
            and limits.get("parameter_updates") == 0, "fixed CPU limits")
    bindings = p.get("input_hashes", {})
    require(isinstance(bindings, dict) and len(bindings) >= len(ARTIFACT_ROLES), "input bindings")
    artifacts = p.get("artifacts", {})
    require(set(ARTIFACT_ROLES).issubset(artifacts), "artifact roles")
    require({key: artifacts[key] for key in ARTIFACT_ROLES} == ARTIFACT_PATHS, "fixed historical input locations")
    allowed_inputs = set(ARTIFACT_PATHS.values()) | {
        BASE_REL + "/solver_steps_brow_v1/" + name for name in ("summary.json", "verification.json", "completion.json")}
    allowed_inputs.update(BASE_REL + "/causal_brow_state_screen_v1/" + name for name in ("verification.json", "completion.json"))
    allowed_inputs.update(("datasets/beat_bvh_layout.py", "assets/analyze_full_validation_transitions.py", "utils/deployment_contract.py"))
    require(set(bindings).issubset(allowed_inputs), "unexpected input/checkpoint/holdout forbidden")
    for role in ARTIFACT_ROLES:
        require(artifacts[role] in bindings, "unbound artifact: " + role)
    observed = {}
    for category in ("input_hashes", "source_hashes"):
        group = p.get(category, {})
        require(isinstance(group, dict) and bool(group), "empty " + category)
        for relative, expected in group.items():
            require(isinstance(expected, str) and len(expected) == 64, "SHA format")
            actual = digest(confined(root, relative), check)
            require(actual == expected, "SHA mismatch: " + relative)
            observed[relative] = actual
    require("assets/analyze_v5_solver_quality_profile.py" in p["source_hashes"]
            and "tests/regression/solver_quality_profile_checks.py" in p["source_hashes"],
            "new analysis and test sources must be bound")
    require(set(p["source_hashes"]) == {"assets/analyze_v5_solver_quality_profile.py",
                                       "tests/regression/solver_quality_profile_checks.py"}, "only two new sources")
    names = p.get("joint_names", [])
    face = p.get("face_names", [])
    require(len(names) == len(set(names)) == 47 and len(face) == len(set(face)) == 51,
            "joint/face name layout")
    require(tuple(names) == JOINT_NAMES and tuple(face) == FACE_NAMES, "exact canonical/face layout order")
    arm = [i for i, name in enumerate(names) if name in
           {"RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand"}]
    left = [i for i, name in enumerate(names) if name.startswith("LHand") and name != "LHand"]
    right = [i for i, name in enumerate(names) if name.startswith("RHand") and name != "RHand"]
    require(len(arm) == 8 and len(left) == len(right) == 18, "canonical group sizes")
    joint_groups = {"all47": list(range(47)), "arm8": arm, "left_fingers18": left,
                    "right_fingers18": right, "fingers36": sorted(left + right)}
    if "joint_groups" in p:
        require(p["joint_groups"] == joint_groups, "joint groups contradict names")
    expected_face = {"all": list(range(51)),
                     "brow": [i for i, name in enumerate(face) if name.startswith("brow")],
                     "mouth_jaw": [i for i, name in enumerate(face) if name.startswith(("mouth", "jaw"))],
                     "jaw_open": [i for i, name in enumerate(face) if name == "jawOpen"],
                     "upper_face": [i for i, name in enumerate(face) if not name.startswith(("mouth", "jaw"))]}
    require(p.get("face_groups") == expected_face and len(expected_face["brow"]) == 5
            and expected_face["jaw_open"] == [24], "face groups contradict names")
    identity = p.get("checkpoint_identity", {})
    require(identity.get("epoch") == 14 and identity.get("condition") == "low_lr"
            and identity.get("sha256") == CHECKPOINT_SHA and identity.get("model_sha256") == MODEL_SHA,
            "E14 low_lr identity required")
    require(isinstance(p.get("historical_source_drift"), (dict, list)), "explicit historical drift record required")
    no_model_imports()
    return {"observed_hashes": observed, "joint_groups": joint_groups, "face_groups": expected_face}


def rms(x, vectors=False):
    x = np.asarray(x, dtype=np.float64)
    require(x.size > 0 and np.isfinite(x).all(), "nonfinite/empty metric input")
    square = np.square(x)
    if vectors:
        require(x.shape[-1] == 3, "SO3 vector dimension")
        square = square.sum(axis=-1)
    result = float(np.sqrt(square.mean()))
    require(np.isfinite(result), "nonfinite RMS")
    return result


def safe_ratio(numerator, denominator, epsilon=1e-12):
    require(np.isfinite(numerator) and np.isfinite(denominator) and denominator >= 0,
            "nonfinite ratio input")
    if denominator <= epsilon:
        return None
    result = float(numerator / denominator)
    require(np.isfinite(result), "nonfinite ratio result")
    return result


def relative_log(a, b):
    require(a.shape == b.shape and a.shape[-1] == 4, "quaternion shape")
    result = (Rotation.from_quat(a.reshape(-1, 4)).inv()
              * Rotation.from_quat(b.reshape(-1, 4))).as_rotvec()
    return result.reshape(a.shape[:-1] + (3,))


def rotation_features(rotvec, hz=15):
    """Return endpoint-aligned local features; last two axes are time,joint."""
    require(rotvec.shape[-3] == 34 and rotvec.shape[-1] == 3, "34-frame rotation shape")
    quat = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_quat().reshape(rotvec.shape[:-1] + (4,))
    increments = relative_log(quat[..., :-1, :, :], quat[..., 1:, :, :])
    # increments[i] ends at frame i+1; diff(increments,2)[i] ends at i+3.
    velocity = increments[..., 19:29, :, :] * hz
    jerk = np.diff(increments, n=2, axis=-3)[..., 17:27, :, :] * hz ** 3
    first = np.broadcast_to(quat[..., 20:21, :, :], quat[..., 20:30, :, :].shape)
    amplitude = relative_log(first, quat[..., 20:30, :, :])
    return {"quaternion": quat, "velocity": velocity, "jerk": jerk, "amplitude": amplitude}


def face_features(face, hz=15):
    require(face.shape[-2] == 34, "34-frame face shape")
    commit = face[..., 20:30, :]
    return {"position": commit,
            "velocity": np.diff(face, axis=-2)[..., 19:29, :] * hz,
            "jerk": np.diff(face, n=3, axis=-2)[..., 17:27, :] * hz ** 3,
            "amplitude": commit - commit.mean(axis=-2, keepdims=True)}


def feature_metrics(pred, truth, indices, windows, vectors, position, delta, epsilon):
    """Pooling uses sum of squares/count, never averages window RMS values."""
    def select(array, temporal=slice(None)):
        value = array[windows, temporal]
        return value[..., indices, :] if vectors else value[..., indices]
    out = {"pose_rmse_rad" if vectors else "position_rmse": rms(select(position), vectors),
           "delta_vs_50_pose_rms_rad" if vectors else "delta_vs_50_position_rmse": rms(select(delta), vectors)}
    if vectors:
        out["pose_rmse_deg"] = float(np.rad2deg(out["pose_rmse_rad"]))
    for key, segment in (("velocity", slice(None)), ("jerk", slice(None)),
                         ("jerk_seam", slice(0, 3)), ("jerk_interior", slice(3, 10)),
                         ("amplitude", slice(None))):
        feature = key.split("_")[0]
        x, y = select(pred[feature], segment), select(truth[feature], segment)
        xp, yp = rms(x, vectors), rms(y, vectors)
        out[key + "_pred_rms"] = xp
        out[key + "_gt_rms"] = yp
        out[key + "_ratio_to_gt"] = safe_ratio(xp, yp, epsilon)
        # Rotation amplitude is reported as geodesic magnitude from the first
        # commit pose, rather than coordinate-subtracting two relative poses.
        if feature != "amplitude" or not vectors:
            out[key + "_matched_error_rms"] = rms(x - y, vectors)
    return out


def paired_change(candidate, baseline, epsilon):
    result = {}
    for name, value in candidate.items():
        reference = baseline[name]
        result[name] = {"candidate": value, "baseline_50": reference,
                        "delta": None if value is None or reference is None else float(value - reference),
                        "relative_delta": None if value is None or reference is None or abs(reference) <= epsilon
                        else float((value - reference) / abs(reference))}
    return result


def load_inputs(p, root, check):
    role = lambda name: confined(root, p["artifacts"][name])
    old = read_json(role("e115_protocol"))
    run = read_json(role("e115_run"))
    e114 = read_json(role("e114_protocol"))
    e114_run = read_json(role("e114_run"))
    require(old.get("experiment") == "E115" and e114.get("experiment") == "E114", "historical identity")
    require(tuple(old.get("steps_order", ())) == STEPS and tuple(old.get("offsets", ())) == OFFSETS,
            "historical conditions")
    require(old["checkpoint"]["sha256"] == CHECKPOINT_SHA and old["checkpoint"]["model_sha256"] == MODEL_SHA,
            "historical E14 mismatch")
    require(run.get("status") == "COMPLETE_PENDING_ANALYSIS" and run.get("model_unchanged") is True
            and run.get("parameter_updates") == 0 and run.get("batched_calls") == 12, "historical run status")
    require(run["paired_outputs_sha256"] == p["input_hashes"][p["artifacts"]["paired_outputs"]],
            "historical paired binding")
    require(e114_run.get("status") == "COMPLETE_PENDING_ANALYSIS" and e114_run.get("model_unchanged") is True
            and e114_run.get("parameter_updates") == 0 and e114_run.get("batched_calls") == 16
            and e114_run.get("rollouts_sha256") == p["input_hashes"][p["artifacts"]["rollouts"]], "historical E114 run")
    for name in ("e114_protocol", "e114_run", "rollouts"):
        rel = p["artifacts"][name]
        require(old["input_hashes"].get(rel) == p["input_hashes"][rel], "historical input chain")
    for name in ("axis_angle_mean", "axis_angle_std"):
        rel = p["artifacts"][name]
        require(old["input_hashes"].get(rel) == p["input_hashes"][rel], "historical stats binding")
    check()
    with np.load(role("paired_outputs"), allow_pickle=False) as bank:
        output = bank["output"]
        require(np.array_equal(bank["steps"], STEPS) and np.array_equal(bank["offsets"], OFFSETS), "NPZ condition order")
    with np.load(role("rollouts"), allow_pickle=False) as bank:
        archived, target = bank["generated"], bank["target"]
        face_mean, face_std = bank["face_mean"], bank["face_std"]
    mean = np.load(role("axis_angle_mean"), allow_pickle=False).astype(np.float64)
    std = np.load(role("axis_angle_std"), allow_pickle=False).astype(np.float64)
    require(output.shape == (4, 3, 12, 34, 192), "paired shape")
    require(archived.shape == target.shape and archived.shape[0] == 12
            and archived.shape[1] > 15 and archived.shape[-2:] == (34, 192), "E114 rollout shape")
    require(mean.shape == std.shape == (141,) and face_mean.shape == face_std.shape == (51,), "stats shape")
    for value in (output, archived, target, mean, std, face_mean, face_std):
        require(np.issubdtype(value.dtype, np.number) and np.isfinite(value).all(), "nonfinite/nonnumeric input")
    require((face_std > 0).all() and (std >= 0).all(), "invalid normalization std")
    baseline = archived[:, list(OFFSETS)].transpose(1, 0, 2, 3)
    gt = target[:, list(OFFSETS)].transpose(1, 0, 2, 3)
    replay = float(np.max(np.abs(output[:, 0].astype(np.float64) - baseline)))
    require(replay <= 1e-5, "50-step replay failed")
    history = []
    for oi, offset in enumerate(OFFSETS):
        expected = archived[:, offset - 1, 10:30]
        differences = [float(np.max(np.abs(output[oi, si, :, :20].astype(np.float64) - expected)))
                       for si in range(3)]
        require(max(differences) <= 1e-6, "fixed history failed at offset " + str(offset))
        history.append({"offset": offset, "max_abs_by_steps_order": differences})
    selected = e114.get("selected_clips", [])
    require(len(selected) == 12 and len({item["clip"] for item in selected}) == 12
            and len({item["speaker"] for item in selected}) == 4, "12 clips/four speakers")
    check()
    return output, gt, mean, np.maximum(std, .01), face_mean, face_std, selected, {
        "replay_50_max_abs": replay, "replay_50_atol": 1e-5,
        "history_atol": 1e-6, "history_by_offset": history}


def build_profile(output, gt, aa_mean, aa_std, face_mean, face_std, selected, groups, epsilon, check):
    # Flatten offset/clip only as an independent window index. Derivatives stay
    # inside each 34-frame window and never traverse this axis.
    target = gt.reshape(48, 34, 192).astype(np.float64)
    reference = output[:, 0].reshape(48, 34, 192).astype(np.float64)
    truth_rot = rotation_features((target[..., :141] * aa_std + aa_mean).reshape(48, 34, 47, 3))
    truth_face = face_features(target[..., 141:] * face_std + face_mean)
    reference_quat = rotation_features((reference[..., :141] * aa_std + aa_mean).reshape(48, 34, 47, 3))["quaternion"]
    scopes = [("pooled", "all", list(range(48)), {})]
    for ci, item in enumerate(selected):
        scopes.append(("clip", item["clip"], [oi * 12 + ci for oi in range(4)],
                       {"clip": item["clip"], "speaker": item["speaker"], "prior_split": item["split"]}))
    for speaker in sorted({item["speaker"] for item in selected}):
        windows = [oi * 12 + ci for oi in range(4) for ci, item in enumerate(selected) if item["speaker"] == speaker]
        scopes.append(("speaker", str(speaker), windows, {"speaker": speaker}))
    for oi, offset in enumerate(OFFSETS):
        for ci, item in enumerate(selected):
            scopes.append(("window", item["clip"] + "@" + str(offset), [oi * 12 + ci],
                           {"clip": item["clip"], "speaker": item["speaker"], "offset": offset}))
    rows = []
    prepared = []
    for si, step in enumerate(STEPS):
        check()
        pred = output[:, si].reshape(48, 34, 192).astype(np.float64)
        rot = rotation_features((pred[..., :141] * aa_std + aa_mean).reshape(48, 34, 47, 3))
        face = face_features(pred[..., 141:] * face_std + face_mean)
        pose = relative_log(truth_rot["quaternion"][:, 20:30], rot["quaternion"][:, 20:30])
        delta = relative_log(reference_quat[:, 20:30], rot["quaternion"][:, 20:30])
        prepared.append((rot, face, pose, delta))
    for level, identity, windows, metadata in scopes:
        check()
        conditions = {}
        for si, step in enumerate(STEPS):
            rot, face, pose, delta = prepared[si]
            metrics = {}
            for name, indices in groups["joint_groups"].items():
                metrics["rotation/" + name] = feature_metrics(rot, truth_rot, indices, windows, True,
                                                            pose, delta, epsilon)
            for name, indices in groups["face_groups"].items():
                metrics["face/" + name] = feature_metrics(face, truth_face, indices, windows, False,
                    face["position"] - truth_face["position"],
                    face["position"] - (reference[..., 141:] * face_std + face_mean)[:, 20:30], epsilon)
            conditions[str(step)] = metrics
        changes = {str(step): {group: paired_change(values, conditions["50"][group], epsilon)
                              for group, values in conditions[str(step)].items()} for step in (25, 100)}
        rows.append({"level": level, "identity": identity, "n_windows": len(windows), **metadata,
                     "conditions": conditions, "paired_changes_vs_50": changes})
    return rows


def write_csvs(stage, rows):
    names = sorted({key for row in rows for groups in row["conditions"].values()
                    for values in groups.values() for key in values})
    with (stage / "profile.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("level", "identity", "n_windows", "steps", "analytic_nfe", "group", *names))
        for row in rows:
            for step, groups in row["conditions"].items():
                for group, metrics in groups.items():
                    writer.writerow((row["level"], row["identity"], row["n_windows"], step, 4 * int(step), group,
                                     *("" if metrics.get(name) is None else metrics[name] for name in names)))
    with (stage / "paired_changes.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        fields = ("candidate", "baseline_50", "delta", "relative_delta")
        writer.writerow(("level", "identity", "n_windows", "steps", "group",
                         *(name + "/" + field for name in names for field in fields)))
        for row in rows:
            for step, groups in row["paired_changes_vs_50"].items():
                for group, metrics in groups.items():
                    writer.writerow((row["level"], row["identity"], row["n_windows"], step, group,
                                     *("" if metrics.get(name, {}).get(field) is None else metrics[name][field]
                                       for name in names for field in fields)))


def analyze_to_stage(protocol_path, stage, root=ROOT, started=None):
    started = time.monotonic() if started is None else started
    peak = [0]
    def check():
        peak[0] = max(peak[0], peak_rss_bytes())
        if time.monotonic() - started > 30:
            raise ResourceStop("CPU cooperative deadline")
        if peak[0] > 2 << 30:
            raise ResourceStop("CPU cooperative RSS cap")
        no_model_imports()
    p = read_json(protocol_path)
    phases = {}
    timestamp = time.monotonic()
    groups = validate_protocol(p, root, check)
    phases["identity_seconds"] = time.monotonic() - timestamp
    timestamp = time.monotonic()
    output, gt, aa_mean, aa_std, face_mean, face_std, selected, checks = load_inputs(p, root, check)
    phases["load_and_replay_seconds"] = time.monotonic() - timestamp
    timestamp = time.monotonic()
    rows = build_profile(output, gt, aa_mean, aa_std, face_mean, face_std, selected, groups,
                         p["ratio_denominator_epsilon"], check)
    phases["physical_metrics_seconds"] = time.monotonic() - timestamp
    summary = {"schema": SCHEMA, "experiment": "E165", "status": "ANALYZED_ARCHIVED_LOCAL_WINDOWS_ONLY",
               "protocol_sha256": digest(protocol_path, check), "source_sha256": digest(Path(__file__), check),
               "input_identity": groups["observed_hashes"], "checkpoint_identity": p["checkpoint_identity"],
               "historical_source_drift": p["historical_source_drift"], "replay_checks": checks,
               "groups": {key: groups[key] for key in ("joint_groups", "face_groups")},
               "counts": {"clips": 12, "speakers": 4, "local_windows": 48, "conditions": 3,
                          "commit_frames_per_condition": 480, "new_model_calls": 0, "parameter_updates": 0},
               "analytic_nfe": {str(step): step * 4 for step in STEPS},
               "metric_definitions": {
                   "rotation_pose": "RMS norm of Log(R_gt^-1 R_pred), radians; degrees also reported",
                   "rotation_velocity": "Log(R[t-1]^-1 R[t])*15, endpoints20:30, bone-local coordinates",
                   "rotation_jerk": "second difference of local rotation increments *15^3; not strictly geometrically covariant jerk",
                   "rotation_amplitude": "SO3 displacement from each window's first commit frame20; RMS vector norm",
                   "face": "physical coefficient RMS; velocity first difference*15, jerk third difference*15^3, amplitude commit-mean centered",
                   "jerk_support": {"all": list(range(20, 30)), "seam": list(range(20, 23)), "interior": list(range(23, 30))},
                   "pooling": "RMS from all selected squared errors, no mean of window RMS; no derivatives across windows",
                   "null_ratio": "GT denominator<=1e-12 gives JSON null/CSV blank, raw numerator and GT retained",
                   "paired_changes": "candidate minus50 within same archived offset/clip, no GT-based selection or ranking"},
               "scope": {"e14_low_lr": True, "local_fixed_generated_history": True,
                         "altered_output_feedback": False, "single_seed_per_offset": True,
                         "train_seen_clips": True, "independent_48_samples": False,
                         "p_values": False, "generalization_evaluated": False, "quality_admission": False,
                         "measured_speedup": False, "sealed_holdout_read": False,
                         "legacy_71_source_current_identity_required": False},
               "pooled": rows[0], "by_clip": [r for r in rows if r["level"] == "clip"],
               "by_speaker": [r for r in rows if r["level"] == "speaker"],
               "by_window": [r for r in rows if r["level"] == "window"],
               "phase_seconds": phases, "limits": p["limits"],
               "resources": {"worker_seconds_before_serialization": time.monotonic() - started,
                             "observed_peak_rss_bytes": peak[0], "RSS_enforcement": "cooperative sampled; no Windows hard RSS claim",
                             "torch_or_model_imported": False, "GPU_execution": False}}
    check()
    stage = Path(stage)
    timestamp = time.monotonic()
    exclusive_json(stage / "summary.json", summary, compact=True)
    write_csvs(stage, rows)
    phases["serialization_seconds"] = time.monotonic() - timestamp
    check()
    require(sum(path.stat().st_size for path in stage.iterdir() if path.is_file()) <= 16 << 20, "export cap")
    return {"worker_seconds": time.monotonic() - started, "observed_peak_rss_bytes": peak[0], "phase_seconds": phases}


def preflight_outputs(out):
    require(out.is_dir() and not out.is_symlink(), "protocol output directory must exist")
    require(not any((out / name).exists() for name in (*OUTPUTS, "analysis_started.json", "worker.log", "pending_cpu_v1", "failure.json")),
            "no overwrite/no automatic retry")


def publish(stage, out, receipt, check=lambda: None):
    check()
    require(not any((out / name).exists() for name in OUTPUTS), "output already exists")
    hashes = {}
    for name in OUTPUTS[:-1]:
        check()
        require((stage / name).is_file(), "missing staged output")
        with (stage / name).open("rb") as source, (out / name).open("xb") as target:
            for block in iter(lambda: source.read(1 << 20), b""):
                check()
                target.write(block)
        hashes[name] = digest(out / name, check)
    check()
    completion = {"experiment": "E165", "status": "COMPLETE_CPU_OFFLINE_DIAGNOSTIC_ONLY",
                  "artifact_sha256": hashes, "execution": receipt,
                  "quality_admission": False, "parameter_updates": 0, "new_model_calls": 0,
                  "automatic_retry": False, "GPU_execution": False}
    exclusive_json(out / "completion.json", completion)
    return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--internal-worker", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.internal_worker is not None:
        require(args.internal_worker == os.environ.get("E165_CPU_WORKER_TOKEN")
                and str(os.getppid()) == os.environ.get("E165_CPU_PARENT_PID"), "worker requires owning supervisor")
        stage = args.protocol.resolve().parent / "pending_cpu_v1"
        try:
            receipt = analyze_to_stage(args.protocol.resolve(), stage)
            exclusive_json(stage / "worker_receipt.json", receipt)
        except BaseException as exc:
            exclusive_json(stage / "worker_failure.json", {"error": str(exc), "resource_stopped": isinstance(exc, ResourceStop)})
            raise
        return
    started = time.monotonic()
    p = read_json(args.protocol)
    require(p.get("output_dir") == OUT_REL and args.protocol.resolve().parent == ROOT / OUT_REL,
            "protocol must live in designated new output directory")
    out = args.protocol.resolve().parent
    preflight_outputs(out)
    exclusive_json(out / "analysis_started.json", {"experiment": "E165", "protocol_sha256": digest(args.protocol),
                   "parent_pid": os.getpid(), "automatic_retry": False, "wall_cap_seconds": 30})
    stage = out / "pending_cpu_v1"
    stage.mkdir()
    token = uuid.uuid4().hex
    env = dict(os.environ, E165_CPU_WORKER_TOKEN=token, E165_CPU_PARENT_PID=str(os.getpid()),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    child_finished = False
    stopped = False
    try:
        with (out / "worker.log").open("xb") as log:
            result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--protocol",
                                     str(args.protocol.resolve()), "--internal-worker", token],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=max(.01, 30 - (time.monotonic() - started)))
            child_finished = True
        if result.returncode != 0:
            worker_failure = read_json(stage / "worker_failure.json") if (stage / "worker_failure.json").is_file() else {}
            stopped = worker_failure.get("resource_stopped") is True
            raise AuditFailure("CPU worker failed; no complete output published: " + worker_failure.get("error", "see worker.log"))
        worker = read_json(stage / "worker_receipt.json")
        receipt = {**worker, "outer_wall_seconds_before_publish": time.monotonic() - started,
                   "outer_wall_cap_seconds": 30,
                   "RSS_enforcement": "cooperative worker sampling only; no Windows hard RSS claim",
                   "child_reaped": True, "owned_process_cleanup": True,
                   "resource_stopped": False, "automatic_retry": False}
        def check():
            require(time.monotonic() - started < 30, "publication deadline")
            no_model_imports()
        completion = publish(stage, out, receipt, check)
        print(json.dumps(completion, allow_nan=False))
    except BaseException as exc:
        if isinstance(exc, subprocess.TimeoutExpired):
            stopped = True
            child_finished = True  # subprocess.run kills and waits for its own child.
        if not (out / "completion.json").exists():
            exclusive_json(out / "failure.json", {"experiment": "E165", "status": "INCOMPLETE_CPU_ANALYSIS",
                           "error": str(exc), "resource_stopped": stopped or "deadline" in str(exc),
                           "child_reaped": child_finished, "automatic_retry": False,
                           "elapsed_seconds": time.monotonic() - started})
        raise


if __name__ == "__main__":
    main()
