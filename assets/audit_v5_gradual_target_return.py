"""Train-only offline target-compatibility audit; never writes training labels.

One fixed SO(3) smoothstep return over frames 20..33 is compared with the
already recorded naive splice and constant-offset transport. No model run.
"""

from __future__ import annotations

import ast
import hashlib
import json
import pickle
from pathlib import Path

import lmdb
import numpy as np
from scipy.spatial.transform import Rotation
import torch


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "gradual_target_return_v1"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
HISTORY = BASE / "generated_history_screen/frozen_train_history.pt"
HISTORY_SHA256 = "44ee2188d9cc1e9faf2d3e6d16b39c3f879714e6cd45877c17bb3369f2d1730e"
JOINT_SOURCE = ROOT / "datasets/beat_bvh_layout.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def joint_names() -> tuple[str, ...]:
    tree = ast.parse(JOINT_SOURCE.read_text(encoding="utf-8"))
    found = [node.value for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "CANONICAL_SPINE_NECK_141_JOINTS"
                     for t in node.targets)]
    if len(found) != 1:
        raise RuntimeError("Canonical joint declaration changed")
    return tuple(ast.literal_eval(found[0]))


JOINTS = joint_names()
ARMS = np.array([JOINTS.index(name) for name in
    ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand")])


def matrices(normalized: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    raw = (normalized * std + mean).reshape(-1, 3)
    return Rotation.from_rotvec(raw).as_matrix().reshape(*normalized.shape[:-1], 47, 3, 3)


def velocities(rot: np.ndarray) -> np.ndarray:
    relative = np.swapaxes(rot[:, :-1], -1, -2) @ rot[:, 1:]
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()).reshape(
        *relative.shape[:-2], 3)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))


def transport(truth: np.ndarray, supplied: np.ndarray) -> np.ndarray:
    result = truth.copy()
    result[:, :20] = supplied[:, :20]
    offset = supplied[:, 19] @ np.swapaxes(truth[:, 19], -1, -2)
    result[:, 20:] = offset[:, None] @ truth[:, 20:]
    return result


def gradual_return(truth: np.ndarray, supplied: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    result = transport(truth, supplied)
    transported = result.copy()
    for frame in range(20, 34):
        fraction = (frame - 19) / 14.0
        weight = fraction * fraction * (3.0 - 2.0 * fraction)
        relative = np.swapaxes(transported[:, frame], -1, -2) @ truth[:, frame]
        correction = Rotation.from_rotvec(weight * Rotation.from_matrix(
            relative.reshape(-1, 3, 3)).as_rotvec()).as_matrix().reshape(64, 47, 3, 3)
        result[:, frame] = transported[:, frame] @ correction
    return result, transported


def pose_error(rot: np.ndarray, truth: np.ndarray, frames: slice) -> dict:
    relative = np.swapaxes(truth[:, frames], -1, -2) @ rot[:, frames]
    angles = np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude())
    return {"rms_deg": rms(angles), "p95_deg": float(np.percentile(angles, 95)),
            "max_deg": float(angles.max())}


def measure(rot: np.ndarray, truth: np.ndarray) -> dict:
    v = velocities(rot)
    a = np.diff(v, axis=1)
    j = np.diff(a, axis=1)
    arm_step = np.linalg.norm(v[:, 19, ARMS], axis=-1)
    future_speed = np.linalg.norm(v[:, 19:33, ARMS], axis=-1)
    return {
        "entry_step_mean_deg": float(arm_step.mean()),
        "entry_step_p95_deg": float(np.percentile(arm_step, 95)),
        "entry_step_max_deg": float(arm_step.max()),
        "entry_step_over60_fraction": float(np.mean(arm_step > 60)),
        "entry_acceleration_arm_rms": rms(a[:, 18, ARMS]),
        "cross_boundary_jerk_arm_rms": rms(j[:, 17:20, ARMS]),
        "strict_interior_jerk_arm_rms": rms(j[:, 20:27, ARMS]),
        "arm_future_speed_p95_deg": float(np.percentile(future_speed, 95)),
        "arm_future_speed_max_deg": float(future_speed.max()),
        "committed_pose_error": pose_error(rot, truth, slice(20, 30)),
        "terminal_lookahead_pose_error": pose_error(rot, truth, slice(33, 34)),
    }


def read_targets(provenance: list[dict]) -> np.ndarray:
    database = CACHE / "bvh_rot_cache_len34_stride10"
    env = lmdb.open(str(database), readonly=True, lock=False, readahead=False)
    try:
        rows = []
        with env.begin(write=False) as transaction:
            # E-020 froze histories in offset-major order; preserve that pairing.
            for offset in range(1, 9):
                for chain in provenance:
                    index = chain["start"] + offset
                    current = pickle.loads(transaction.get(f"{index:05d}".encode("ascii")))
                    previous = pickle.loads(transaction.get(f"{index-1:05d}".encode("ascii")))
                    motion = np.asarray(current[1], dtype=np.float32).reshape(34, 141)
                    prior = np.asarray(previous[1], dtype=np.float32).reshape(34, 141)
                    if not np.allclose(prior[10:30], motion[:20], rtol=0, atol=1e-5):
                        raise RuntimeError(f"Train target overlap broken at {index}")
                    rows.append(motion)
        result = np.stack(rows)
        if result.shape != (64, 34, 141) or not np.isfinite(result).all():
            raise RuntimeError("Unexpected train targets")
        return result
    finally:
        env.close()


def main() -> None:
    OUT.mkdir(exist_ok=False)
    protocol = {
        "status": "FROZEN_BEFORE_GT_READ", "split": "train", "samples": 64,
        "source": "E-020 eight frozen generated-history train chains, offsets 1..8",
        "history_sha256": HISTORY_SHA256,
        "candidate": "Only one SO(3) cubic smoothstep return: transported GT future at frame19, exact GT at lookahead frame33; frames20..29 still affected.",
        "controls": ["original_gt", "naive_generated_prefix_plus_gt_future", "constant_transport_E021"],
        "diagnostic_limits": {"entry_p95_le_gt_plus_deg": 5.0,
            "cross_boundary_jerk_le_gt_multiplier": 1.5,
            "strict_interior_jerk_le_gt_multiplier": 1.5,
            "committed_pose_rms_le_deg": 10.0},
        "stop": "Any source binding, overlap, E-021 reference, exact prefix, or terminal pose check failure stops; never create labels or train from this report."
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    try:
        if sha256(HISTORY) != HISTORY_SHA256:
            raise RuntimeError("Frozen E-020 train history changed")
        history = torch.load(HISTORY, map_location="cpu", weights_only=False)
        if history["split"] != "train" or len(history["provenance"]) != 8:
            raise RuntimeError("Wrong frozen history")
        prior_protocol = json.loads((BASE / "generated_history_screen/protocol.json").read_text())
        audit = json.loads((BASE / "checkpoint_audit.json").read_text())
        checkpoint_hash = next(row["sha256"] for row in audit["files"] if row["name"] == "ckpt_e004.tar")
        if history["checkpoint_sha256"] != checkpoint_hash or prior_protocol["checkpoint_sha256"] != checkpoint_hash:
            raise RuntimeError("Wrong source checkpoint")
        cfg = json.loads((ROOT / "checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json").read_text())
        manifest = json.loads((CACHE / "bvh_rot_cache_len34_stride10/motion_manifest.json").read_text())
        if (cfg["motion_cache_ids"]["train"] != manifest["cache_id"]
            or cfg["axis_angle_stats_id"] != manifest["axis_angle_stats_id"]
            or manifest["sample_count"] != 38468 or manifest["axis_angle_std_floor"] != .01):
            raise RuntimeError("Train cache/config mismatch")
        target = read_targets(history["provenance"])
        previous = history["previous_raw"].numpy()
        if previous.shape != (64, 34, 192):
            raise RuntimeError("Wrong generated history shape")
        supplied = target.copy()
        supplied[:, :20] = previous[:, 10:30, :141]
        mean = np.load(CACHE / "axis_angle_mean.npy")
        std = np.maximum(np.load(CACHE / "axis_angle_std.npy"), .01)
        gt, naive = matrices(target, mean, std), matrices(supplied, mean, std)
        smooth, constant = gradual_return(gt, naive)
        if not np.array_equal(smooth[:, :20], naive[:, :20]):
            raise RuntimeError("Known history modified")
        terminal = pose_error(smooth, gt, slice(33, 34))["max_deg"]
        if terminal > 1e-8:
            raise RuntimeError(f"Candidate did not return to GT at frame33: {terminal}")
        old = json.loads((BASE / "offline_repair_audit/target_transport.json").read_text())
        old_metrics = old["variants"]["transported_future"]
        current_metrics = measure(constant, gt)
        for key in ("entry_step_mean_deg", "entry_step_p95_deg", "entry_step_max_deg",
                    "entry_acceleration_arm_rms", "cross_boundary_jerk_arm_rms",
                    "strict_interior_jerk_arm_rms"):
            if abs(current_metrics[key] - old_metrics[key]) > 1e-8:
                raise RuntimeError(f"E-021 constant-transport reference changed: {key}")
        variants = {name: measure(value, gt) for name, value in (
            ("gt", gt), ("naive_generated_prefix", naive),
            ("constant_transport", constant), ("cubic_return_to_gt_at_frame33", smooth))}
        base, candidate = variants["gt"], variants["cubic_return_to_gt_at_frame33"]
        limits = protocol["diagnostic_limits"]
        gates = {
            "entry_p95": candidate["entry_step_p95_deg"] <= base["entry_step_p95_deg"] + limits["entry_p95_le_gt_plus_deg"],
            "cross_boundary_jerk": candidate["cross_boundary_jerk_arm_rms"] <= base["cross_boundary_jerk_arm_rms"] * limits["cross_boundary_jerk_le_gt_multiplier"],
            "strict_interior_jerk": candidate["strict_interior_jerk_arm_rms"] <= base["strict_interior_jerk_arm_rms"] * limits["strict_interior_jerk_le_gt_multiplier"],
            "committed_pose": candidate["committed_pose_error"]["rms_deg"] <= limits["committed_pose_rms_le_deg"],
        }
        report = {"status": "OFFLINE_LABEL_HYPOTHESIS_ONLY", "checkpoint_sha256": checkpoint_hash,
            "train_cache_id": manifest["cache_id"], "history_sha256": HISTORY_SHA256,
            "known_prefix_exactly_preserved": True, "terminal_gt_pose_max_error_deg": terminal,
            "e021_reference_pass": True, "variants": variants,
            "diagnostic_gates": gates, "all_diagnostic_gates_pass": all(gates.values()),
            "scope": "Train-only 64 frozen histories, gesture SO(3) local rotations. No anatomy/FK, facial target change, model run, optimizer, cache or inference mutation."
        }
        (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "gates": gates,
            "candidate": candidate, "seconds": None}, indent=2), flush=True)
    except Exception as error:
        (OUT / "stop.json").write_text(json.dumps({"status": "STOP", "error": repr(error)}, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
