"""Descriptive train-only anatomy/chain map for the already rejected E-084 label.

No alternate candidate, thresholds, model execution, cache write, or training.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import audit_v5_gradual_target_return as source


OUT = source.BASE / "gradual_return_failure_map_v1"
GROUPS = {
    "axial_3": np.arange(3),
    "arms_8": source.ARMS,
    "fingers_36": np.array([i for i in range(47) if i not in set(range(3)) | set(source.ARMS)]),
}


def angles_deg(actual: np.ndarray, truth: np.ndarray) -> np.ndarray:
    relative = np.swapaxes(truth, -1, -2) @ actual
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()).reshape(
        *relative.shape[:-2])


def describe(values: np.ndarray) -> dict:
    return {"rms": source.rms(values), "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values))}


def main() -> None:
    OUT.mkdir(exist_ok=False)
    protocol = {
        "status": "DESCRIPTIVE_FROZEN_BEFORE_RECOMPUTE",
        "source_e084": str(source.OUT / "report.json"),
        "history_sha256": source.HISTORY_SHA256,
        "split": "train", "rows": 64,
        "groups": {name: source.JOINTS[ids[0]] if len(ids) == 1 else
                   [source.JOINTS[i] for i in ids] for name, ids in GROUPS.items()},
        "map": "For each local joint, chain, and sample, describe E-084 pose angle over committed frames20..29 and arm cross-boundary jerk over 17:20. No new pass/fail gate or selection of a subgroup for training.",
        "stop": "Source SHA, cache/row order, or archived E-084 metric mismatch stops; never alter the original audit."
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    try:
        archived = json.loads((source.OUT / "report.json").read_text())
        if (source.sha256(source.HISTORY) != source.HISTORY_SHA256 or
            archived["history_sha256"] != source.HISTORY_SHA256 or
            not archived["e021_reference_pass"] or archived["all_diagnostic_gates_pass"]):
            raise RuntimeError("E-084 source changed or unexpectedly passed")
        history = torch.load(source.HISTORY, map_location="cpu", weights_only=False)
        if history["split"] != "train" or len(history["provenance"]) != 8:
            raise RuntimeError("Frozen history provenance changed")
        target = source.read_targets(history["provenance"])
        supplied = target.copy()
        supplied[:, :20] = history["previous_raw"].numpy()[:, 10:30, :141]
        mean = np.load(source.CACHE / "axis_angle_mean.npy")
        std = np.maximum(np.load(source.CACHE / "axis_angle_std.npy"), .01)
        gt, naive = source.matrices(target, mean, std), source.matrices(supplied, mean, std)
        candidate, _ = source.gradual_return(gt, naive)
        measured = source.measure(candidate, gt)
        previous = archived["variants"]["cubic_return_to_gt_at_frame33"]
        for key in ("cross_boundary_jerk_arm_rms", "strict_interior_jerk_arm_rms",
                    "entry_step_p95_deg"):
            if abs(measured[key] - previous[key]) > 1e-8:
                raise RuntimeError(f"E-084 numeric parity failed: {key}")
        if abs(measured["committed_pose_error"]["rms_deg"] -
               previous["committed_pose_error"]["rms_deg"]) > 1e-8:
            raise RuntimeError("E-084 pose parity failed")

        pose = angles_deg(candidate[:, 20:30], gt[:, 20:30])
        gt_jerk = np.diff(source.velocities(gt), n=2, axis=1)[:, 17:20, source.ARMS]
        candidate_jerk = np.diff(source.velocities(candidate), n=2, axis=1)[:, 17:20, source.ARMS]
        pose_square_total = float(np.square(pose).sum())
        groups = {}
        for name, ids in GROUPS.items():
            part = pose[:, :, ids]
            groups[name] = {"joint_count": len(ids), "pose_error_deg": describe(part),
                            "share_of_all_pose_squared_error": float(np.square(part).sum() / pose_square_total)}
        joints = [{"name": name, "index": index, "pose_error_deg": describe(pose[:, :, index])}
                  for index, name in enumerate(source.JOINTS)]
        joints.sort(key=lambda row: row["pose_error_deg"]["rms"], reverse=True)
        chains = []
        for chain_slot, provenance in enumerate(history["provenance"]):
            rows = [offset * 8 + chain_slot for offset in range(8)]
            chains.append({"train_start": provenance["start"], "rows": rows,
                           "pose_error_deg": describe(pose[rows]),
                           "arm_cross_jerk_gt_rms": source.rms(gt_jerk[rows]),
                           "arm_cross_jerk_candidate_rms": source.rms(candidate_jerk[rows])})
        windows = []
        for row in range(64):
            windows.append({"row": row, "train_start": history["provenance"][row % 8]["start"],
                            "offset": row // 8 + 1, "pose_rms_deg": source.rms(pose[row]),
                            "arm_cross_jerk_gt_rms": source.rms(gt_jerk[row]),
                            "arm_cross_jerk_candidate_rms": source.rms(candidate_jerk[row])})
        report = {"status": "DESCRIPTIVE_MAP_ONLY", "source_e084_parity": True,
                  "groups": groups, "joints_by_pose_rms": joints, "chains": chains, "windows": windows,
                  "scope": "64 train rows from frozen E-020 histories; local SO(3) angles only. No FK, visuals, independent validation, new candidate, or training."}
        (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "groups": groups,
            "top_joints": joints[:10], "chains": chains}, indent=2), flush=True)
    except Exception as error:
        (OUT / "stop.json").write_text(json.dumps({"status": "STOP", "error": repr(error)}, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
