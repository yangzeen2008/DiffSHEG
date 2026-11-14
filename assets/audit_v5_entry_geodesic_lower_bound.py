"""Train-only SO(3) triangle-inequality audit of history/target conflict.

This computes lower bounds, not a candidate target, model, or training label.
"""

from __future__ import annotations

import json
from math import ceil, sqrt

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import audit_v5_gradual_target_return as source


OUT = source.BASE / "entry_geodesic_bound_v1"


def distance_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    relative = np.swapaxes(first, -1, -2) @ second
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()).reshape(
        *relative.shape[:-2])


def stats(values: np.ndarray) -> dict:
    return {"rms_deg": source.rms(values), "p95_deg": float(np.percentile(values, 95)),
            "max_deg": float(np.max(values))}


def main() -> None:
    OUT.mkdir(exist_ok=False)
    protocol = {
        "status": "FORMULA_FROZEN_BEFORE_TRAIN_TARGET_READ", "split": "train", "rows": 64,
        "history_sha256": source.HISTORY_SHA256,
        "pointwise_definition": "D=d(pred_history19, GT20), S=d(GT19, GT20). If a proposed first future step is at most S+5deg for one local joint, its pose error to GT20 is at least max(0,D-S-5deg) by SO(3) triangle inequality. Compare this lower bound with 10deg only descriptively.",
        "aggregate_definition": "For the 8 arm joints, q=GT-entry-step-P95+5deg (E-084 global entry gate). Permit ceil(0.05*N) pairs to be completely uncapped and set the largest resulting pose lower bounds to zero; RMS of the remainder is a deliberately weak necessary bound, not an achievable trajectory or full-gate proof.",
        "limits_source": "E-084 pre-existing +5deg entry P95 allowance and 10deg committed-pose RMS diagnostic; pointwise caps are stricter and not the same gate.",
        "no_candidate": "No label construction, coefficient sweep, model, optimizer, cache write, inference or validation."
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    try:
        prior = json.loads((source.OUT / "report.json").read_text())
        if source.sha256(source.HISTORY) != source.HISTORY_SHA256 or prior["history_sha256"] != source.HISTORY_SHA256:
            raise RuntimeError("E-020 history binding changed")
        history = torch.load(source.HISTORY, map_location="cpu", weights_only=False)
        if history["split"] != "train" or len(history["provenance"]) != 8:
            raise RuntimeError("Wrong frozen train histories")
        target = source.read_targets(history["provenance"])
        supplied = target.copy()
        supplied[:, :20] = history["previous_raw"].numpy()[:, 10:30, :141]
        mean = np.load(source.CACHE / "axis_angle_mean.npy")
        std = np.maximum(np.load(source.CACHE / "axis_angle_std.npy"), .01)
        gt, pred = source.matrices(target, mean, std), source.matrices(supplied, mean, std)
        D = distance_deg(pred[:, 19], gt[:, 20])
        S = distance_deg(gt[:, 19], gt[:, 20])
        if abs(float(np.percentile(D[:, source.ARMS], 95)) -
               prior["variants"]["naive_generated_prefix"]["entry_step_p95_deg"]) > 1e-8:
            raise RuntimeError("E-084 naive entry parity failed")
        if abs(float(np.percentile(S[:, source.ARMS], 95)) -
               prior["variants"]["gt"]["entry_step_p95_deg"]) > 1e-8:
            raise RuntimeError("E-084 GT entry parity failed")
        lower = np.maximum(0.0, D - (S + 5.0))
        groups = {"arms_8": source.ARMS, "fingers_36": np.array(
            [i for i in range(47) if i not in set(range(3)) | set(source.ARMS)]),
            "axial_3": np.arange(3)}
        pointwise = {}
        for name, ids in groups.items():
            bounds = lower[:, ids]
            pointwise[name] = {"pairs": int(bounds.size), "D": stats(D[:, ids]),
                "S": stats(S[:, ids]), "pose_error_lower_bound": stats(bounds),
                "pairs_bound_gt10": int(np.count_nonzero(bounds > 10.0)),
                "rows_with_any_bound_gt10": int(np.count_nonzero(np.any(bounds > 10.0, axis=1)))}
        q = float(np.percentile(S[:, source.ARMS], 95) + 5.0)
        arm_bounds = np.maximum(0.0, D[:, source.ARMS] - q).reshape(-1)
        exempt = ceil(0.05 * arm_bounds.size)
        capped = np.sort(arm_bounds)[:arm_bounds.size - exempt]
        sum_squares = float(np.square(capped).sum())
        aggregate = {"arm_entry_step_p95_gate_q_deg": q, "arm_pairs": int(arm_bounds.size),
            "completely_unconstrained_pairs_allowed": exempt,
            "necessary_arm_frame20_pose_rms_deg": sqrt(sum_squares / arm_bounds.size),
            "necessary_full_47_joint_10frame_pose_rms_deg": sqrt(sum_squares / (64 * 47 * 10)),
            "does_bound_alone_prove_e084_10deg_rms_impossible":
                sqrt(sum_squares / (64 * 47 * 10)) > 10.0}
        chains = []
        for slot, chain in enumerate(history["provenance"]):
            rows = [offset * 8 + slot for offset in range(8)]
            bounds = lower[rows]
            chains.append({"train_start": chain["start"], "pointwise_bound": stats(bounds),
                "pairs_bound_gt10": int(np.count_nonzero(bounds > 10.0)),
                "arm_pairs_bound_gt10": int(np.count_nonzero(bounds[:, source.ARMS] > 10.0))})
        joints = [{"name": name, "index": i, "bound": stats(lower[:, i]),
                   "rows_bound_gt10": int(np.count_nonzero(lower[:, i] > 10.0))}
                  for i, name in enumerate(source.JOINTS)]
        joints.sort(key=lambda row: row["bound"]["rms_deg"], reverse=True)
        report = {"status": "GEOMETRIC_NECESSARY_BOUND_ONLY", "source_e084_parity": True,
            "pointwise": pointwise, "aggregate_arm_p95_relaxation": aggregate,
            "all_joint_first_frame_lower_bound": stats(lower),
            "all_joint_full_10frame_lower_bound_rms_deg": source.rms(lower) / sqrt(10.0),
            "chains": chains, "joints_by_lower_bound_rms": joints,
            "caveat": "Pointwise cap is not E-084's aggregate P95 gate. Aggregate bound is only necessary, permits uncapped outliers, omits jerk and all later frames. It does not prove or disprove existence of a target satisfying all E-084 gates."}
        (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "pointwise": pointwise,
                          "aggregate": aggregate, "top_joints": joints[:5]}, indent=2), flush=True)
    except Exception as error:
        (OUT / "stop.json").write_text(json.dumps({"status": "STOP", "error": repr(error)}, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
