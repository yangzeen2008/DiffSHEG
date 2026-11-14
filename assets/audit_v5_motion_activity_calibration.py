"""CPU-only descriptive activity calibration on E100's four saved train chains.

Within each source clip, select the five lowest and five highest GT arm-speed
windows. Compare the same generated frames on speed, jerk, and excursion.
Overlapping windows are not independent observations or a new quality gate.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import audit_v5_first_window_seed_gesture as physical


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E100 = BASE / "brow_train_target_feasibility_v1"
OUT = BASE / "motion_activity_calibration_v1/summary.json"
METRICS = ("arm_speed_deg_per_frame", "arm_jerk_deg_per_frame3", "arm_excursion_deg")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pooled(group: list[dict], key: str) -> dict:
    gt = physical.rms(np.asarray([row["gt_" + key] for row in group]))
    generated = physical.rms(np.asarray([row[key] for row in group]))
    return {"gt_rms": gt, "generated_rms": generated,
            "generated_to_gt": generated / gt}


def main() -> None:
    protocol = json.loads((E100 / "protocol.json").read_text(encoding="utf-8"))
    completion = json.loads((E100 / "completion.json").read_text(encoding="utf-8"))
    report = json.loads((E100 / "report.json").read_text(encoding="utf-8"))
    assert protocol["experiment"] == "E100"
    assert completion["status"] == "COMPLETE_VERIFIED_NOT_PRODUCTION"
    assert completion["verification"] == "PASS"
    files = (E100 / "train_data.npz", E100 / "train_rolling.npy",
             physical.STATS / "axis_angle_mean.npy",
             physical.STATS / "axis_angle_std.npy")
    for path in files:
        reference = (report["output_sha256"] if path.name == "train_rolling.npy"
                     else protocol["input_hashes"][path.relative_to(ROOT).as_posix()])
        assert sha(path) == reference, path
    with np.load(E100 / "train_data.npz", allow_pickle=False) as bank:
        target = bank["target"]
        face_std = bank["face_std"]
    generated = np.load(E100 / "train_rolling.npy", mmap_mode="r", allow_pickle=False)
    mean = np.load(physical.STATS / "axis_angle_mean.npy", allow_pickle=False)
    std = np.load(physical.STATS / "axis_angle_std.npy", allow_pickle=False)
    assert generated.shape == target.shape == (4, 20, 34, 192)
    assert np.array_equal(generated[:, 1:, :20], generated[:, :-1, 10:30])
    arms = physical.arm_indices()
    assert len(arms) == 8
    result = {
        "status": "ARCHIVED_E100_ACTIVITY_CALIBRATION_ONLY",
        "source_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in files},
        "metric_helper_sha256": sha(ROOT / "assets/audit_v5_first_window_seed_gesture.py"),
        "model_windows_added": 0, "optimizer_updates": 0,
        "sealed_candidates_opened": False,
        "selection": "Within each of four source clips, stable-sort 20 windows by GT arm speed RMS; low=first five and high=last five. The same selections are used for jerk and excursion. Generated motion is never used for selection.",
        "chains": [],
        "limits": "Four previously inspected train clips, one E14 low-LR checkpoint and RNG stream, 20 overlapping windows per clip. GT-stratified diagnostic cannot be reproduced at inference without GT and does not prove that audio fails to signal motion activity, that samples are unnatural, or a population-level calibration law. Window-level correlations have no independent-sample or significance interpretation.",
    }
    low_all, high_all, all_rows = [], [], []
    for chain, source in enumerate(protocol["chains"]):
        rows = [physical.metrics(generated[chain, window], target[chain, window],
                                 mean, std, arms, face_std) for window in range(20)]
        assert all(math.isfinite(value) for row in rows for value in row.values())
        order = np.argsort([row["gt_arm_speed_deg_per_frame"] for row in rows],
                           kind="stable")
        low_indices = [int(i) for i in order[:5]]
        high_indices = [int(i) for i in order[-5:]]
        low, high = [rows[i] for i in low_indices], [rows[i] for i in high_indices]
        low_all.extend(low)
        high_all.extend(high)
        all_rows.extend(rows)
        result["chains"].append({
            "start": source["start"], "speaker_id": source["speaker_id"],
            "gt_low_speed_window_offsets": low_indices,
            "gt_high_speed_window_offsets": high_indices,
            "metrics": {key: {"low": pooled(low, key), "high": pooled(high, key)}
                        for key in METRICS},
            "gt_vs_generated_speed_spearman_descriptive":
                float(spearmanr([row["gt_arm_speed_deg_per_frame"] for row in rows],
                                [row["arm_speed_deg_per_frame"] for row in rows]).statistic),
            "all_20_windows": rows,
        })
    result["pooled"] = {
        key: {"low": pooled(low_all, key), "high": pooled(high_all, key)}
        for key in METRICS}
    result["pooled_gt_vs_generated_speed_spearman_descriptive"] = float(spearmanr(
        [row["gt_arm_speed_deg_per_frame"] for row in all_rows],
        [row["arm_speed_deg_per_frame"] for row in all_rows]).statistic)
    result["source_clips_low_speed_over_gt"] = sum(
        row["metrics"]["arm_speed_deg_per_frame"]["low"]["generated_to_gt"] > 1
        for row in result["chains"])
    result["source_clips_high_speed_under_gt"] = sum(
        row["metrics"]["arm_speed_deg_per_frame"]["high"]["generated_to_gt"] < 1
        for row in result["chains"])
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        assert json.loads(OUT.read_text(encoding="utf-8")) == result
    else:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "pooled_speed_ratios": {name: result["pooled"]["arm_speed_deg_per_frame"][name]["generated_to_gt"] for name in ("low", "high")},
                      "source_clips_low_over": result["source_clips_low_speed_over_gt"],
                      "source_clips_high_under": result["source_clips_high_speed_under_gt"]}),
          flush=True)


if __name__ == "__main__":
    main()
