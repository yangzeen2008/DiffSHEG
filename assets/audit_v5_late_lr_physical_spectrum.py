"""Read-only SO(3) spectrum audit of archived E-095 rolling outputs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from analyze_v5_physical_motion_spectrum import (
    GROUPS,
    aggregate,
    axis_angle_rotations,
    metrics,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
SOURCE = BASE / "late_lr_pair_v1"
OUT = BASE / "late_lr_physical_spectrum_v1"
LABELS = ("gt", "e9", "control", "low_lr")
STARTS = (0, 1000, 2000, 3000, 4000)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chained_rotations(windows: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    assert windows.shape == (5, 20, 34, 192)
    committed = windows[:, :, 20:30, :141].reshape(5, 200, 141)
    return axis_angle_rotations(committed, mean, std)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Preserve existing audit: {OUT}")
    source_files = [SOURCE / "evaluation_data.npz", SOURCE / "summary.json",
                    SOURCE / "report.json", *[SOURCE / f"{label}_rolling.npy" for label in LABELS[1:]]]
    if not all(path.is_file() for path in source_files):
        raise FileNotFoundError("Archived E-095 evaluation is incomplete")
    report = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    summary = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    for label in LABELS[1:]:
        path = SOURCE / f"{label}_rolling.npy"
        assert sha256(path) == report["evaluation"][label]["outputs"]["rolling"]
    assert sha256(SOURCE / "evaluation_data.npz") == report["evaluation_data_sha256"]
    assert sha256(SOURCE / "e9_rolling.npy") == json.loads((SOURCE / "protocol.json").read_text(
        encoding="utf-8"))["reference_hashes"]["control_rolling.npy"]

    # This descriptive protocol is written before any spectrum is calculated.
    protocol = {
        "type": "read-only post-hoc development-set diagnostic; no admission gate",
        "sources_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
                           for path in source_files},
        "models": list(LABELS),
        "chain_starts": list(STARTS),
        "support": "Five already-used validation chains, 20 rolling windows per chain, only frames 20:30 committed (200 frames/chain); no postprocessing",
        "representation": "192D archived arrays; first 141 channels normalized principal axis-angle, restored with E-095 aa_mean/aa_std then converted to SO(3)",
        "spectrum": "E-037 physical SO(3) shortest relative angular-velocity vector, centered 199-frame velocity, 15 FPS, one-sided Parseval; 0-1, 1-3, 3-7.5 Hz; per-chain metrics then equal-chain mean",
        "primary_group": "arm8",
        "diagnostic": "Compare absolute high-band velocity RMS and low/mid/high variance with GT, E9, E14 original LR, E14 lower LR; also total velocity and stitched jerk. Relative band share alone cannot establish improvement.",
        "limits": "Five repeatedly used development clips, one sampling stream, 20 overlapping windows per clip; no independent validation, visual naturalness, or training effect attribution.",
    }
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    with np.load(SOURCE / "evaluation_data.npz", allow_pickle=False) as data:
        target = data["target"]
        mean, std = data["aa_mean"], data["aa_std"]
    assert target.shape == (5, 20, 34, 192) and np.isfinite(target).all()
    assert mean.shape == std.shape == (141,) and np.all(std >= .01)
    arrays = {"gt": target}
    for label in LABELS[1:]:
        arrays[label] = np.load(SOURCE / f"{label}_rolling.npy", allow_pickle=False)
        assert arrays[label].shape == target.shape and np.isfinite(arrays[label]).all()
        if not np.array_equal(arrays[label][:, 1:, :20], arrays[label][:, :-1, 10:30]):
            raise AssertionError(f"{label} is not a rolling-history output")
    if [entry["start"] for entry in summary["models"]["e9"]["rolling"]["chains"]] != list(STARTS):
        raise AssertionError("Archived chains differ from frozen starts")

    results = {}
    for label, windows in arrays.items():
        rotations = chained_rotations(windows, mean, std)
        chains = [{"start": start,
                   "groups": {group: metrics(rotations[i], joints) for group, joints in GROUPS.items()}}
                  for i, start in enumerate(STARTS)]
        results[label] = {"chains": chains, "equal_chain_mean": aggregate(chains)}

    # The archived stitched arm jerk is a global RMS over the same five chains.
    gt_j = np.array([row["groups"]["arm8"]["jerk_component_rms_deg_per_frame3"]
                     for row in results["gt"]["chains"]])
    for label in LABELS[1:]:
        pred_j = np.array([row["groups"]["arm8"]["jerk_component_rms_deg_per_frame3"]
                           for row in results[label]["chains"]])
        reproduced = math.sqrt(float(np.mean(pred_j ** 2)) / float(np.mean(gt_j ** 2)))
        archived = summary["models"][label]["rolling"]["global"]["stitched_arm_jerk_ratio"]
        if not math.isclose(reproduced, archived, rel_tol=1e-6, abs_tol=1e-6):
            raise AssertionError(f"Stitched jerk mismatch for {label}: {reproduced} vs {archived}")

    def arm_value(label: str, key: str) -> float:
        return results[label]["equal_chain_mean"]["arm8"][key]

    def count_better(key: str, a: str, b: str) -> int:
        return sum(results[a]["chains"][i]["groups"]["arm8"][key]
                   < results[b]["chains"][i]["groups"]["arm8"][key] for i in range(5))

    diagnostic = {
        "low_lr_vs_control_high_band_rms_lower_chains": count_better("velocity_high_band_rms_deg_per_frame", "low_lr", "control"),
        "low_lr_vs_e9_high_band_rms_lower_chains": count_better("velocity_high_band_rms_deg_per_frame", "low_lr", "e9"),
        "mean_arm_high_band_rms_vs_gt": {label: arm_value(label, "velocity_high_band_rms_deg_per_frame") /
                                         arm_value("gt", "velocity_high_band_rms_deg_per_frame")
                                         for label in LABELS[1:]},
        "mean_arm_total_velocity_rms_vs_gt": {label: arm_value(label, "velocity_component_rms_deg_per_frame") /
                                               arm_value("gt", "velocity_component_rms_deg_per_frame")
                                               for label in LABELS[1:]},
    }
    result = {"protocol": "protocol.json", "results": results, "diagnostic": diagnostic}
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps({"output": str(OUT / "summary.json"), "diagnostic": diagnostic,
                      "arm8": {label: results[label]["equal_chain_mean"]["arm8"] for label in LABELS}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
