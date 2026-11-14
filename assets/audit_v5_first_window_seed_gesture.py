"""Read-only physical gesture metrics for E107's archived no-prefix first windows.

Five fixed seeds x four previously inspected train clips. This is a
post-hoc diagnostic, never seed selection or an independent validation set.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E107 = BASE / "brow_initial_seed_transfer_v1"
E100 = BASE / "brow_train_target_feasibility_v1"
OUT = BASE / "first_window_seed_gesture_v2/summary.json"
STATS = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm_indices() -> tuple[int, ...]:
    layout = runpy.run_path(str(ROOT / "datasets/beat_bvh_layout.py"))
    source = ast.parse((ROOT / "utils/temporal_training.py").read_text(encoding="utf-8"))
    names = next(ast.literal_eval(node.value) for node in source.body
                 if isinstance(node, ast.Assign) and any(
                     isinstance(target, ast.Name) and target.id == "ARM_CHAIN_NAMES"
                     for target in node.targets))
    joints = layout["CANONICAL_SPINE_NECK_141_JOINTS"]
    return tuple(i for i, name in enumerate(joints) if name in names)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def matrices(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    axis = values[..., :141].astype(np.float64) * np.maximum(std, .01) + mean
    return Rotation.from_rotvec(axis.reshape(-1, 3)).as_matrix().reshape(
        *values.shape[:-1], 47, 3, 3)


def angle_deg(relative: np.ndarray) -> np.ndarray:
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()).reshape(
        *relative.shape[:-2])


def angular_velocity_deg(motion: np.ndarray) -> np.ndarray:
    relative = motion[:-1].swapaxes(-1, -2) @ motion[1:]
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()).reshape(
        *relative.shape[:-2], 3)


def metrics(pred: np.ndarray, truth: np.ndarray, mean: np.ndarray,
            std: np.ndarray, arms: tuple[int, ...], face_std: np.ndarray) -> dict:
    p, g = matrices(pred, mean, std), matrices(truth, mean, std)
    error = angle_deg(g[20:30].swapaxes(-1, -2) @ p[20:30])
    pv, gv = angular_velocity_deg(p[20:30]), angular_velocity_deg(g[20:30])
    pj, gj = np.diff(pv, n=2, axis=0), np.diff(gv, n=2, axis=0)

    def excursion(x: np.ndarray) -> float:
        return rms(angle_deg(x[20:21].swapaxes(-1, -2) @ x[20:30])[:, arms])

    arm_speed, gt_arm_speed = rms(pv[:, arms]), rms(gv[:, arms])
    arm_jerk, gt_arm_jerk = rms(pj[:, arms]), rms(gj[:, arms])
    arm_excursion, gt_arm_excursion = excursion(p), excursion(g)
    return {
        "arm_pose_rms_deg": rms(error[:, arms]),
        "arm_speed_deg_per_frame": arm_speed,
        "gt_arm_speed_deg_per_frame": gt_arm_speed,
        "arm_speed_ratio": arm_speed / gt_arm_speed,
        "arm_jerk_deg_per_frame3": arm_jerk,
        "gt_arm_jerk_deg_per_frame3": gt_arm_jerk,
        "arm_jerk_ratio": arm_jerk / gt_arm_jerk,
        "arm_excursion_deg": arm_excursion,
        "gt_arm_excursion_deg": gt_arm_excursion,
        "arm_excursion_ratio": arm_excursion / gt_arm_excursion,
        "face_rmse": rms((pred[20:30, 141:] - truth[20:30, 141:]) * face_std),
    }


def main() -> None:
    old_protocol = json.loads((E100 / "protocol.json").read_text(encoding="utf-8"))
    seed_protocol = json.loads((E107 / "protocol.json").read_text(encoding="utf-8"))
    run = json.loads((E107 / "run.json").read_text(encoding="utf-8"))
    assert old_protocol["experiment"] == "E100"
    assert seed_protocol["experiment"] == "E107"
    assert run["parameter_updates"] == 0 and run["model_unchanged"]
    sources = (E107 / "predictions.npy", E100 / "train_data.npz",
               E100 / "train_rolling.npy", STATS / "axis_angle_mean.npy",
               STATS / "axis_angle_std.npy")
    for path in sources:
        reference = (seed_protocol["input_hashes"].get(path.relative_to(ROOT).as_posix())
                     or old_protocol["input_hashes"].get(path.relative_to(ROOT).as_posix())
                     or run.get("predictions_sha256"))
        assert sha(path) == reference, path
    saved = np.load(E107 / "predictions.npy", allow_pickle=False)
    with np.load(E100 / "train_data.npz", allow_pickle=False) as bank:
        target, face_std = bank["target"][:, 0], bank["face_std"].astype(np.float64)
    original = np.load(E100 / "train_rolling.npy", mmap_mode="r", allow_pickle=False)
    mean = np.load(STATS / "axis_angle_mean.npy", allow_pickle=False).astype(np.float64)
    std = np.load(STATS / "axis_angle_std.npy", allow_pickle=False).astype(np.float64)
    assert saved.shape == (5, 4, 2, 34, 192)
    assert target.shape == (4, 34, 192)
    assert mean.shape == std.shape == (141,)
    np.testing.assert_allclose(saved[0, :, 0], original[:, 0], rtol=0, atol=1e-5)
    arms = arm_indices()
    assert len(arms) == 8
    rows = []
    for chain, old in enumerate(old_protocol["chains"]):
        assert chain < 4
        cases = []
        for seed_index, seed in enumerate(seed_protocol["seeds"]):
            row = metrics(saved[seed_index, chain, 0], target[chain],
                          mean, std, arms, face_std)
            assert all(math.isfinite(value) for value in row.values())
            cases.append({"seed": seed, **row})
        ranges = {key: {"min": min(row[key] for row in cases),
                        "max": max(row[key] for row in cases)}
                  for key in ("arm_pose_rms_deg", "arm_speed_deg_per_frame",
                              "arm_speed_ratio", "arm_jerk_deg_per_frame3",
                              "arm_jerk_ratio", "arm_excursion_deg",
                              "arm_excursion_ratio", "face_rmse")}
        rows.append({"start": old["start"], "speaker_id": old["speaker_id"],
                     "cases": cases, "ranges": ranges})
    result = {
        "status": "ARCHIVED_FIVE_SEED_FIRST_WINDOW_ONLY",
        "source_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in sources},
        "seeds": seed_protocol["seeds"], "arms": list(arms),
        "model_windows_added": 0, "optimizer_updates": 0,
        "sealed_candidates_opened": False,
        "chains": rows,
        "limits": "Four previously inspected train clips, one E14 low-LR checkpoint, five fixed seeds and only unconditional first window. Per-seed GT errors are descriptive; seed extrema are not deployable selection, naturalness or population variance. Gesture jerk, speed and excursion must be considered together with pose and face fidelity.",
    }
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        assert json.loads(OUT.read_text(encoding="utf-8")) == result
    else:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "starts": [x["start"] for x in rows],
                      "arm_pose_ranges": {x["start"]: x["ranges"]["arm_pose_rms_deg"] for x in rows}}),
          flush=True)


if __name__ == "__main__":
    main()
