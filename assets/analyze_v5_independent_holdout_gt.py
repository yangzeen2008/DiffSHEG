"""Read-only SO(3) motion baseline for the outcome-blind v5 validation chains.

Only the bound validation GT motion LMDB is opened. No model, checkpoint, or
candidate export is read, so this can be run before a confirmation gate is set.
"""

import json
import math
import pickle
import importlib.util
import sys
from pathlib import Path

import lmdb
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.rotation_contract import validate_axis_angle_stats


layout_spec = importlib.util.spec_from_file_location("beat_bvh_layout_readonly", ROOT / "datasets/beat_bvh_layout.py")
layout = importlib.util.module_from_spec(layout_spec)
layout_spec.loader.exec_module(layout)
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "independent_holdout_gt_baseline.json"
CACHE = "beat_4english_15_141_sync_v3_principal_v4"
STARTS = (250, 1267, 2260, 3250)
WINDOWS = 20
COMMIT = slice(20, 30)
NAMES = tuple(layout.CANONICAL_SPINE_NECK_141_JOINTS)
ARM_NAMES = ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand")
ARM = tuple(NAMES.index(name) for name in ARM_NAMES)
FINGERS = tuple(i for i, name in enumerate(NAMES) if "Hand" in name and name not in ("LHand", "RHand"))
TORSO = tuple(i for i, name in enumerate(NAMES) if name in ("Spine", "Neck", "Neck1"))
GROUPS = {"arm8": ARM, "fingers36": FINGERS, "torso3": TORSO,
          "left_arm4": tuple(i for i in ARM if NAMES[i].startswith("L")),
          "right_arm4": tuple(i for i in ARM if NAMES[i].startswith("R")),
          "left_fingers18": tuple(i for i in FINGERS if NAMES[i].startswith("L")),
          "right_fingers18": tuple(i for i in FINGERS if NAMES[i].startswith("R"))}
assert len(NAMES) == 47 and len(ARM) == 8 and len(FINGERS) == 36 and len(TORSO) == 3
assert set(ARM).isdisjoint(FINGERS) and set(ARM + FINGERS + TORSO) == set(range(47))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def load_row(txn, index):
    blob = txn.get(f"{index:05d}".encode("ascii"))
    if blob is None:
        raise IndexError(index)
    row = pickle.loads(blob)
    assert len(row) == 9 and row[1].shape == (34, 141)
    return {"motion": row[1], "audio": row[2], "person": row[8]}


def consecutive(first, second):
    if not np.array_equal(first["person"], second["person"]):
        return False
    if not np.allclose(first["motion"][10:], second["motion"][:24], rtol=0, atol=1e-5):
        return False
    step = 10 * 16000 / 15
    return any(np.allclose(first["audio"][-(len(first["audio"]) - offset):],
                               second["audio"][:len(second["audio"]) - offset], rtol=0, atol=1e-7)
               for offset in (math.floor(step), math.ceil(step)))


def axis_angle_rotations(normalized, mean, std):
    rotvec = normalized * std + mean
    return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(
        *normalized.shape[:-1], 47, 3, 3)


def velocity(matrices):
    relative = np.swapaxes(matrices[:-1], -1, -2) @ matrices[1:]
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()).reshape(
        len(matrices) - 1, 47, 3)


def metrics(matrices, joint_indices):
    v = velocity(matrices)[:, joint_indices]
    speeds = np.linalg.norm(v, axis=-1)
    jerk = np.diff(v, n=2, axis=0)
    centered = v - np.mean(v, axis=0, keepdims=True)
    n = len(centered)
    frequency = np.fft.rfftfreq(n, d=1 / 15)
    energy = np.abs(np.fft.rfft(centered, axis=0)) ** 2 / n ** 2
    energy[1:-1] *= 2
    if n % 2:
        energy[-1] *= 2
    energy = energy.mean(axis=(1, 2))
    low = float(np.sum(energy[(frequency > 0) & (frequency < 1)]))
    mid = float(np.sum(energy[(frequency >= 1) & (frequency < 3)]))
    high = float(np.sum(energy[frequency >= 3]))
    assert abs(low + mid + high - float(np.mean(centered ** 2))) < 1e-8
    return {"velocity_component_rms_deg_per_frame": rms(v),
            "jerk_component_rms_deg_per_frame3": rms(jerk),
            "angular_speed_p95_deg_per_frame": float(np.percentile(speeds, 95)),
            "angular_speed_max_deg_per_frame": float(np.max(speeds)),
            "velocity_band_variance_deg2_per_frame2": {
                "0_to_1_hz": low, "1_to_3_hz": mid, "3_to_7_5_hz": high},
            "velocity_high_band_share": high / max(low + mid + high, 1e-12),
            "velocity_high_band_rms_deg_per_frame": math.sqrt(high)}


def derivative_groups(matrices, indices):
    """Compute strictly committed-window interior and cross-commit statistics."""
    assert matrices.shape == (200, 47, 3, 3)
    v = velocity(matrices)[:, indices]
    j = np.diff(v, n=2, axis=0)
    seam_velocity = np.zeros(199, dtype=bool)
    seam_velocity[np.arange(10, 200, 10) - 1] = True
    seam_jerk = np.zeros(197, dtype=bool)
    for boundary in range(10, 200, 10):
        seam_jerk[boundary - 3:boundary] = True
    assert seam_velocity.sum() == 19 and seam_jerk.sum() == 57
    assert (~seam_jerk).sum() == WINDOWS * 7
    interior_by_window = np.stack([np.diff(v[i * 10:i * 10 + 9], n=2, axis=0)
                                   for i in range(WINDOWS)])
    np.testing.assert_allclose(interior_by_window.reshape(-1, len(indices), 3), j[~seam_jerk])
    speed = np.linalg.norm(v, axis=-1)
    return {
        "interior_jerk_component_rms_deg_per_frame3": rms(j[~seam_jerk]),
        "seam_jerk_component_rms_deg_per_frame3": rms(j[seam_jerk]),
        "interior_jerk_vector_p95_deg_per_frame3": float(np.percentile(np.linalg.norm(j[~seam_jerk], axis=-1), 95)),
        "seam_jerk_vector_p95_deg_per_frame3": float(np.percentile(np.linalg.norm(j[seam_jerk], axis=-1), 95)),
        "interior_speed_component_rms_deg_per_frame": rms(v[~seam_velocity]),
        "seam_step_vector_p95_deg_per_frame": float(np.percentile(speed[seam_velocity], 95)),
        "seam_step_vector_max_deg_per_frame": float(np.max(speed[seam_velocity])),
    }


def aggregate(chains):
    result = {}
    for group in GROUPS:
        values = [entry["groups"][group] for entry in chains]
        first = values[0]
        result[group] = {}
        for key in first:
            if isinstance(first[key], dict):
                result[group][key] = {band: float(np.mean([v[key][band] for v in values]))
                                      for band in first[key]}
            else:
                result[group][key] = float(np.mean([v[key] for v in values]))
    return result


def main():
    verify_existing = sys.argv[1:] == ["--verify-existing"]
    if sys.argv[1:] and not verify_existing:
        raise ValueError("Only --verify-existing is supported")
    if OUT.exists() and not verify_existing:
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    if verify_existing and not OUT.exists():
        raise FileNotFoundError(OUT)
    val = ROOT / "data/BEAT/beat_cache" / CACHE / "val"
    train = ROOT / "data/BEAT/beat_cache" / CACHE / "train"
    cache = val / "bvh_rot_cache_len34_stride10"
    manifest = json.loads((cache / "motion_manifest.json").read_text())
    assert manifest["cache_id"] == "95337d7cf22c4b16b4a7c3906ad40658"
    assert manifest["sample_count"] == 4609 and manifest["gesture_layout"] == "beat_spine_neck_141_canonical_v1"
    assert validate_axis_angle_stats(train) == validate_axis_angle_stats(val) == manifest["axis_angle_stats_id"]
    mean = np.load(train / "axis_angle_mean.npy")
    std = np.maximum(np.load(train / "axis_angle_std.npy"), .01)
    assert mean.shape == std.shape == (141,) and np.isfinite(mean).all() and np.isfinite(std).all()
    assert not any(start < old + 20 and old < start + 20
                   for start in STARTS for old in (0, 1000, 2000, 3000, 4000, 500, 1500, 2500, 3500))
    env = lmdb.open(str(cache), readonly=True, lock=False, readahead=False)
    chains = []
    try:
        with env.begin() as txn:
            for start in STARTS:
                rows = [load_row(txn, i) for i in range(start, start + WINDOWS)]
                assert all(consecutive(a, b) for a, b in zip(rows, rows[1:]))
                normalized = np.concatenate([row["motion"][COMMIT] for row in rows])
                assert normalized.shape == (200, 141)
                matrices = axis_angle_rotations(normalized, mean, std)
                assert np.isfinite(matrices).all()
                groups = {}
                for name, indices in GROUPS.items():
                    groups[name] = {**metrics(matrices, indices), **derivative_groups(matrices, indices)}
                joints = {name: {**metrics(matrices, (i,)), **derivative_groups(matrices, (i,))}
                          for i, name in enumerate(NAMES)}
                chains.append({"start": start, "person": str(rows[0]["person"]),
                               "groups": groups, "joints": joints})
    finally:
        env.close()
    report = {
        "status": "OUTCOME_BLIND_VALIDATION_GT_PHYSICAL_BASELINE_ONLY",
        "cache": CACHE, "cache_id": manifest["cache_id"],
        "axis_angle_stats_id": manifest["axis_angle_stats_id"],
        "chain_starts": STARTS, "windows_per_chain": WINDOWS,
        "frames_per_chain": 200, "fps": 15,
        "committed_slice_per_window": [20, 30],
        "group_joints": {name: [NAMES[i] for i in indices] for name, indices in GROUPS.items()},
        "derivative_definition": "Interior jerk uses 3-frame angular-velocity second differences fully inside one 10-frame commit; seam jerk is any such difference spanning a 10-frame boundary. SO(3) relative log velocity is degrees/frame.",
        "spectrum_definition": "Centered local SO(3) velocity vector FFT on 199 steps per 200-frame chain; 0-1, 1-3, 3-7.5 Hz one-sided Parseval bands.",
        "models_loaded": False, "candidate_outputs_read": False, "training_updates": 0,
        "means_across_four_chains": aggregate(chains), "chains": chains,
        "limitations": [
            "Four chains are outcome-blind relative to E-036/E-038, but are not proven speaker/session independent.",
            "GT is one plausible gesture realization, not the unique target for speech.",
            "Frequencies are coarse with 200 frames and describe local joint rotation velocity, not visual or semantic naturalness.",
        ],
    }
    if verify_existing:
        assert json.loads(OUT.read_text(encoding="utf-8")) == json.loads(json.dumps(report))
    else:
        OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {name: {key: value[key] for key in (
        "velocity_component_rms_deg_per_frame", "jerk_component_rms_deg_per_frame3",
        "velocity_high_band_rms_deg_per_frame", "velocity_high_band_share",
        "interior_jerk_component_rms_deg_per_frame3", "seam_jerk_component_rms_deg_per_frame3")}
        for name, value in report["means_across_four_chains"].items()
        if name in ("arm8", "fingers36", "torso3")}
    print(json.dumps({"status": report["status"], "verify_existing": verify_existing,
                      "summary": summary, "path": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
