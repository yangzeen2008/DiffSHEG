"""Read-only, same-rotation-space audit of v5 prefix conditioning.

This compares archived self-rollout prefixes with the training context-noise
mechanism. It is descriptive, not a quality gate or a training proposal.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
ARMS = ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand")
_layout_spec = importlib.util.spec_from_file_location(
    "beat_bvh_layout_light", ROOT / "datasets/beat_bvh_layout.py"
)
_layout = importlib.util.module_from_spec(_layout_spec)
_layout_spec.loader.exec_module(_layout)
CANONICAL_SPINE_NECK_141_JOINTS = _layout.CANONICAL_SPINE_NECK_141_JOINTS


def load(root: Path) -> np.ndarray:
    files = sorted((root / "gesture").glob("*.npy"))
    if len(files) != 100:
        raise ValueError(f"Expected 100 archived windows: {root}")
    result = np.stack([np.load(path) for path in files]).astype(np.float64)
    if result.shape != (100, 34, 141) or not np.isfinite(result).all():
        raise ValueError(f"Unexpected archive shape/values: {result.shape}")
    return result


def matrices(euler_normalized: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    degrees = (euler_normalized * std + mean).reshape(-1, 47, 3)
    return Rotation.from_euler("XYZ", degrees.reshape(-1, 3), degrees=True).as_matrix().reshape(
        *euler_normalized.shape[:-1], 47, 3, 3
    )


def relative_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    relative = np.swapaxes(a, -1, -2) @ b
    return Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(
        *relative.shape[:-2], 3
    )


def metrics(vectors: np.ndarray, indices: np.ndarray) -> dict:
    v = np.rad2deg(vectors[:, :, indices])
    angles = np.linalg.norm(v, axis=-1)
    before, after = v[:, :-1], v[:, 1:]
    denominator = np.sqrt(np.square(before).sum() * np.square(after).sum())
    return {
        "rms_angle_deg": float(np.sqrt(np.square(angles).mean())),
        "median_angle_deg": float(np.median(angles)),
        "p95_angle_deg": float(np.percentile(angles, 95)),
        "lag1_vector_energy_correlation": float((before * after).sum() / denominator),
    }


def main() -> None:
    jobs = json.loads((OUT / "jobs.json").read_text(encoding="utf-8"))
    gt = load(Path(jobs[0]["root"]))
    pred = load(Path(jobs[1]["root"]))
    mean = np.load(CACHE / "bvh_rot/bvh_mean.npy").astype(np.float64)
    std = np.load(CACHE / "bvh_rot/bvh_std.npy").astype(np.float64)
    axis_std = np.maximum(np.load(CACHE / "axis_angle_std.npy").astype(np.float64), .01).reshape(47, 3)
    prior = json.loads((OUT / "prefix_exposure.json").read_text(encoding="utf-8"))
    starts = set(prior["chain_starts"])
    indices = np.array([i for i in range(100) if i not in starts], dtype=int)
    if len(indices) != 95 or prior["window_protocol"] != {"prefix": 20, "commit": 10, "lookahead": 4}:
        raise ValueError("Archived rollout protocol changed")
    if mean.shape != (141,) or std.shape != (141,):
        raise ValueError("Wrong Euler statistics")

    # The next 20 known frames must be the preceding window's committed [10:30].
    aligned_max = float(np.max(np.abs(pred[indices, :20] - pred[indices - 1, 10:30])))
    if aligned_max > 1e-3:
        raise ValueError(f"Known prefix is not prior committed output: {aligned_max}")
    gt_m = matrices(gt[indices, :20], mean, std)
    pred_m = matrices(pred[indices, :20], mean, std)
    error = relative_vectors(gt_m, pred_m)
    arm = np.array([CANONICAL_SPINE_NECK_141_JOINTS.index(name) for name in ARMS])
    all_joints = np.arange(47)
    observed = {"arms": metrics(error, arm), "all_joints": metrics(error, all_joints)}

    # Match training's additive N(0, .02^2) noise in normalized axis-angle,
    # then compare in the *same* physical SO(3) space as the archived output.
    raw_gt = Rotation.from_matrix(gt_m.reshape(-1, 3, 3)).as_rotvec().reshape(95, 20, 47, 3)
    simulated = []
    for seed in (1234, 2468, 8191, 16381):
        rng = np.random.default_rng(seed)
        noisy = raw_gt + rng.normal(0.0, .02, raw_gt.shape) * axis_std
        noisy_m = Rotation.from_rotvec(noisy.reshape(-1, 3)).as_matrix().reshape(gt_m.shape)
        vectors = relative_vectors(gt_m, noisy_m)
        simulated.append({"seed": seed, "arms": metrics(vectors, arm),
                          "all_joints": metrics(vectors, all_joints)})

    checkpoint = OUT / "checkpoint_audit.json"
    audit = json.loads(checkpoint.read_text(encoding="utf-8"))
    report = {
        "status": "DESCRIPTIVE_ONLY",
        "checkpoint_sha256": next(item["sha256"] for item in audit["files"] if item["name"] == "ckpt_e004.tar"),
        "archive_windows": 100,
        "conditioned_windows": len(indices),
        "physical_prefix_frames_per_window": 20,
        "prior_commit_euler_normalized_max_abs_difference": aligned_max,
        "observed_prediction_to_gt": observed,
        "training_noise_std_in_normalized_axis_angle": .02,
        "simulated_training_context_noise": simulated,
        "input_sha256": {"gt_gesture": hashlib.sha256(gt.tobytes()).hexdigest(),
                         "pred_gesture": hashlib.sha256(pred.tobytes()).hexdigest()},
        "scope": "Repeated overlapping validation windows; not independent samples. GT is not the sole plausible gesture. Descriptive condition shift, not jitter causality or a recommended noise scale.",
    }
    path = OUT / "prefix_physical_distribution_v1.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
