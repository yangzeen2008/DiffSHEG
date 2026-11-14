"""Independent finite-difference and quaternion checks for E115."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "solver_steps_brow_v1"
E114 = BASE / "causal_brow_state_screen_v1"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def rotation_angle(a: np.ndarray, b: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    vec_a = (a[..., :141].astype(np.float64) * std + mean).reshape(-1, 3)
    vec_b = (b[..., :141].astype(np.float64) * std + mean).reshape(-1, 3)
    qa = Rotation.from_rotvec(vec_a).as_quat()
    qb = Rotation.from_rotvec(vec_b).as_quat()
    dot = np.abs(np.sum(qa * qb, axis=-1))
    return np.rad2deg(2 * np.arccos(np.clip(dot, -1, 1))).reshape(a.shape[:-1] + (47,))


def main() -> None:
    p, s, run = (read(OUT / name) for name in ("protocol.json", "summary.json", "run.json"))
    assert s["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert run["status"] == "COMPLETE_PENDING_ANALYSIS" and run["model_unchanged"]
    assert run["batched_calls"] == 12 and run["parameter_updates"] == 0
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert digest(OUT / "paired_outputs.npz") == run["paired_outputs_sha256"]
    assert digest(ROOT / "assets/analyze_v5_solver_steps.py") == s["analysis_script_sha256"]
    with np.load(OUT / "paired_outputs.npz", allow_pickle=False) as data:
        out = data["output"]
        offsets = data["offsets"].tolist()
        steps = data["steps"].tolist()
    assert offsets == [1, 5, 10, 15] and steps == [50, 25, 100]
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as data:
        original = data["generated"]
        target = data["target"]
        face_std = data["face_std"][:5]
        face_mean = data["face_mean"][:5]
    assert out.shape == (4, 3, 12, 34, 192)
    for j, offset in enumerate(offsets):
        np.testing.assert_allclose(out[j, 0], original[:, offset], rtol=0, atol=1e-5)
        for variant in range(3):
            np.testing.assert_allclose(out[j, variant, :, :20], original[:, offset-1, 10:30], rtol=0, atol=1e-6)
    truth = target[:, offsets].transpose(1, 0, 2, 3)
    aa_mean = np.load(CACHE / "axis_angle_mean.npy", allow_pickle=False).astype(np.float64)
    aa_std = np.maximum(np.load(CACHE / "axis_angle_std.npy", allow_pickle=False).astype(np.float64), .01)
    for si, step in enumerate(steps):
        pred = out[:, si]
        face = pred[..., 141:146].astype(np.float64) * face_std + face_mean
        gt_face = truth[..., 141:146].astype(np.float64) * face_std + face_mean
        # Explicit stencil has different implementation from np.diff(..., n=3).
        d = face[..., 3:, :] - 3*face[..., 2:-1, :] + 3*face[..., 1:-2, :] - face[..., :-3, :]
        g = gt_face[..., 3:, :] - 3*gt_face[..., 2:-1, :] + 3*gt_face[..., 1:-2, :] - gt_face[..., :-3, :]
        row = s["pooled"][str(step)]
        np.testing.assert_allclose(row["brow_commit_rmse"], rms(face[..., 20:30, :] - gt_face[..., 20:30, :]), atol=1e-12)
        for name, sl in (("entry", slice(17, 20)), ("interior", slice(20, 27))):
            np.testing.assert_allclose(row[name + "_brow_matched_jerk_error_rms"], rms(d[..., sl, :] - g[..., sl, :]), atol=1e-12)
            np.testing.assert_allclose(row[name + "_brow_jerk_ratio_to_gt"], rms(d[..., sl, :]) / rms(g[..., sl, :]), atol=1e-12)
        angle = rotation_angle(pred[..., 20:30, :], truth[..., 20:30, :], aa_mean, aa_std)
        delta = rotation_angle(pred[..., 20:30, :], out[:, 0, ..., 20:30, :], aa_mean, aa_std)
        np.testing.assert_allclose(row["so3_gt_mean_deg"], float(angle.mean()), atol=1e-6)
        np.testing.assert_allclose(row["so3_gt_p95_deg"], float(np.percentile(angle, 95)), atol=1e-6)
        np.testing.assert_allclose(row["so3_delta_vs_50_mean_deg"], float(delta.mean()), atol=1e-6)
    base, coarse, fine = (s["pooled"][str(n)] for n in (50, 25, 100))
    gate = s["gate"]
    assert gate["fine_entry_matched_jerk_error_down_20pct"] == (fine["entry_brow_matched_jerk_error_rms"] <= .8 * base["entry_brow_matched_jerk_error_rms"])
    assert gate["fine_interior_matched_jerk_error_down_20pct"] == (fine["interior_brow_matched_jerk_error_rms"] <= .8 * base["interior_brow_matched_jerk_error_rms"])
    assert gate["fine_brow_rmse_not_worse"] == (fine["brow_commit_rmse"] <= base["brow_commit_rmse"])
    assert gate["fine_so3_gt_mean_error_up_at_most_5pct"] == (fine["so3_gt_mean_deg"] <= 1.05 * base["so3_gt_mean_deg"])
    assert gate["coarse_entry_jerk_error_opposite_direction"] == (coarse["entry_brow_matched_jerk_error_rms"] > base["entry_brow_matched_jerk_error_rms"])
    assert gate["coarse_interior_jerk_error_opposite_direction"] == (coarse["interior_brow_matched_jerk_error_rms"] > base["interior_brow_matched_jerk_error_rms"])
    assert gate["serious_numerical_remedy"] == all(v for k, v in gate.items() if k != "serious_numerical_remedy")
    write(OUT / "verification.json", {"status": "PASS", "checks": ["frozen sources and inputs", "four exact baseline replays", "identical archived prefix", "explicit third-difference stencil", "quaternion SO3 angles", "predeclared pooled gates"]})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_DESCRIPTIVE",
                                    "serious_numerical_remedy": gate["serious_numerical_remedy"],
                                    "batched_calls": 12, "additional_batched_calls": 8,
                                    "main_model_updates": 0,
                                    "summary_sha256": digest(OUT / "summary.json"),
                                    "verifier_sha256": digest(Path(__file__))})
    print("PASS E115", json.dumps(gate))


if __name__ == "__main__":
    main()
