"""Independent prefix, derivative, rotation, and gate checks for E117."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E114 = BASE / "causal_brow_state_screen_v1"
E115 = BASE / "solver_steps_brow_v1"
E116 = BASE / "prefix_oracle_groups_v1"
OUT = BASE / "face_prefix_dose_v1"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
DOSES = (0., .25, .5, .75, 1.)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def quat_angle_deg(a: np.ndarray, b: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    av = (a[..., :141].astype(np.float64)*std+mean).reshape(-1, 3)
    bv = (b[..., :141].astype(np.float64)*std+mean).reshape(-1, 3)
    qa = Rotation.from_rotvec(av).as_quat()
    qb = Rotation.from_rotvec(bv).as_quat()
    dot = np.abs(np.sum(qa*qb, axis=1))
    return np.rad2deg(2*np.arccos(np.clip(dot, -1, 1))).reshape(a.shape[:-1]+(47,))


def main() -> None:
    p, s, run = (read(OUT / name) for name in ("protocol.json", "summary.json", "run.json"))
    assert s["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert tuple(s["doses"]) == DOSES
    assert run["new_batched_calls"] == 12 and run["parameter_updates"] == 0 and run["model_unchanged"]
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert digest(OUT / "dose_outputs.npz") == run["dose_outputs_sha256"]
    assert digest(ROOT / "assets/analyze_v5_face_prefix_dose.py") == s["analysis_script_sha256"]
    with np.load(OUT / "dose_outputs.npz", allow_pickle=False) as bank:
        new = bank["output"]
        assert bank["offsets"].tolist() == [1, 5, 10, 15]
        assert bank["doses"].tolist() == list(DOSES[1:-1])
    with np.load(E115 / "paired_outputs.npz", allow_pickle=False) as bank:
        baseline = bank["output"][:, 0]
    with np.load(E116 / "oracle_outputs.npz", allow_pickle=False) as bank:
        full = bank["output"][:, 0]
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
        generated, target = bank["generated"], bank["target"]
        face_mean, face_std = bank["face_mean"][:5], bank["face_std"][:5]
    assert new.shape == (4, 3, 12, 34, 192)
    gt = target[:, [1, 5, 10, 15]].transpose(1, 0, 2, 3)
    arrays = (baseline, new[:, 0], new[:, 1], new[:, 2], full)
    for oi, offset in enumerate((1, 5, 10, 15)):
        old = generated[:, offset-1, 10:30]
        truth = target[:, offset, :20]
        np.testing.assert_array_equal(full[oi, :, :20, 141:], truth[..., 141:])
        np.testing.assert_allclose(baseline[oi, :, :20], old, atol=1e-6, rtol=0)
        for dose, arr in zip(DOSES, arrays):
            np.testing.assert_array_equal(arr[oi, :, :20, :141], old[..., :141])
            actual_face = arr[oi, :, :20, 141:].astype(np.float64)
            expected_face = old[..., 141:].astype(np.float64) + dose*(truth[..., 141:].astype(np.float64)-old[..., 141:].astype(np.float64))
            np.testing.assert_allclose(actual_face, expected_face, atol=2e-6, rtol=0)
    aa_mean = np.load(CACHE / "axis_angle_mean.npy", allow_pickle=False)
    aa_std = np.maximum(np.load(CACHE / "axis_angle_std.npy", allow_pickle=False), .01)
    for dose, pred in zip(DOSES, arrays):
        label = str(dose)
        brow = pred[..., 141:146].astype(np.float64)*face_std+face_mean
        truth = gt[..., 141:146].astype(np.float64)*face_std+face_mean
        dp = brow[..., 3:, :] - 3*brow[..., 2:-1, :] + 3*brow[..., 1:-2, :] - brow[..., :-3, :]
        dg = truth[..., 3:, :] - 3*truth[..., 2:-1, :] + 3*truth[..., 1:-2, :] - truth[..., :-3, :]
        row = s["pooled"][label]
        np.testing.assert_allclose(row["brow_commit_rmse"], rms(brow[..., 20:30, :]-truth[..., 20:30, :]), atol=1e-12)
        for name, segment in (("entry", slice(17, 20)), ("interior", slice(20, 27))):
            np.testing.assert_allclose(row[name+"_brow_matched_jerk_error_rms"], rms(dp[..., segment, :]-dg[..., segment, :]), atol=1e-12)
        angles = quat_angle_deg(pred[..., 20:30, :], gt[..., 20:30, :], aa_mean, aa_std)
        np.testing.assert_allclose(row["so3_gt_mean_deg"], float(angles.mean()), atol=1e-6)
        np.testing.assert_allclose(row["so3_gt_p95_deg"], float(np.percentile(angles, 95)), atol=1e-6)
        input_brow = pred[..., :20, 141:146].astype(np.float64) - gt[..., :20, 141:146].astype(np.float64)
        np.testing.assert_allclose(s["input_brow5_history_gap_rms"][label], rms(input_brow*face_std), atol=1e-12)
    metrics = ("brow_commit_rmse", "entry_brow_matched_jerk_error_rms", "interior_brow_matched_jerk_error_rms")
    for key in metrics:
        values = [s["pooled"][str(d)][key] for d in DOSES]
        assert s["pooled_monotone_nonincreasing"][key] == all(y <= x+1e-12 for x, y in zip(values, values[1:]))
    base = s["pooled"]["0.0"]
    for dose in DOSES[1:-1]:
        label = str(dose)
        row, gate = s["pooled"][label], s["gate"][label]
        assert gate["pooled_brow_rmse_lower"] == (row["brow_commit_rmse"] < base["brow_commit_rmse"])
        assert gate["pooled_entry_matched_jerk_error_lower"] == (row["entry_brow_matched_jerk_error_rms"] < base["entry_brow_matched_jerk_error_rms"])
        assert gate["pooled_interior_matched_jerk_error_lower"] == (row["interior_brow_matched_jerk_error_rms"] < base["interior_brow_matched_jerk_error_rms"])
        assert gate["so3_gt_mean_error_not_worse"] == (row["so3_gt_mean_deg"] <= base["so3_gt_mean_deg"])
        assert gate["every_clip_amplitude_no_farther_from_gt"] == all(
            abs(clip["doses"][label]["brow_within_window_amplitude_ratio"]-1) <=
            abs(clip["doses"]["0.0"]["brow_within_window_amplitude_ratio"]-1)
            for clip in s["by_clip"])
        assert gate["future_estimator_study_gate"] == all(v for k, v in gate.items() if k != "future_estimator_study_gate")
        for key in metrics:
            assert s["paired_window_improvement_counts"][label][key] == sum(
                window["doses"][label][key] < window["doses"]["0.0"][key] for window in s["windows"])
    write(OUT / "verification.json", {"status": "PASS", "checks": [
        "frozen inputs and output hash", "all partial known-face interpolation and unchanged pose",
        "independent third-difference stencil", "quaternion SO3 error", "dose and diagnostic gate arithmetic"]})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_DESCRIPTIVE",
                                     "new_batched_calls": 12, "main_model_updates": 0,
                                     "summary_sha256": digest(OUT / "summary.json"),
                                     "verifier_sha256": digest(Path(__file__))})
    print("PASS E117", json.dumps({k: v["future_estimator_study_gate"] for k, v in s["gate"].items()}))


if __name__ == "__main__":
    main()
