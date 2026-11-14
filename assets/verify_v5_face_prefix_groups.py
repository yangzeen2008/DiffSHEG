"""Independent E118 prefix-mask, physical derivative, rotation and gate verification."""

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
OUT = BASE / "face_prefix_groups_v1"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
LABELS = ("generated", "gt_brow5", "gt_other46", "gt_face51")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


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
    p, run, s = (read(OUT / name) for name in ("protocol.json", "run.json", "summary.json"))
    assert s["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert tuple(s["conditions"]) == LABELS
    assert run["new_batched_calls"] == 8 and run["model_unchanged"] and run["parameter_updates"] == 0
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert digest(OUT / "component_outputs.npz") == run["component_outputs_sha256"]
    assert digest(ROOT / "assets/analyze_v5_face_prefix_groups.py") == s["analysis_script_sha256"]
    with np.load(OUT / "component_outputs.npz", allow_pickle=False) as bank:
        component = bank["output"]
        assert bank["conditions"].tolist() == list(LABELS[1:3])
        assert bank["offsets"].tolist() == [1, 5, 10, 15]
    with np.load(E115 / "paired_outputs.npz", allow_pickle=False) as bank:
        baseline = bank["output"][:, 0]
    with np.load(E116 / "oracle_outputs.npz", allow_pickle=False) as bank:
        full = bank["output"][:, 0]
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
        archived, target = bank["generated"], bank["target"]
        face_mean, face_std = bank["face_mean"][:5], bank["face_std"][:5]
    assert component.shape == (4, 2, 12, 34, 192)
    gt = target[:, [1, 5, 10, 15]].transpose(1, 0, 2, 3)
    variants = {"generated": baseline, "gt_brow5": component[:, 0],
                "gt_other46": component[:, 1], "gt_face51": full}
    for oi, offset in enumerate((1, 5, 10, 15)):
        old = archived[:, offset-1, 10:30]
        truth = target[:, offset, :20]
        for name, pred in variants.items():
            expected = old.copy()
            if name in ("gt_brow5", "gt_face51"):
                expected[..., 141:146] = truth[..., 141:146]
            if name in ("gt_other46", "gt_face51"):
                expected[..., 146:192] = truth[..., 146:192]
            np.testing.assert_allclose(pred[oi, :, :20], expected, atol=1e-6, rtol=0)
    aa_mean = np.load(CACHE / "axis_angle_mean.npy", allow_pickle=False)
    aa_std = np.maximum(np.load(CACHE / "axis_angle_std.npy", allow_pickle=False), .01)
    for name, pred in variants.items():
        brow = pred[..., 141:146].astype(np.float64)*face_std+face_mean
        truth = gt[..., 141:146].astype(np.float64)*face_std+face_mean
        dp = brow[..., 3:, :] - 3*brow[..., 2:-1, :] + 3*brow[..., 1:-2, :] - brow[..., :-3, :]
        dg = truth[..., 3:, :] - 3*truth[..., 2:-1, :] + 3*truth[..., 1:-2, :] - truth[..., :-3, :]
        row = s["pooled"][name]
        np.testing.assert_allclose(row["brow_commit_rmse"], rms(brow[..., 20:30, :]-truth[..., 20:30, :]), atol=1e-12)
        for segment_name, segment in (("entry", slice(17, 20)), ("interior", slice(20, 27))):
            np.testing.assert_allclose(row[segment_name+"_brow_matched_jerk_error_rms"],
                                       rms(dp[..., segment, :]-dg[..., segment, :]), atol=1e-12)
        angles = quat_angle_deg(pred[..., 20:30, :], gt[..., 20:30, :], aa_mean, aa_std)
        np.testing.assert_allclose(row["so3_gt_mean_deg"], float(angles.mean()), atol=1e-6)
        np.testing.assert_allclose(row["so3_gt_p95_deg"], float(np.percentile(angles, 95)), atol=1e-6)
    residual = full[..., 20:30, 141:192] - component[:, 0, ..., 20:30, 141:192] - component[:, 1, ..., 20:30, 141:192] + baseline[..., 20:30, 141:192]
    np.testing.assert_allclose(s["response"]["nonadditive_future_face51_normalized_rms"], rms(residual), atol=1e-12)
    base = s["pooled"]["generated"]
    for name in LABELS[1:]:
        row, gate = s["pooled"][name], s["gate"][name]
        assert gate["pooled_brow_rmse_lower"] == (row["brow_commit_rmse"] < base["brow_commit_rmse"])
        assert gate["pooled_entry_matched_jerk_error_lower"] == (row["entry_brow_matched_jerk_error_rms"] < base["entry_brow_matched_jerk_error_rms"])
        assert gate["pooled_interior_matched_jerk_error_lower"] == (row["interior_brow_matched_jerk_error_rms"] < base["interior_brow_matched_jerk_error_rms"])
        assert gate["so3_gt_mean_error_not_worse"] == (row["so3_gt_mean_deg"] <= base["so3_gt_mean_deg"])
        assert gate["every_clip_amplitude_no_farther_from_gt"] == all(
            abs(clip["conditions"][name]["brow_within_window_amplitude_ratio"]-1) <=
            abs(clip["conditions"]["generated"]["brow_within_window_amplitude_ratio"]-1)
            for clip in s["by_clip"])
        assert gate["future_estimator_study_gate"] == all(v for k, v in gate.items() if k != "future_estimator_study_gate")
    write(OUT / "verification.json", {"status": "PASS", "checks": [
        "frozen source/input/output hashes", "independent component prefix masks",
        "physical third-difference stencil", "quaternion SO3 error", "future response residual", "pooled gates"]})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_DESCRIPTIVE", "new_batched_calls": 8,
                                     "main_model_updates": 0, "summary_sha256": digest(OUT / "summary.json"),
                                     "verifier_sha256": digest(Path(__file__))})
    print("PASS E118", json.dumps({name: s["gate"][name]["future_estimator_study_gate"] for name in LABELS[1:]}))


if __name__ == "__main__":
    main()
