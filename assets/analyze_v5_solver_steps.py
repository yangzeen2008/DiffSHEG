"""E115: physical brow derivatives and SO(3) fidelity for paired RK4 steps."""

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
STEPS = (50, 25, 100)
OFFSETS = (1, 5, 10, 15)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))


def rotation_error_deg(a: np.ndarray, b: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    assert a.shape == b.shape and a.shape[-1] == 192
    left = a[..., :141].astype(np.float64) * std + mean
    right = b[..., :141].astype(np.float64) * std + mean
    ra = Rotation.from_rotvec(left.reshape(-1, 3))
    rb = Rotation.from_rotvec(right.reshape(-1, 3))
    angle = np.rad2deg((ra.inv() * rb).magnitude())
    return angle.reshape(a.shape[:-1] + (47,))


def metrics(pred: np.ndarray, gt: np.ndarray, face_mean: np.ndarray, face_std: np.ndarray,
            aa_mean: np.ndarray, aa_std: np.ndarray, baseline: np.ndarray) -> dict:
    assert pred.shape == gt.shape == baseline.shape and pred.shape[-2:] == (34, 192)
    brow = pred[..., 141:146].astype(np.float64) * face_std[:5] + face_mean[:5]
    truth = gt[..., 141:146].astype(np.float64) * face_std[:5] + face_mean[:5]
    x, y = brow[..., 20:30, :], truth[..., 20:30, :]
    error = x-y
    bias = error.mean(axis=-2, keepdims=True)
    centered_x = x - x.mean(axis=-2, keepdims=True)
    centered_y = y - y.mean(axis=-2, keepdims=True)
    other = np.r_[0:141, 146:192]
    out = {"brow_commit_rmse": rms(error),
           "brow_mean_bias_rms": rms(bias),
           "brow_centered_error_rms": rms(error-bias),
           "brow_within_window_amplitude_ratio": rms(centered_x)/rms(centered_y),
           "other187_normalized_rmse": rms(pred[..., 20:30, other] - gt[..., 20:30, other]),
           "all192_normalized_delta_vs_50": rms(pred[..., 20:30, :] - baseline[..., 20:30, :])}
    d_pred = np.diff(brow, n=3, axis=-2)
    d_gt = np.diff(truth, n=3, axis=-2)
    for name, segment in (("entry", slice(17, 20)), ("interior", slice(20, 27))):
        v = d_pred[..., segment, :]
        t = d_gt[..., segment, :]
        out[f"{name}_brow_jerk_ratio_to_gt"] = rms(v)/rms(t)
        out[f"{name}_brow_matched_jerk_error_rms"] = rms(v-t)
        out[f"{name}_brow_jerk_pred_rms"] = rms(v)
        out[f"{name}_brow_jerk_gt_rms"] = rms(t)
    so3_gt = rotation_error_deg(pred[..., 20:30, :], gt[..., 20:30, :], aa_mean, aa_std)
    so3_delta = rotation_error_deg(pred[..., 20:30, :], baseline[..., 20:30, :], aa_mean, aa_std)
    out["so3_gt_mean_deg"] = float(so3_gt.mean())
    out["so3_gt_p95_deg"] = float(np.percentile(so3_gt, 95))
    out["so3_delta_vs_50_mean_deg"] = float(so3_delta.mean())
    out["so3_delta_vs_50_p95_deg"] = float(np.percentile(so3_delta, 95))
    return out


def main() -> None:
    p = read(OUT / "protocol.json")
    assert p["experiment"] == "E115"
    assert tuple(p["offsets"]) == OFFSETS and tuple(p["steps_order"]) == STEPS
    for group in ("source_hashes", "input_hashes"):
        for relative, expected in p[group].items():
            assert digest(ROOT / relative) == expected, relative
    run = read(OUT / "run.json")
    assert run["status"] == "COMPLETE_PENDING_ANALYSIS" and run["model_unchanged"]
    assert run["batched_calls"] == 12 and run["parameter_updates"] == 0
    assert digest(OUT / "paired_outputs.npz") == run["paired_outputs_sha256"]
    assert not (OUT / "summary.json").exists()
    with np.load(OUT / "paired_outputs.npz", allow_pickle=False) as bank:
        output = bank["output"]
        np.testing.assert_array_equal(bank["offsets"], OFFSETS)
        np.testing.assert_array_equal(bank["steps"], STEPS)
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
        archived = bank["generated"]
        target = bank["target"]
        face_mean, face_std = bank["face_mean"], bank["face_std"]
    assert output.shape == (4, 3, 12, 34, 192)
    gt = target[:, list(OFFSETS)].transpose(1, 0, 2, 3)
    baseline = archived[:, list(OFFSETS)].transpose(1, 0, 2, 3)
    np.testing.assert_allclose(output[:, 0], baseline, rtol=0, atol=1e-5)
    for oi, offset in enumerate(OFFSETS):
        for si in range(len(STEPS)):
            np.testing.assert_allclose(output[oi, si, :, :20], archived[:, offset-1, 10:30], rtol=0, atol=1e-6)
    aa_mean = np.load(CACHE / "axis_angle_mean.npy", allow_pickle=False).astype(np.float64)
    aa_std = np.maximum(np.load(CACHE / "axis_angle_std.npy", allow_pickle=False).astype(np.float64), .01)
    assert aa_mean.shape == aa_std.shape == (141,)
    pooled = {str(steps): metrics(output[:, si], gt, face_mean, face_std, aa_mean, aa_std, output[:, 0])
              for si, steps in enumerate(STEPS)}
    selected = read(E114 / "protocol.json")["selected_clips"]
    by_clip = []
    for ci, item in enumerate(selected):
        by_clip.append({"clip": item["clip"], "speaker": item["speaker"], "prior_split": item["split"],
                        "conditions": {str(steps): metrics(output[:, si, ci], gt[:, ci], face_mean, face_std,
                                                      aa_mean, aa_std, output[:, 0, ci])
                                       for si, steps in enumerate(STEPS)}})
    base = pooled["50"]
    fine = pooled["100"]
    coarse = pooled["25"]
    gate = {
        "fine_entry_matched_jerk_error_down_20pct": fine["entry_brow_matched_jerk_error_rms"] <= .8 * base["entry_brow_matched_jerk_error_rms"],
        "fine_interior_matched_jerk_error_down_20pct": fine["interior_brow_matched_jerk_error_rms"] <= .8 * base["interior_brow_matched_jerk_error_rms"],
        "fine_brow_rmse_not_worse": fine["brow_commit_rmse"] <= base["brow_commit_rmse"],
        "fine_amplitude_closer_to_gt_every_clip": all(
            abs(row["conditions"]["100"]["brow_within_window_amplitude_ratio"]-1) <=
            abs(row["conditions"]["50"]["brow_within_window_amplitude_ratio"]-1)
            for row in by_clip),
        "fine_so3_gt_mean_error_up_at_most_5pct": fine["so3_gt_mean_deg"] <= 1.05 * base["so3_gt_mean_deg"],
        "coarse_entry_jerk_error_opposite_direction": coarse["entry_brow_matched_jerk_error_rms"] > base["entry_brow_matched_jerk_error_rms"],
        "coarse_interior_jerk_error_opposite_direction": coarse["interior_brow_matched_jerk_error_rms"] > base["interior_brow_matched_jerk_error_rms"],
    }
    gate["serious_numerical_remedy"] = all(gate.values())
    windows = []
    for oi, offset in enumerate(OFFSETS):
        for ci, item in enumerate(selected):
            windows.append({"clip": item["clip"], "offset": offset,
                            "conditions": {str(steps): metrics(output[oi, si, ci], gt[oi, ci], face_mean, face_std,
                                                          aa_mean, aa_std, output[oi, 0, ci])
                                           for si, steps in enumerate(STEPS)}})
    write(OUT / "summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                                 "pooled": pooled, "by_clip": by_clip, "windows": windows, "gate": gate,
                                 "n_clips": 12, "n_local_windows": 48, "committed_frames_per_condition": 480,
                                 "main_model_updates": 0, "additional_batched_calls": 8,
                                 "analysis_script_sha256": digest(Path(__file__)),
                                 "limits": p["limits"]})
    print(json.dumps({"pooled": pooled, "gate": gate}, indent=2))


if __name__ == "__main__":
    main()
