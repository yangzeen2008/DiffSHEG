"""E117: frozen facial-prefix oracle dose-response, on the E114 local windows."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets"))
from analyze_v5_solver_steps import metrics, rms

BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E114 = BASE / "causal_brow_state_screen_v1"
E115 = BASE / "solver_steps_brow_v1"
E116 = BASE / "prefix_oracle_groups_v1"
OUT = BASE / "face_prefix_dose_v1"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
OFFSETS = (1, 5, 10, 15)
DOSES = (0., .25, .5, .75, 1.)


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


def main() -> None:
    protocol = read(OUT / "protocol.json")
    run = read(OUT / "run.json")
    assert protocol["experiment"] == "E117"
    assert tuple(protocol["offsets"]) == OFFSETS
    assert tuple(protocol["new_doses"]) == DOSES[1:-1]
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert run["status"] == "COMPLETE_PENDING_ANALYSIS"
    assert run["new_batched_calls"] == 12 and run["parameter_updates"] == 0 and run["model_unchanged"]
    assert digest(OUT / "dose_outputs.npz") == run["dose_outputs_sha256"]
    assert not (OUT / "summary.json").exists()
    with np.load(OUT / "dose_outputs.npz", allow_pickle=False) as bank:
        new = bank["output"]
        np.testing.assert_array_equal(bank["offsets"], OFFSETS)
        np.testing.assert_array_equal(bank["doses"], DOSES[1:-1])
    with np.load(E115 / "paired_outputs.npz", allow_pickle=False) as bank:
        baseline = bank["output"][:, 0]
    with np.load(E116 / "oracle_outputs.npz", allow_pickle=False) as bank:
        full_face = bank["output"][:, 0]
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
        archived, target = bank["generated"], bank["target"]
        face_mean, face_std = bank["face_mean"], bank["face_std"]
    assert new.shape == (4, 3, 12, 34, 192)
    assert baseline.shape == full_face.shape == (4, 12, 34, 192)
    gt = target[:, list(OFFSETS)].transpose(1, 0, 2, 3)
    arrays = np.stack((baseline, new[:, 0], new[:, 1], new[:, 2], full_face), axis=0)
    selected = read(E114 / "protocol.json")["selected_clips"]
    assert len(selected) == 12
    for oi, offset in enumerate(OFFSETS):
        old = archived[:, offset - 1, 10:30]
        truth = target[:, offset, :20]
        np.testing.assert_allclose(baseline[oi, :, :20], old, atol=1e-6, rtol=0)
        for di, dose in enumerate(DOSES):
            np.testing.assert_array_equal(arrays[di, oi, :, :20, :141], old[..., :141])
            expected = old[..., 141:] + np.float32(dose) * (truth[..., 141:] - old[..., 141:])
            np.testing.assert_allclose(arrays[di, oi, :, :20, 141:], expected, atol=2e-6, rtol=0)
    aa_mean = np.load(CACHE / "axis_angle_mean.npy", allow_pickle=False).astype(np.float64)
    aa_std = np.maximum(np.load(CACHE / "axis_angle_std.npy", allow_pickle=False).astype(np.float64), .01)
    pooled = {str(dose): metrics(arrays[di], gt, face_mean, face_std, aa_mean, aa_std, baseline)
              for di, dose in enumerate(DOSES)}
    old_summary = read(E116 / "summary.json")["pooled"]
    for label, dose in (("generated", 0.), ("gt_face", 1.)):
        for key in ("brow_commit_rmse", "entry_brow_matched_jerk_error_rms", "interior_brow_matched_jerk_error_rms", "so3_gt_mean_deg"):
            np.testing.assert_allclose(pooled[str(dose)][key], old_summary[label][key], atol=1e-12, rtol=0)
    by_clip = []
    for ci, item in enumerate(selected):
        by_clip.append({"clip": item["clip"], "speaker": item["speaker"], "prior_split": item["split"],
                        "doses": {str(dose): metrics(arrays[di, :, ci], gt[:, ci], face_mean, face_std,
                                                      aa_mean, aa_std, baseline[:, ci])
                                  for di, dose in enumerate(DOSES)}})
    windows = []
    for oi, offset in enumerate(OFFSETS):
        for ci, item in enumerate(selected):
            windows.append({"clip": item["clip"], "offset": offset,
                            "doses": {str(dose): metrics(arrays[di, oi, ci], gt[oi, ci], face_mean, face_std,
                                                          aa_mean, aa_std, baseline[oi, ci])
                                      for di, dose in enumerate(DOSES)}})
    input_gap = {}
    for di, dose in enumerate(DOSES):
        diff = arrays[di, :, :, :20, 141:146].astype(np.float64) - gt[..., :20, 141:146].astype(np.float64)
        input_gap[str(dose)] = rms(diff * face_std[:5])
    keys = ("brow_commit_rmse", "entry_brow_matched_jerk_error_rms", "interior_brow_matched_jerk_error_rms")
    monotone = {key: all(pooled[str(DOSES[i+1])][key] <= pooled[str(DOSES[i])][key] + 1e-12
                         for i in range(len(DOSES)-1)) for key in keys}
    base = pooled["0.0"]
    gate = {}
    paired_counts = {}
    for dose in DOSES[1:-1]:
        label = str(dose)
        current = pooled[label]
        checks = {
            "pooled_brow_rmse_lower": current["brow_commit_rmse"] < base["brow_commit_rmse"],
            "pooled_entry_matched_jerk_error_lower": current["entry_brow_matched_jerk_error_rms"] < base["entry_brow_matched_jerk_error_rms"],
            "pooled_interior_matched_jerk_error_lower": current["interior_brow_matched_jerk_error_rms"] < base["interior_brow_matched_jerk_error_rms"],
            "every_clip_amplitude_no_farther_from_gt": all(
                abs(row["doses"][label]["brow_within_window_amplitude_ratio"] - 1) <=
                abs(row["doses"]["0.0"]["brow_within_window_amplitude_ratio"] - 1)
                for row in by_clip),
            "so3_gt_mean_error_not_worse": current["so3_gt_mean_deg"] <= base["so3_gt_mean_deg"],
        }
        checks["future_estimator_study_gate"] = all(checks.values())
        gate[label] = checks
        paired_counts[label] = {key: sum(row["doses"][label][key] < row["doses"]["0.0"][key]
                                          for row in windows) for key in keys}
    write(OUT / "summary.json", {
        "status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
        "doses": DOSES, "n_clips": 12, "n_local_windows_per_dose": 48,
        "committed_frames_per_dose": 480, "input_brow5_history_gap_rms": input_gap,
        "pooled": pooled, "by_clip": by_clip, "windows": windows,
        "pooled_monotone_nonincreasing": monotone, "gate": gate,
        "paired_window_improvement_counts": paired_counts,
        "new_batched_calls": 12, "main_model_updates": 0,
        "analysis_script_sha256": digest(Path(__file__)), "limits": protocol["limits"],
    })
    print(json.dumps({"pooled": {key: {m: v for m, v in row.items() if m in keys}
                                 for key, row in pooled.items()}, "monotone": monotone,
                      "gate": gate, "paired_counts": paired_counts}, indent=2))


if __name__ == "__main__":
    main()
