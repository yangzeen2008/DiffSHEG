"""E116: evaluate fixed-prefix face/pose oracle counterfactuals."""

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
OUT = BASE / "prefix_oracle_groups_v1"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
OFFSETS = (1, 5, 10, 15)
LABELS = ("generated", "gt_face", "gt_pose", "gt_all")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    p = read(OUT / "protocol.json")
    assert p["experiment"] == "E116"
    assert tuple(p["offsets"]) == OFFSETS and tuple(p["conditions"]) == LABELS[1:]
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    run = read(OUT / "run.json")
    assert run["status"] == "COMPLETE_PENDING_ANALYSIS" and run["model_unchanged"]
    assert run["new_batched_calls"] == 12 and run["parameter_updates"] == 0
    assert digest(OUT / "oracle_outputs.npz") == run["oracle_outputs_sha256"]
    assert not (OUT / "summary.json").exists()
    with np.load(OUT / "oracle_outputs.npz", allow_pickle=False) as bank:
        oracle = bank["output"]
        np.testing.assert_array_equal(bank["offsets"], OFFSETS)
        np.testing.assert_array_equal(bank["conditions"], LABELS[1:])
    with np.load(E115 / "paired_outputs.npz", allow_pickle=False) as bank:
        baseline = bank["output"][:, 0]
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
        generated, target = bank["generated"], bank["target"]
        face_mean, face_std = bank["face_mean"], bank["face_std"]
    assert oracle.shape == (4, 3, 12, 34, 192)
    assert baseline.shape == (4, 12, 34, 192)
    gt = target[:, list(OFFSETS)].transpose(1, 0, 2, 3)
    for oi, offset in enumerate(OFFSETS):
        old = generated[:, offset-1, 10:30]
        known_gt = target[:, offset, :20]
        np.testing.assert_allclose(baseline[oi, :, :20], old, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(oracle[oi, 0, :, :20, :141], old[..., :141])
        np.testing.assert_array_equal(oracle[oi, 0, :, :20, 141:], known_gt[..., 141:])
        np.testing.assert_array_equal(oracle[oi, 1, :, :20, :141], known_gt[..., :141])
        np.testing.assert_array_equal(oracle[oi, 1, :, :20, 141:], old[..., 141:])
        np.testing.assert_array_equal(oracle[oi, 2, :, :20], known_gt)
    aa_mean = np.load(CACHE / "axis_angle_mean.npy", allow_pickle=False).astype(np.float64)
    aa_std = np.maximum(np.load(CACHE / "axis_angle_std.npy", allow_pickle=False).astype(np.float64), .01)
    arrays = {"generated": baseline,
              **{name: oracle[:, i] for i, name in enumerate(LABELS[1:])}}
    pooled = {name: metrics(data, gt, face_mean, face_std, aa_mean, aa_std, baseline)
              for name, data in arrays.items()}
    selected = read(E114 / "protocol.json")["selected_clips"]
    by_clip = []
    for ci, item in enumerate(selected):
        by_clip.append({"clip": item["clip"], "speaker": item["speaker"],
                        "conditions": {name: metrics(data[:, ci], gt[:, ci], face_mean, face_std,
                                                     aa_mean, aa_std, baseline[:, ci])
                                       for name, data in arrays.items()}})
    windows = []
    for oi, offset in enumerate(OFFSETS):
        for ci, item in enumerate(selected):
            windows.append({"clip": item["clip"], "offset": offset,
                            "conditions": {name: metrics(data[oi, ci], gt[oi, ci], face_mean, face_std,
                                                          aa_mean, aa_std, baseline[oi, ci])
                                           for name, data in arrays.items()}})
    response = {}
    for name in LABELS[1:]:
        response[name] = {
            "all192_committed_normalized_rms_from_generated": rms(arrays[name][..., 20:30, :] - baseline[..., 20:30, :]),
            "brow5_committed_physical_rms_from_generated": rms((arrays[name][..., 20:30, 141:146].astype(np.float64) -
                                                                 baseline[..., 20:30, 141:146].astype(np.float64)) * face_std[:5]),
        }
    # The full oracle response is not assumed to equal the sum of separate branch responses.
    residual = arrays["gt_all"][..., 20:30, :] - arrays["gt_face"][..., 20:30, :] - arrays["gt_pose"][..., 20:30, :] + baseline[..., 20:30, :]
    response["nonadditive_residual_all192_normalized_rms"] = rms(residual)
    gate = {}
    base = pooled["generated"]
    for name in LABELS[1:]:
        current = pooled[name]
        checks = {
            "entry_matched_jerk_error_lower": current["entry_brow_matched_jerk_error_rms"] < base["entry_brow_matched_jerk_error_rms"],
            "interior_matched_jerk_error_lower": current["interior_brow_matched_jerk_error_rms"] < base["interior_brow_matched_jerk_error_rms"],
            "brow_rmse_lower": current["brow_commit_rmse"] < base["brow_commit_rmse"],
            "all_clip_amplitudes_not_farther_from_gt": all(
                abs(row["conditions"][name]["brow_within_window_amplitude_ratio"] - 1) <=
                abs(row["conditions"]["generated"]["brow_within_window_amplitude_ratio"] - 1)
                for row in by_clip),
            "so3_gt_mean_error_not_worse": current["so3_gt_mean_deg"] <= base["so3_gt_mean_deg"],
        }
        checks["mechanism_evidence_gate"] = all(checks.values())
        gate[name] = checks
    paired_counts = {name: {metric: sum(row["conditions"][name][metric] < row["conditions"]["generated"][metric]
                                       for row in windows)
                            for metric in ("brow_commit_rmse", "entry_brow_matched_jerk_error_rms",
                                           "interior_brow_matched_jerk_error_rms", "so3_gt_mean_deg")}
                     for name in LABELS[1:]}
    write(OUT / "summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                                 "n_clips": 12, "n_local_windows_per_condition": 48,
                                 "conditions": LABELS, "pooled": pooled, "by_clip": by_clip,
                                 "windows": windows, "response": response, "gate": gate,
                                 "paired_window_improvement_counts": paired_counts,
                                 "main_model_updates": 0, "new_batched_calls": 12,
                                 "analysis_script_sha256": digest(Path(__file__)),
                                 "limits": p["limits"]})
    print(json.dumps({"pooled": pooled, "response": response, "gate": gate,
                      "paired_counts": paired_counts}, indent=2))


if __name__ == "__main__":
    main()
