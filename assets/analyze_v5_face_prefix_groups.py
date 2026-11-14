"""E118: evaluate brow5 versus other46 GT-history component response."""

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
OUT = BASE / "face_prefix_groups_v1"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
LABELS = ("generated", "gt_brow5", "gt_other46", "gt_face51")
OFFSETS = (1, 5, 10, 15)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main() -> None:
    p, run = (read(OUT / name) for name in ("protocol.json", "run.json"))
    assert p["experiment"] == "E118" and tuple(p["new_conditions"]) == LABELS[1:3]
    assert tuple(p["offsets"]) == OFFSETS
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert run["status"] == "COMPLETE_PENDING_ANALYSIS" and run["new_batched_calls"] == 8
    assert run["model_unchanged"] and run["parameter_updates"] == 0
    assert digest(OUT / "component_outputs.npz") == run["component_outputs_sha256"]
    assert not (OUT / "summary.json").exists()
    with np.load(OUT / "component_outputs.npz", allow_pickle=False) as bank:
        components = bank["output"]
        np.testing.assert_array_equal(bank["offsets"], OFFSETS)
        np.testing.assert_array_equal(bank["conditions"], LABELS[1:3])
    with np.load(E115 / "paired_outputs.npz", allow_pickle=False) as bank:
        baseline = bank["output"][:, 0]
    with np.load(E116 / "oracle_outputs.npz", allow_pickle=False) as bank:
        full = bank["output"][:, 0]
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
        generated, target = bank["generated"], bank["target"]
        face_mean, face_std = bank["face_mean"], bank["face_std"]
    assert components.shape == (4, 2, 12, 34, 192)
    gt = target[:, list(OFFSETS)].transpose(1, 0, 2, 3)
    arrays = {"generated": baseline, "gt_brow5": components[:, 0],
              "gt_other46": components[:, 1], "gt_face51": full}
    for oi, offset in enumerate(OFFSETS):
        old = generated[:, offset-1, 10:30]
        truth = target[:, offset, :20]
        expected_brow = old.copy()
        expected_brow[..., 141:146] = truth[..., 141:146]
        expected_other = old.copy()
        expected_other[..., 146:192] = truth[..., 146:192]
        np.testing.assert_array_equal(components[oi, 0, :, :20], expected_brow)
        np.testing.assert_array_equal(components[oi, 1, :, :20], expected_other)
        np.testing.assert_allclose(baseline[oi, :, :20], old, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(full[oi, :, :20, :141], old[..., :141])
        np.testing.assert_array_equal(full[oi, :, :20, 141:], truth[..., 141:])
    aa_mean = np.load(CACHE / "axis_angle_mean.npy", allow_pickle=False).astype(np.float64)
    aa_std = np.maximum(np.load(CACHE / "axis_angle_std.npy", allow_pickle=False).astype(np.float64), .01)
    pooled = {name: metrics(value, gt, face_mean, face_std, aa_mean, aa_std, baseline)
              for name, value in arrays.items()}
    old_pooled = read(E116 / "summary.json")["pooled"]
    for current, previous in (("generated", "generated"), ("gt_face51", "gt_face")):
        for metric in ("brow_commit_rmse", "entry_brow_matched_jerk_error_rms",
                       "interior_brow_matched_jerk_error_rms", "so3_gt_mean_deg"):
            np.testing.assert_allclose(pooled[current][metric], old_pooled[previous][metric], atol=1e-12, rtol=0)
    selected = read(E114 / "protocol.json")["selected_clips"]
    by_clip = [{"clip": item["clip"], "speaker": item["speaker"], "prior_split": item["split"],
                "conditions": {name: metrics(value[:, ci], gt[:, ci], face_mean, face_std,
                                             aa_mean, aa_std, baseline[:, ci])
                               for name, value in arrays.items()}}
               for ci, item in enumerate(selected)]
    windows = [{"clip": item["clip"], "offset": offset,
                "conditions": {name: metrics(value[oi, ci], gt[oi, ci], face_mean, face_std,
                                             aa_mean, aa_std, baseline[oi, ci])
                               for name, value in arrays.items()}}
               for oi, offset in enumerate(OFFSETS) for ci, item in enumerate(selected)]
    future = slice(20, 30)
    response = {name: {
        "future_brow5_physical_delta_rms": rms((value[..., future, 141:146].astype(np.float64)-
                                                  baseline[..., future, 141:146].astype(np.float64))*face_std[:5]),
        "future_face51_normalized_delta_rms": rms(value[..., future, 141:192]-baseline[..., future, 141:192])}
        for name, value in arrays.items() if name != "generated"}
    residual = full[..., future, :] - components[:, 0, ..., future, :] - components[:, 1, ..., future, :] + baseline[..., future, :]
    response["nonadditive_future_face51_normalized_rms"] = rms(residual[..., 141:192])
    base = pooled["generated"]
    gate = {}
    paired_counts = {}
    key_metrics = ("brow_commit_rmse", "entry_brow_matched_jerk_error_rms",
                   "interior_brow_matched_jerk_error_rms", "so3_gt_mean_deg")
    for name in LABELS[1:]:
        row = pooled[name]
        checks = {
            "pooled_brow_rmse_lower": row["brow_commit_rmse"] < base["brow_commit_rmse"],
            "pooled_entry_matched_jerk_error_lower": row["entry_brow_matched_jerk_error_rms"] < base["entry_brow_matched_jerk_error_rms"],
            "pooled_interior_matched_jerk_error_lower": row["interior_brow_matched_jerk_error_rms"] < base["interior_brow_matched_jerk_error_rms"],
            "every_clip_amplitude_no_farther_from_gt": all(
                abs(clip["conditions"][name]["brow_within_window_amplitude_ratio"]-1) <=
                abs(clip["conditions"]["generated"]["brow_within_window_amplitude_ratio"]-1)
                for clip in by_clip),
            "so3_gt_mean_error_not_worse": row["so3_gt_mean_deg"] <= base["so3_gt_mean_deg"],
        }
        checks["future_estimator_study_gate"] = all(checks.values())
        gate[name] = checks
        paired_counts[name] = {key: sum(w["conditions"][name][key] < w["conditions"]["generated"][key]
                                        for w in windows) for key in key_metrics}
    write(OUT / "summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                                 "conditions": LABELS, "n_clips": 12, "n_local_windows_per_condition": 48,
                                 "pooled": pooled, "by_clip": by_clip, "windows": windows,
                                 "response": response, "gate": gate,
                                 "paired_window_improvement_counts": paired_counts,
                                 "new_batched_calls": 8, "main_model_updates": 0,
                                 "analysis_script_sha256": digest(Path(__file__)), "limits": p["limits"]})
    print(json.dumps({"pooled": pooled, "response": response, "gate": gate,
                      "paired_counts": paired_counts}, indent=2))


if __name__ == "__main__":
    main()
