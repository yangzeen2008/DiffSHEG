"""E120: held-out clip input-gate analysis for a causal brow-history estimator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "brow_state_reconstruct_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def metrics(pred: np.ndarray, gt: np.ndarray, *, preclip: np.ndarray | None = None) -> dict:
    assert pred.shape == gt.shape and pred.shape[-2:] == (20, 5)
    error = pred-gt
    bias = error.mean(axis=-2, keepdims=True)
    centered_pred = pred-pred.mean(axis=-2, keepdims=True)
    centered_gt = gt-gt.mean(axis=-2, keepdims=True)
    dp = np.diff(pred, n=3, axis=-2)
    dg = np.diff(gt, n=3, axis=-2)
    return {"history_rmse": rms(error), "history_mean_error_rms": rms(bias),
            "history_centered_shape_error_rms": rms(error-bias),
            "history_matched_jerk_error_rms": rms(dp-dg),
            "history_centered_amplitude_ratio_to_gt": rms(centered_pred)/rms(centered_gt),
            "preclip_out_of_range_fraction": float(np.mean((preclip < 0) | (preclip > 1))) if preclip is not None else None}


def main() -> None:
    p, fit, run = (read(OUT / name) for name in ("protocol.json", "fit.json", "run.json"))
    assert p["experiment"] == "E120" and not (OUT / "summary.json").exists()
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert fit["status"] == "FITTED_FROZEN_BEFORE_CHECK_OUTPUT" and fit["ridge_fits"] == 1
    assert digest(OUT / "estimator.npz") == fit["estimator_sha256"]
    assert run["status"] == "COMPLETE_PENDING_ANALYSIS" and run["new_batched_calls"] == 16
    assert run["model_unchanged"] and run["main_model_updates"] == 0
    assert digest(OUT / "check_rollouts.npz") == run["check_rollouts_sha256"]
    with np.load(OUT / "estimator.npz", allow_pickle=False) as bank:
        mux, muy, scale, weight, gain = (bank[k] for k in ("mux", "muy", "scale", "weight", "shape_gain"))
        face_mean, face_std = bank["face_mean"], bank["face_std"]
    with np.load(OUT / "check_rollouts.npz", allow_pickle=False) as bank:
        generated, target, mel, speaker = (bank[k] for k in ("generated", "target", "mel", "speaker"))
        np.testing.assert_array_equal(face_mean, bank["face_mean"][:5])
        np.testing.assert_array_equal(face_std, bank["face_std"][:5])
    assert generated.shape == target.shape == (4, 16, 34, 192)
    assert mel.shape == (4, 16, 34, 128) and speaker.shape == (4, 16, 1)
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    raw = generated[:, :-1, 10:30, 141:146].astype(np.float64)*face_std+face_mean
    gt = target[:, 1:, :20, 141:146].astype(np.float64)*face_std+face_mean
    audio = mel[:, 1:, :20].astype(np.float64).mean(axis=2)
    sp = speaker[:, 1:, 0].astype(int)
    np.testing.assert_array_equal(sp, np.array([x["speaker"] for x in p["selected_check_clips"]])[:, None]+np.zeros((4, 15), dtype=int))
    raw_mean = raw.mean(axis=2)
    x = np.concatenate((raw_mean, audio), axis=-1)
    assert x.shape == (4, 15, 133)
    predicted_mean = muy[sp]+((x-mux[sp])/scale/np.sqrt(133))@weight
    preclip = predicted_mean[:, :, None, :]+gain*(raw-raw_mean[:, :, None, :])
    corrected = np.clip(preclip, 0, 1)
    speaker_constant = np.broadcast_to(muy[sp][:, :, None, :], raw.shape).copy()
    variants = {"raw_generated": raw, "speaker_constant": speaker_constant,
                "fixed_estimator": corrected}
    pooled = {name: metrics(value, gt, preclip=preclip if name == "fixed_estimator" else None)
              for name, value in variants.items()}
    selected = p["selected_check_clips"]
    by_clip = [{"clip": item["clip"], "speaker": item["speaker"],
                "conditions": {name: metrics(value[ci], gt[ci], preclip=preclip[ci] if name == "fixed_estimator" else None)
                               for name, value in variants.items()}}
               for ci, item in enumerate(selected)]
    raw_metric, candidate = pooled["raw_generated"], pooled["fixed_estimator"]
    checks = {
        "pooled_mean_error_down_at_least_10pct": candidate["history_mean_error_rms"] <= .9*raw_metric["history_mean_error_rms"],
        "pooled_centered_shape_error_down_at_least_10pct": candidate["history_centered_shape_error_rms"] <= .9*raw_metric["history_centered_shape_error_rms"],
        "pooled_matched_history_jerk_error_lower": candidate["history_matched_jerk_error_rms"] < raw_metric["history_matched_jerk_error_rms"],
        "at_least_3_of_4_clip_history_rmse_lower": sum(
            row["conditions"]["fixed_estimator"]["history_rmse"] < row["conditions"]["raw_generated"]["history_rmse"]
            for row in by_clip) >= 3,
        "every_clip_centered_amplitude_no_farther_from_gt": all(
            abs(row["conditions"]["fixed_estimator"]["history_centered_amplitude_ratio_to_gt"]-1) <=
            abs(row["conditions"]["raw_generated"]["history_centered_amplitude_ratio_to_gt"]-1)
            for row in by_clip),
        "preclip_out_of_range_at_most_5pct": candidate["preclip_out_of_range_fraction"] <= .05,
    }
    checks["input_gate_passed"] = all(checks.values())
    np.savez_compressed(OUT / "predictions.npz", raw=raw, target=gt, corrected=corrected,
                        preclip=preclip, speaker_constant=speaker_constant)
    write(OUT / "summary.json", {
        "status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
        "fit_clips": 12, "check_clips": 4, "check_overlapping_windows": 60,
        "pooled": pooled, "by_clip": by_clip, "input_gate": checks,
        "shape_gain": gain.tolist(), "ridge_fits": 1,
        "new_model_batched_calls": 16, "main_model_updates": 0,
        "predictions_sha256": digest(OUT / "predictions.npz"),
        "analysis_script_sha256": digest(Path(__file__)), "limits": p["limits"]})
    print(json.dumps({"pooled": pooled, "by_clip": by_clip, "input_gate": checks}, indent=2))


if __name__ == "__main__":
    main()
