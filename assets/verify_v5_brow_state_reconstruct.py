"""Independent E120 no-leakage, ridge, prediction and input-gate checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E114 = BASE / "causal_brow_state_screen_v1"
E100 = BASE / "brow_train_target_feasibility_v1/protocol.json"
E102 = BASE / "audio_brow_baseline_v1/protocol.json"
OUT = BASE / "brow_state_reconstruct_v1"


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


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def checks_for(pred: np.ndarray, gt: np.ndarray) -> dict:
    error = pred-gt
    mean = error.mean(axis=2, keepdims=True)
    cp = pred-pred.mean(axis=2, keepdims=True)
    cg = gt-gt.mean(axis=2, keepdims=True)
    # Explicit stencil rather than np.diff(n=3).
    dp = pred[:, :, 3:]-3*pred[:, :, 2:-1]+3*pred[:, :, 1:-2]-pred[:, :, :-3]
    dg = gt[:, :, 3:]-3*gt[:, :, 2:-1]+3*gt[:, :, 1:-2]-gt[:, :, :-3]
    return {"history_rmse": rms(error), "history_mean_error_rms": rms(mean),
            "history_centered_shape_error_rms": rms(error-mean),
            "history_matched_jerk_error_rms": rms(dp-dg),
            "history_centered_amplitude_ratio_to_gt": rms(cp)/rms(cg)}


def main() -> None:
    p, fit, run, s = (read(OUT / name) for name in ("protocol.json", "fit.json", "run.json", "summary.json"))
    assert s["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert fit["status"] == "FITTED_FROZEN_BEFORE_CHECK_OUTPUT" and fit["ridge_fits"] == 1
    assert run["new_batched_calls"] == 16 and run["model_unchanged"] and run["main_model_updates"] == 0
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert digest(OUT / "estimator.npz") == fit["estimator_sha256"]
    assert digest(OUT / "check_rollouts.npz") == run["check_rollouts_sha256"]
    assert digest(OUT / "predictions.npz") == s["predictions_sha256"]
    assert digest(ROOT / "assets/analyze_v5_brow_state_reconstruct.py") == s["analysis_script_sha256"]
    fit_clips = {x["clip"] for x in read(E114 / "protocol.json")["selected_clips"]}
    old_clips = fit_clips | {x["clip"] for x in read(E100)["chains"]} | {x["clip"] for x in read(E102)["selected_clips"]}
    check_clips = {x["clip"] for x in p["selected_check_clips"]}
    assert len(check_clips) == 4 and not (check_clips & old_clips)
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as b:
        f_generated, f_target, f_mel = b["generated"], b["target"], b["mel"]
        f_speaker = b["speaker"][:, 0, 0].astype(int)
        mean, std = b["face_mean"][:5].astype(np.float64), b["face_std"][:5].astype(np.float64)
    with np.load(OUT / "estimator.npz", allow_pickle=False) as b:
        mux, muy, scale, saved_weight, saved_gain = (b[k] for k in ("mux", "muy", "scale", "weight", "shape_gain"))
    history = f_generated[:, :-1, 10:30, 141:146].astype(np.float64)*std+mean
    truth = f_target[:, 1:, :20, 141:146].astype(np.float64)*std+mean
    feature = np.concatenate((history.mean(axis=2), f_mel[:, 1:, :20].astype(np.float64).mean(axis=2)), axis=-1).reshape(180, 133)
    response = truth.mean(axis=2).reshape(180, 5)
    speaker = np.repeat(f_speaker, 15)
    expected_mux = np.stack([feature[speaker == sp].mean(axis=0) for sp in range(4)])
    expected_muy = np.stack([response[speaker == sp].mean(axis=0) for sp in range(4)])
    np.testing.assert_allclose(mux, expected_mux, atol=1e-12, rtol=0)
    np.testing.assert_allclose(muy, expected_muy, atol=1e-12, rtol=0)
    xc = feature-mux[speaker]
    expected_scale = np.sqrt(np.mean(xc**2, axis=0))
    expected_scale[expected_scale < 1e-6] = 1
    np.testing.assert_allclose(scale, expected_scale, atol=1e-12, rtol=0)
    z = xc/scale/np.sqrt(133)
    yc = response-muy[speaker]
    primal = np.linalg.solve(z.T@z+180*.01*np.eye(133), z.T@yc)
    np.testing.assert_allclose(saved_weight, primal, atol=1e-9, rtol=0)
    ch = history-history.mean(axis=2, keepdims=True)
    ct = truth-truth.mean(axis=2, keepdims=True)
    gain = np.clip(np.sum(ch*ct, axis=(0, 1, 2))/np.sum(ch*ch, axis=(0, 1, 2)), 0, 2)
    np.testing.assert_allclose(saved_gain, gain, atol=1e-12, rtol=0)
    with np.load(OUT / "check_rollouts.npz", allow_pickle=False) as b:
        generated, target, mel, ids = (b[k] for k in ("generated", "target", "mel", "speaker"))
    with np.load(OUT / "predictions.npz", allow_pickle=False) as b:
        raw, gt, corrected, preclip = (b[k] for k in ("raw", "target", "corrected", "preclip"))
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    expected_raw = generated[:, :-1, 10:30, 141:146].astype(np.float64)*std+mean
    expected_gt = target[:, 1:, :20, 141:146].astype(np.float64)*std+mean
    np.testing.assert_array_equal(raw, expected_raw)
    np.testing.assert_array_equal(gt, expected_gt)
    sp = ids[:, 1:, 0].astype(int)
    check_x = np.concatenate((raw.mean(axis=2), mel[:, 1:, :20].astype(np.float64).mean(axis=2)), axis=-1)
    pred_mean = muy[sp]+((check_x-mux[sp])/scale/np.sqrt(133))@primal
    independent_preclip = pred_mean[:, :, None, :]+gain*(raw-raw.mean(axis=2, keepdims=True))
    np.testing.assert_allclose(preclip, independent_preclip, atol=1e-9, rtol=0)
    np.testing.assert_allclose(corrected, np.clip(independent_preclip, 0, 1), atol=1e-9, rtol=0)
    for name, pred in (("raw_generated", raw), ("fixed_estimator", corrected)):
        calculated = checks_for(pred, gt)
        for metric, actual in calculated.items():
            np.testing.assert_allclose(s["pooled"][name][metric], actual, atol=1e-12, rtol=0)
    gate = s["input_gate"]
    baseline, candidate = s["pooled"]["raw_generated"], s["pooled"]["fixed_estimator"]
    assert gate["pooled_mean_error_down_at_least_10pct"] == (candidate["history_mean_error_rms"] <= .9*baseline["history_mean_error_rms"])
    assert gate["pooled_centered_shape_error_down_at_least_10pct"] == (candidate["history_centered_shape_error_rms"] <= .9*baseline["history_centered_shape_error_rms"])
    assert gate["pooled_matched_history_jerk_error_lower"] == (candidate["history_matched_jerk_error_rms"] < baseline["history_matched_jerk_error_rms"])
    assert gate["at_least_3_of_4_clip_history_rmse_lower"] == (sum(
        c["conditions"]["fixed_estimator"]["history_rmse"] < c["conditions"]["raw_generated"]["history_rmse"]
        for c in s["by_clip"]) >= 3)
    assert gate["every_clip_centered_amplitude_no_farther_from_gt"] == all(
        abs(c["conditions"]["fixed_estimator"]["history_centered_amplitude_ratio_to_gt"]-1) <=
        abs(c["conditions"]["raw_generated"]["history_centered_amplitude_ratio_to_gt"]-1)
        for c in s["by_clip"])
    assert gate["preclip_out_of_range_at_most_5pct"] == (candidate["preclip_out_of_range_fraction"] <= .05)
    assert gate["input_gate_passed"] == all(v for k, v in gate.items() if k != "input_gate_passed")
    write(OUT / "verification.json", {"status": "PASS", "checks": [
        "frozen sources and disjoint check clips", "independent primal ridge and gain fit",
        "matching past mel and generated history only", "prediction replay",
        "explicit third difference", "amplitude and input gate arithmetic"]})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_INPUT_SCREEN",
                                     "input_gate_passed": gate["input_gate_passed"],
                                     "new_batched_calls": 16, "main_model_updates": 0,
                                     "summary_sha256": digest(OUT / "summary.json"),
                                     "verifier_sha256": digest(Path(__file__))})
    print("PASS E120", json.dumps(gate))


if __name__ == "__main__":
    main()
