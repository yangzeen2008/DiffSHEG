"""Independent primal-ridge and raw-array verification of E114."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    p, s, run = (read(OUT / x) for x in ("protocol.json", "summary.json", "run.json"))
    assert s["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert run["batched_calls"] == 16 and run["parameter_updates"] == 0
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert sha256(ROOT / relative) == expected, relative
    assert sha256(OUT / "rollouts.npz") == run["rollouts_sha256"]
    assert sha256(OUT / "predictions.npz") == s["predictions_sha256"]
    assert sha256(OUT / "ridge_models.npz") == s["ridge_models_sha256"]
    with np.load(OUT / "rollouts.npz", allow_pickle=False) as bank:
        generated = bank["generated"]
        target = bank["target"]
        mel = bank["mel"]
        mean, std = bank["face_mean"][:5], bank["face_std"][:5]
    with np.load(OUT / "predictions.npz", allow_pickle=False) as saved:
        pred = {key: saved[key] for key in saved.files}
    with np.load(OUT / "ridge_models.npz", allow_pickle=False) as stored:
        model = {key: stored[key] for key in stored.files}
    assert generated.shape == target.shape == (12, 16, 34, 192)
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    h = (generated[:, :-1, 10:30, 141:146].astype(np.float64) * std + mean).mean(axis=2).reshape(-1, 5)
    y = (target[:, 1:, 20:30, 141:146].astype(np.float64) * std + mean).mean(axis=2).reshape(-1, 5)
    a = mel[:, 1:, 20:30].astype(np.float64).mean(axis=2).reshape(-1, 128)
    np.testing.assert_allclose(pred["history"], h, atol=1e-12)
    np.testing.assert_allclose(pred["target"], y, atol=1e-12)
    np.testing.assert_allclose(pred["mel"], a, atol=1e-12)
    clips = np.repeat(np.array([row["clip"] for row in p["selected_clips"]]), 15)
    speakers = np.repeat(np.array([row["speaker"] for row in p["selected_clips"]]), 15)
    fit = np.repeat(np.array([row["split"] == "fit" for row in p["selected_clips"]]), 15)
    np.testing.assert_array_equal(pred["clip"], clips)
    np.testing.assert_array_equal(pred["speaker"], speakers)
    np.testing.assert_array_equal(pred["fit_mask"], fit)
    assert fit.sum() == 120 and (~fit).sum() == 60
    assert len(set(clips[fit])) == 8 and len(set(clips[~fit])) == 4
    assert not set(clips[fit]) & set(clips[~fit])
    fit_s, fit_y = speakers[fit], y[fit]
    base = np.stack([fit_y[fit_s == speaker].mean(axis=0) for speaker in range(4)])
    np.testing.assert_allclose(pred["speaker_constant"], base[speakers], atol=1e-12)
    np.testing.assert_allclose(pred["generated_persistence_raw"], h, atol=1e-12)
    np.testing.assert_allclose(pred["generated_persistence_clipped"], np.clip(h, 0, 1), atol=1e-12)

    # Primal normal equation is independent of the analyzer's dual solve.
    for name, full in (("history_only", h), ("history_mel", np.column_stack((h, a)))):
        x = full[fit]
        cent_x = np.stack([x[fit_s == speaker].mean(axis=0) for speaker in range(4)])
        scale = np.sqrt(np.mean((x - cent_x[fit_s]) ** 2, axis=0))
        scale[scale < 1e-6] = 1
        z = (x - cent_x[fit_s]) / scale / np.sqrt(x.shape[1])
        centered_y = fit_y - base[fit_s]
        weight = np.linalg.solve(z.T @ z + len(z) * .01 * np.eye(z.shape[1]), z.T @ centered_y)
        raw = base[speakers] + ((full - cent_x[speakers]) / scale / np.sqrt(full.shape[1])) @ weight
        np.testing.assert_allclose(model[f"{name}__mux"], cent_x, atol=1e-12)
        np.testing.assert_allclose(model[f"{name}__muy"], base, atol=1e-12)
        np.testing.assert_allclose(model[f"{name}__scale"], scale, atol=1e-12)
        np.testing.assert_allclose(model[f"{name}__weight"], weight, atol=1e-10)
        np.testing.assert_allclose(pred[name], np.clip(raw, 0, 1), atol=1e-10)

    for split, mask in (("fit", fit), ("check", ~fit)):
        for name in ("speaker_constant", "generated_persistence_raw", "generated_persistence_clipped", "history_only", "history_mel"):
            mse = float(np.mean((pred[name][mask] - y[mask])**2))
            np.testing.assert_allclose(s["pooled"][split][name]["mse"], mse, atol=1e-12)
    check = s["pooled"]["check"]
    assert s["gate"]["pooled_mse_better_than_speaker_10pct"] == (check["history_mel"]["mse"] <= .9 * check["speaker_constant"]["mse"])
    assert s["gate"]["pooled_mse_better_than_raw_persistence_10pct"] == (check["history_mel"]["mse"] <= .9 * check["generated_persistence_raw"]["mse"])
    better = 0
    amplitude_ok = True
    for clip in np.unique(clips[~fit]):
        mask = clips == clip
        loss = {name: float(np.mean((pred[name][mask] - y[mask])**2))
                for name in ("history_mel", "speaker_constant", "generated_persistence_raw")}
        better += loss["history_mel"] < min(loss["speaker_constant"], loss["generated_persistence_raw"])
        target_centered = y[mask] - y[mask].mean(axis=0)
        predicted_centered = pred["history_mel"][mask] - pred["history_mel"][mask].mean(axis=0)
        amplitude = np.sqrt(np.mean(predicted_centered**2) / np.mean(target_centered**2))
        amplitude_ok &= .8 <= amplitude <= 1.2
    assert s["history_mel_check_clips_better_than_both"] == better
    assert s["gate"]["clips_better_than_both_at_least_3_of_4"] == (better >= 3)
    assert s["gate"]["all_check_clip_amplitudes_0p8_to_1p2"] == amplitude_ok
    assert s["gate"]["candidate_passed"] == all(value for key, value in s["gate"].items() if key != "candidate_passed")
    write(OUT / "verification.json", {"status": "PASS", "checks": ["frozen source/input/output hashes", "new clip split", "GT/predicted-prefix overlap", "physical scale and features", "independent primal ridge", "all pooled MSE", "all predeclared gates"]})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_CANDIDATE_SCREEN",
                                    "candidate_passed": s["gate"]["candidate_passed"],
                                    "new_batched_model_calls": run["batched_calls"],
                                    "window_outputs": run["window_outputs"], "ridge_fits": 2,
                                    "main_model_updates": 0, "summary_sha256": sha256(OUT / "summary.json"),
                                    "verifier_sha256": sha256(Path(__file__))})
    print("PASS E114", json.dumps(s["gate"]))


if __name__ == "__main__":
    main()
