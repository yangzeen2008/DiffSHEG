"""Analyze E114's frozen generated-history scalar baseline screen."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1"
LAM = .01


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))


def fit(x: np.ndarray, y: np.ndarray, speaker: np.ndarray) -> dict:
    mux = np.stack([x[speaker == s].mean(axis=0) for s in range(4)])
    muy = np.stack([y[speaker == s].mean(axis=0) for s in range(4)])
    xc = x - mux[speaker]
    yc = y - muy[speaker]
    scale = np.sqrt(np.mean(xc * xc, axis=0))
    scale[scale < 1e-6] = 1
    z = xc / scale / np.sqrt(x.shape[1])
    lhs = z @ z.T + len(z) * LAM * np.eye(len(z))
    dual = np.linalg.solve(lhs, yc)
    np.testing.assert_allclose(lhs @ dual, yc, rtol=0, atol=1e-9)
    return {"mux": mux, "muy": muy, "scale": scale, "weight": z.T @ dual}


def predict(model: dict, x: np.ndarray, speaker: np.ndarray) -> np.ndarray:
    z = (x - model["mux"][speaker]) / model["scale"] / np.sqrt(x.shape[1])
    return np.clip(model["muy"][speaker] + z @ model["weight"], 0, 1)


def metrics(target: np.ndarray, pred: np.ndarray, clips: np.ndarray) -> dict:
    assert target.shape == pred.shape and target.shape[-1] == 5
    centered_target = np.zeros_like(target)
    centered_pred = np.zeros_like(pred)
    for clip in np.unique(clips):
        subset = clips == clip
        centered_target[subset] = target[subset] - target[subset].mean(axis=0)
        centered_pred[subset] = pred[subset] - pred[subset].mean(axis=0)
    gt_amp = rms(centered_target)
    return {"mse": float(np.mean((pred - target)**2)),
            "rmse": rms(pred - target),
            "centered_error_rms": rms(centered_pred - centered_target),
            "window_mean_amplitude_ratio_to_gt": rms(centered_pred) / gt_amp if gt_amp > 1e-15 else None,
            "pred_out_of_range_percent": float(np.mean((pred < 0) | (pred > 1)) * 100)}


def main() -> None:
    p = read(OUT / "protocol.json")
    assert p["experiment"] == "E114" and p["budget"]["ridge_fits"] == 2
    assert p["budget"]["batch_calls"] == 16
    for key in ("source_hashes", "input_hashes"):
        for rel, expected in p[key].items():
            assert sha256(ROOT / rel) == expected, rel
    assert sha256(Path(p["checkpoint"]["path"])) == p["checkpoint"]["sha256"]
    run = read(OUT / "run.json")
    assert run["status"] == "COMPLETE_PENDING_ANALYSIS"
    assert run["batched_calls"] == 16 and run["parameter_updates"] == 0 and run["model_unchanged"]
    assert sha256(OUT / "rollouts.npz") == run["rollouts_sha256"]
    assert not (OUT / "summary.json").exists()
    with np.load(OUT / "rollouts.npz", allow_pickle=False) as b:
        generated, target, mel, speaker = (b[k] for k in ("generated", "target", "mel", "speaker"))
        mean, std = b["face_mean"][:5], b["face_std"][:5]
    speaker = speaker.squeeze(-1)
    assert generated.shape == target.shape == (12, 16, 34, 192)
    assert mel.shape == (12, 16, 34, 128) and speaker.shape == (12, 16)
    assert np.isfinite(generated).all() and np.isfinite(target).all() and np.isfinite(mel).all()
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    assert np.all(speaker == speaker[:, :1])
    selected = p["selected_clips"]
    assert len(selected) == 12 and [s["speaker"] for s in selected] == speaker[:, 0].tolist()
    h = generated[:, :-1, 10:30, 141:146].astype(np.float64).mean(axis=2) * std + mean
    y = target[:, 1:, 20:30, 141:146].astype(np.float64).mean(axis=2) * std + mean
    audio = mel[:, 1:, 20:30].astype(np.float64).mean(axis=2)
    assert h.shape == y.shape == (12, 15, 5) and audio.shape == (12, 15, 128)
    flat_h, flat_y, flat_audio = h.reshape(-1, 5), y.reshape(-1, 5), audio.reshape(-1, 128)
    flat_speaker = np.repeat(speaker[:, 0], 15).astype(int)
    flat_clip = np.repeat(np.array([s["clip"] for s in selected]), 15)
    fit_mask = np.repeat(np.array([s["split"] == "fit" for s in selected]), 15)
    check_mask = ~fit_mask
    assert fit_mask.sum() == 120 and check_mask.sum() == 60
    assert not set(flat_clip[fit_mask]) & set(flat_clip[check_mask])
    assert set(flat_speaker[fit_mask]) == set(flat_speaker[check_mask]) == set(range(4))
    candidates = {"history_only": flat_h, "history_mel": np.concatenate([flat_h, flat_audio], axis=-1)}
    models, predictions = {}, {}
    for name, x in candidates.items():
        models[name] = fit(x[fit_mask], flat_y[fit_mask], flat_speaker[fit_mask])
        predictions[name] = predict(models[name], x, flat_speaker)
    speaker_mean = np.stack([flat_y[fit_mask & (flat_speaker == s)].mean(axis=0) for s in range(4)])
    predictions["speaker_constant"] = speaker_mean[flat_speaker]
    predictions["generated_persistence_raw"] = flat_h
    predictions["generated_persistence_clipped"] = np.clip(flat_h, 0, 1)
    pooled = {split: {name: metrics(flat_y[mask], pred[mask], flat_clip[mask]) for name, pred in predictions.items()}
              for split, mask in (("fit", fit_mask), ("check", check_mask))}
    by_clip = []
    for item in selected:
        mask = flat_clip == item["clip"]
        by_clip.append({"clip": item["clip"], "speaker": item["speaker"], "split": item["split"],
                        "conditions": {name: metrics(flat_y[mask], pred[mask], flat_clip[mask])
                                       for name, pred in predictions.items()}})
    check_rows = [row for row in by_clip if row["split"] == "check"]
    candidate = "history_mel"
    control = "speaker_constant"
    persistence = "generated_persistence_raw"
    mse = pooled["check"][candidate]["mse"]
    better_both = sum(row["conditions"][candidate]["mse"] < min(row["conditions"][control]["mse"],
                              row["conditions"][persistence]["mse"]) for row in check_rows)
    amplitude_pass = all(.8 <= row["conditions"][candidate]["window_mean_amplitude_ratio_to_gt"] <= 1.2
                         for row in check_rows)
    gate = {"pooled_mse_better_than_speaker_10pct": mse <= .9 * pooled["check"][control]["mse"],
            "pooled_mse_better_than_raw_persistence_10pct": mse <= .9 * pooled["check"][persistence]["mse"],
            "clips_better_than_both_at_least_3_of_4": better_both >= 3,
            "all_check_clip_amplitudes_0p8_to_1p2": amplitude_pass}
    gate["candidate_passed"] = all(gate.values())
    np.savez_compressed(OUT / "predictions.npz", target=flat_y, clip=flat_clip, speaker=flat_speaker,
                        fit_mask=fit_mask, history=flat_h, mel=flat_audio, **predictions)
    np.savez_compressed(OUT / "ridge_models.npz", **{f"{name}__{key}": value for name, model in models.items()
                                                     for key, value in model.items()})
    write(OUT / "summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                                 "fit_clips": 8, "check_clips": 4, "fit_rows": 120, "check_rows": 60,
                                 "pooled": pooled, "by_clip": by_clip, "gate": gate,
                                 "history_mel_check_clips_better_than_both": better_both,
                                 "sampled_model_unchanged": True, "ridge_fits": 2,
                                 "main_model_updates": 0,
                                 "predictions_sha256": sha256(OUT / "predictions.npz"),
                                 "ridge_models_sha256": sha256(OUT / "ridge_models.npz"),
                                 "analysis_script_sha256": sha256(Path(__file__)),
                                 "limits": p["limits"]})
    print(json.dumps({"check": pooled["check"], "gate": gate}, indent=2))


if __name__ == "__main__":
    main()
