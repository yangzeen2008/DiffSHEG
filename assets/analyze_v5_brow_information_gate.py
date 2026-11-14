"""E127 frozen one-shot input gate on eight clip-isolated train checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from v5_brow_dynamic_state_candidate import BrowDynamicState


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8-sig"))


def write(name: str, value: dict) -> None:
    path = OUT / name
    assert not path.exists(), f"No overwrite: {path}"
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(value: np.ndarray) -> float:
    x = np.asarray(value, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x)))


def metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    assert pred.shape == truth.shape and pred.shape[-2:] == (20, 5)
    diff = pred - truth
    centered_p = pred - pred.mean(axis=-2, keepdims=True)
    centered_t = truth - truth.mean(axis=-2, keepdims=True)
    mse = float(np.mean(np.square(diff, dtype=np.float64)))
    amplitude_truth = rms(centered_t)
    return {"position_mse": mse, "position_rmse": float(np.sqrt(mse)),
            "centered_shape_error_rms": rms(centered_p - centered_t),
            "matched_third_difference_error_rms": rms(np.diff(pred, n=3, axis=-2) - np.diff(truth, n=3, axis=-2)),
            "centered_amplitude": rms(centered_p),
            "gt_centered_amplitude": amplitude_truth,
            "centered_amplitude_ratio_to_gt": rms(centered_p) / amplitude_truth if amplitude_truth else None}


def main() -> None:
    assert not (OUT / "summary.json").exists(), "One-shot gate already evaluated"
    split, candidate, gate, fit_receipt, side_receipt, check_receipt = (read(name) for name in
        ("protocol.json", "candidate_protocol.json", "evaluation_gate.json",
         "fit_run.json", "sidecar_fit.json", "check_run.json"))
    assert split["experiment"] == candidate["experiment"] == gate["experiment"] == "E127"
    assert digest(OUT / "protocol.json") == candidate["split_protocol_sha256"] == gate["split_protocol_sha256"]
    assert digest(OUT / "evaluation_gate.json") == candidate["evaluation_gate_sha256"]
    assert digest(ROOT / candidate["candidate_source"]) == candidate["candidate_source_sha256"]
    assert fit_receipt["main_model_updates"] == side_receipt["main_model_updates"] == check_receipt["main_model_updates"] == 0
    assert side_receipt["status"] == "SIDECAR_FIT_COMPLETE_CHECK_UNREAD"
    assert check_receipt["status"] == "CHECK_ROLLOUTS_COMPLETE_PENDING_INPUT_GATE"
    assert check_receipt["sidecar_sha256"] == side_receipt["sidecar_sha256"]
    assert digest(OUT / "sidecar_fit.pt") == side_receipt["sidecar_sha256"]
    assert digest(OUT / "fit_rollouts.npz") == fit_receipt["fit_rollouts_sha256"]
    assert digest(OUT / "check_rollouts.npz") == check_receipt["check_rollouts_sha256"]
    assert check_receipt["check_clips"] == 8 and check_receipt["batched_calls"] == 16
    assert check_receipt["wall_seconds"] < candidate["resource_caps"]["check_rollout_max_wall_seconds"]
    assert check_receipt["peak_allocated_mib"] < candidate["resource_caps"]["max_cuda_allocated_mib_each_stage"]
    sidecar = torch.load(str(OUT / "sidecar_fit.pt"), map_location="cpu")
    assert sidecar["steps"] == 400
    model = BrowDynamicState(sidecar["model"]["face_mean"], sidecar["model"]["face_std"])
    model.load_state_dict(sidecar["model"], strict=True)
    model.eval()
    with np.load(OUT / "fit_rollouts.npz", allow_pickle=False) as bank:
        fit_target = bank["target"][:, 1:, :20, 141:146].astype(np.float64)
        fit_speaker = bank["speaker"][:, 1:, 0].astype(int)
        fit_mean, fit_std = bank["face_mean"][:5], bank["face_std"][:5]
    with np.load(OUT / "check_rollouts.npz", allow_pickle=False) as bank:
        generated, target, mel, hubert, speaker = (bank[key] for key in
                                                   ("generated", "target", "mel", "hubert", "speaker"))
        check_mean, check_std = bank["face_mean"][:5], bank["face_std"][:5]
    assert generated.shape == target.shape == (8, 16, 34, 192)
    assert mel.shape == (8, 16, 34, 128) and hubert.shape == (8, 16, 34, 1024)
    assert speaker.shape == (8, 16, 1)
    np.testing.assert_array_equal(fit_mean, check_mean)
    np.testing.assert_array_equal(fit_std, check_std)
    np.testing.assert_allclose(check_mean, sidecar["model"]["face_mean"].numpy(), atol=1e-7, rtol=0)
    np.testing.assert_allclose(check_std, sidecar["model"]["face_std"].numpy(), atol=1e-7, rtol=0)
    np.testing.assert_array_equal(generated[:, 1:, :20], generated[:, :-1, 10:30])
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    selected = [item for item in split["selected_clips"] if item["split"] == "check"]
    assert [item["speaker"] for item in selected] == speaker[:, 0, 0].tolist()
    physical_fit = fit_target * fit_std + fit_mean
    constant_by_speaker = np.stack([physical_fit[fit_speaker == s].mean(axis=(0, 1)) for s in range(4)])
    raw = generated[:, 1:, :20, 141:146].astype(np.float64) * check_std + check_mean
    truth = target[:, 1:, :20, 141:146].astype(np.float64) * check_std + check_mean
    sp = speaker[:, 1:, 0].reshape(120).astype(np.int64)
    constant = np.broadcast_to(constant_by_speaker[sp].reshape(8, 15, 1, 5), raw.shape).copy()
    raw_192 = generated[:, 1:, :20].reshape(120, 20, 192).astype(np.float32)
    mel_20 = mel[:, 1:, :20].reshape(120, 20, 128).astype(np.float32)
    hubert_20 = hubert[:, 1:, :20].reshape(120, 20, 1024).astype(np.float32)
    mel_20 = np.clip((mel_20 - sidecar["mel_mean"]) / sidecar["mel_std"], -5, 5)
    hubert_20 = np.clip((hubert_20 - sidecar["hubert_mean"]) / sidecar["hubert_std"], -5, 5)
    assert all(np.isfinite(x).all() for x in (raw, truth, constant, mel_20, hubert_20))
    with torch.no_grad():
        preclip = model(torch.from_numpy(raw_192), torch.from_numpy(mel_20),
                        torch.from_numpy(hubert_20), torch.from_numpy(sp)).numpy()
    preclip = preclip.reshape(8, 15, 20, 5).astype(np.float64)
    corrected = np.clip(preclip, 0, 1)
    pooled = {"raw_generated": metrics(raw, truth),
              "fit_only_speaker_constant": metrics(constant, truth),
              "candidate": metrics(corrected, truth)}
    by_clip = []
    for ci, item in enumerate(selected):
        by_clip.append({"clip": item["clip"], "speaker": item["speaker"],
                        "conditions": {"raw_generated": metrics(raw[ci], truth[ci]),
                                       "fit_only_speaker_constant": metrics(constant[ci], truth[ci]),
                                       "candidate": metrics(corrected[ci], truth[ci])}})
    c, b, s = pooled["candidate"], pooled["raw_generated"], pooled["fit_only_speaker_constant"]
    clip_better = sum(row["conditions"]["candidate"]["position_mse"] <
                      min(row["conditions"]["raw_generated"]["position_mse"],
                          row["conditions"]["fit_only_speaker_constant"]["position_mse"])
                      for row in by_clip)
    amplitude_by_clip = []
    for row in by_clip:
        cm, bm = row["conditions"]["candidate"], row["conditions"]["raw_generated"]
        if cm["gt_centered_amplitude"] >= .01:
            amplitude_by_clip.append(abs(cm["centered_amplitude_ratio_to_gt"] - 1) <=
                                     abs(bm["centered_amplitude_ratio_to_gt"] - 1))
        else:
            amplitude_by_clip.append(cm["centered_amplitude"] <= .012)
    out_of_range = float(np.mean((preclip < -1e-6) | (preclip > 1 + 1e-6)))
    checks = {
        "pooled_position_mse_vs_both": c["position_mse"] <= .9 * b["position_mse"] and c["position_mse"] <= .9 * s["position_mse"],
        "clip_position_mse_vs_both": clip_better >= 6,
        "pooled_centered_shape_error": c["centered_shape_error_rms"] <= .9 * b["centered_shape_error_rms"],
        "pooled_matched_third_difference_error": c["matched_third_difference_error_rms"] <= .9 * b["matched_third_difference_error_rms"],
        "pooled_centered_amplitude": .8 <= c["centered_amplitude_ratio_to_gt"] <= 1.2,
        "per_clip_centered_amplitude": all(amplitude_by_clip),
        "preclip_range_violation": out_of_range <= .05,
    }
    assert set(checks) == set(gate["all_required_gates"])
    passed = all(checks.values())
    np.savez_compressed(OUT / "input_predictions.npz", raw=raw, truth=truth,
                        fit_only_speaker_constant=constant, preclip=preclip, candidate=corrected)
    write("summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                           "input_gate_passed": passed, "checks": checks,
                           "clip_position_better_than_both_count": clip_better,
                           "amplitude_by_clip_pass": amplitude_by_clip,
                           "preclip_out_of_range_fraction": out_of_range,
                           "fit_clips": 32, "check_clips": 8,
                           "check_overlapping_conditioned_windows": 120,
                           "pooled": pooled, "by_clip": by_clip,
                           "sidecar_sha256": side_receipt["sidecar_sha256"],
                           "check_rollouts_sha256": check_receipt["check_rollouts_sha256"],
                           "input_predictions_sha256": digest(OUT / "input_predictions.npz"),
                           "analysis_source_sha256": digest(Path(__file__)),
                           "main_model_updates": 0,
                           "next_stage": "STOP_INPUT_GATE_FAILED" if not passed else "ELIGIBLE_FOR_SEPARATELY_FROZEN_ZERO_UPDATE_FM_COUNTERFACTUAL"})
    print(json.dumps({"input_gate_passed": passed, "checks": checks,
                      "pooled": pooled, "clip_better": clip_better,
                      "preclip_out_of_range": out_of_range}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
