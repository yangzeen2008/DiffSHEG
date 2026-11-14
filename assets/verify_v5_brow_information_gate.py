"""Independent E127 input-gate arithmetic, provenance, and replay audit."""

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
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def metric(pred: np.ndarray, gt: np.ndarray) -> dict:
    assert pred.shape == gt.shape and pred.shape[-2:] == (20, 5)
    p, t = pred.astype(np.float64), gt.astype(np.float64)
    n = p.size
    mse = float(np.sum((p - t) ** 2) / n)
    pc = p - np.sum(p, axis=-2, keepdims=True) / 20
    tc = t - np.sum(t, axis=-2, keepdims=True) / 20
    dp = p[..., 3:, :] - 3*p[..., 2:-1, :] + 3*p[..., 1:-2, :] - p[..., :-3, :]
    dt = t[..., 3:, :] - 3*t[..., 2:-1, :] + 3*t[..., 1:-2, :] - t[..., :-3, :]
    shape = float(np.sqrt(np.sum((pc - tc) ** 2) / n))
    third = float(np.sqrt(np.mean((dp - dt) ** 2)))
    pa = float(np.sqrt(np.sum(pc ** 2) / n))
    ta = float(np.sqrt(np.sum(tc ** 2) / n))
    return {"position_mse": mse, "position_rmse": float(np.sqrt(mse)),
            "centered_shape_error_rms": shape,
            "matched_third_difference_error_rms": third,
            "centered_amplitude": pa, "gt_centered_amplitude": ta,
            "centered_amplitude_ratio_to_gt": pa/ta if ta else None}


def same(got: dict, expected: dict) -> int:
    fields = 0
    assert set(got) == set(expected)
    for key, value in got.items():
        if value is None:
            assert expected[key] is None
        else:
            assert abs(value - expected[key]) <= 1e-9, (key, value, expected[key])
        fields += 1
    return fields


def main() -> None:
    summary, split, protocol, gate, check = (read(name) for name in
                                            ("summary.json", "protocol.json", "candidate_protocol.json",
                                             "evaluation_gate.json", "check_run.json"))
    assert summary["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert digest(OUT / "protocol.json") == protocol["split_protocol_sha256"]
    assert digest(OUT / "evaluation_gate.json") == protocol["evaluation_gate_sha256"]
    assert digest(ROOT / protocol["candidate_source"]) == protocol["candidate_source_sha256"]
    assert digest(ROOT / "assets/analyze_v5_brow_information_gate.py") == summary["analysis_source_sha256"]
    assert digest(OUT / "sidecar_fit.pt") == summary["sidecar_sha256"]
    assert digest(OUT / "check_rollouts.npz") == summary["check_rollouts_sha256"] == check["check_rollouts_sha256"]
    assert digest(OUT / "input_predictions.npz") == summary["input_predictions_sha256"]
    assert summary["fit_clips"] == 32 and summary["check_clips"] == 8
    assert summary["check_overlapping_conditioned_windows"] == 120
    assert summary["main_model_updates"] == check["main_model_updates"] == 0
    selected = [item for item in split["selected_clips"] if item["split"] == "check"]
    assert len(selected) == 8 and [item["clip"] for item in selected] == [row["clip"] for row in summary["by_clip"]]
    with np.load(OUT / "input_predictions.npz", allow_pickle=False) as bank:
        raw, truth, constant, preclip, candidate = (bank[key] for key in
            ("raw", "truth", "fit_only_speaker_constant", "preclip", "candidate"))
    assert all(x.shape == (8, 15, 20, 5) and np.isfinite(x).all()
               for x in (raw, truth, constant, preclip, candidate))
    np.testing.assert_array_equal(candidate, np.clip(preclip, 0, 1))
    with np.load(OUT / "check_rollouts.npz", allow_pickle=False) as bank:
        generated, target, mel, hubert, speaker = (bank[key] for key in
                                                   ("generated", "target", "mel", "hubert", "speaker"))
        mean, std = bank["face_mean"][:5], bank["face_std"][:5]
    np.testing.assert_allclose(raw, generated[:, 1:, :20, 141:146].astype(np.float64)*std+mean, atol=1e-10, rtol=0)
    np.testing.assert_allclose(truth, target[:, 1:, :20, 141:146].astype(np.float64)*std+mean, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(generated[:, 1:, :20], generated[:, :-1, 10:30])
    sidecar = torch.load(str(OUT / "sidecar_fit.pt"), map_location="cpu")
    model = BrowDynamicState(sidecar["model"]["face_mean"], sidecar["model"]["face_std"])
    model.load_state_dict(sidecar["model"], strict=True)
    model.eval()
    features = generated[:, 1:, :20].reshape(120, 20, 192).astype(np.float32)
    mel_x = mel[:, 1:, :20].reshape(120, 20, 128).astype(np.float32)
    hubert_x = hubert[:, 1:, :20].reshape(120, 20, 1024).astype(np.float32)
    mel_x = np.maximum(-5, np.minimum(5, (mel_x-sidecar["mel_mean"])/sidecar["mel_std"]))
    hubert_x = np.maximum(-5, np.minimum(5, (hubert_x-sidecar["hubert_mean"])/sidecar["hubert_std"]))
    sp = speaker[:, 1:, 0].reshape(120).astype(np.int64)
    with torch.no_grad():
        replay = model(torch.from_numpy(features), torch.from_numpy(mel_x),
                       torch.from_numpy(hubert_x), torch.from_numpy(sp)).numpy()
    np.testing.assert_allclose(preclip, replay.reshape(8, 15, 20, 5), atol=1e-7, rtol=0)
    fields = 0
    pooled = {"raw_generated": raw, "fit_only_speaker_constant": constant, "candidate": candidate}
    for name, value in pooled.items():
        fields += same(metric(value, truth), summary["pooled"][name])
    for ci, row in enumerate(summary["by_clip"]):
        for name, value in pooled.items():
            fields += same(metric(value[ci], truth[ci]), row["conditions"][name])
    c, b, s = (metric(pooled[name], truth) for name in
               ("candidate", "raw_generated", "fit_only_speaker_constant"))
    better = sum(metric(candidate[i], truth[i])["position_mse"] <
                 min(metric(raw[i], truth[i])["position_mse"], metric(constant[i], truth[i])["position_mse"])
                 for i in range(8))
    amp = []
    for i in range(8):
        cm, bm = metric(candidate[i], truth[i]), metric(raw[i], truth[i])
        if cm["gt_centered_amplitude"] >= .01:
            amp.append(abs(cm["centered_amplitude_ratio_to_gt"]-1) <=
                       abs(bm["centered_amplitude_ratio_to_gt"]-1))
        else:
            amp.append(cm["centered_amplitude"] <= .012)
    out_of_range = float(np.count_nonzero((preclip < -1e-6) | (preclip > 1+1e-6)) / preclip.size)
    checks = {
        "pooled_position_mse_vs_both": c["position_mse"] <= .9*b["position_mse"] and c["position_mse"] <= .9*s["position_mse"],
        "clip_position_mse_vs_both": better >= 6,
        "pooled_centered_shape_error": c["centered_shape_error_rms"] <= .9*b["centered_shape_error_rms"],
        "pooled_matched_third_difference_error": c["matched_third_difference_error_rms"] <= .9*b["matched_third_difference_error_rms"],
        "pooled_centered_amplitude": .8 <= c["centered_amplitude_ratio_to_gt"] <= 1.2,
        "per_clip_centered_amplitude": all(amp),
        "preclip_range_violation": out_of_range <= .05,
    }
    assert set(checks) == set(gate["all_required_gates"])
    assert checks == summary["checks"]
    assert better == summary["clip_position_better_than_both_count"]
    assert amp == summary["amplitude_by_clip_pass"]
    assert abs(out_of_range-summary["preclip_out_of_range_fraction"]) <= 1e-12
    assert all(checks.values()) == summary["input_gate_passed"] is False
    assert summary["next_stage"] == "STOP_INPUT_GATE_FAILED"
    report = {"status": "PASS_NUMERIC_VERIFICATION_CANDIDATE_REJECTED", "numeric_fields": fields,
              "model_replay_max_abs": float(np.max(np.abs(preclip-replay.reshape(8, 15, 20, 5)))),
              "input_gate_passed": False, "checks": checks, "main_model_updates": 0,
              "summary_sha256": digest(OUT / "summary.json")}
    output = OUT / "verification.json"
    assert not output.exists(), "No overwrite"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
