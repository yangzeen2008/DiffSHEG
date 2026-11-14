"""Independent E128 fit/check contrast and source replay verification."""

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


def rms(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.sum(a*a)/a.size))


def metric(pred: np.ndarray, target: np.ndarray) -> dict:
    p, t = pred.astype(np.float64), target.astype(np.float64)
    assert p.shape == t.shape and p.shape[-2:] == (20, 5)
    e = p-t
    em = e.sum(axis=-2, keepdims=True)/20
    pc = p-p.sum(axis=-2, keepdims=True)/20
    tc = t-t.sum(axis=-2, keepdims=True)/20
    d3p = p[..., 3:, :]-3*p[..., 2:-1, :]+3*p[..., 1:-2, :]-p[..., :-3, :]
    d3t = t[..., 3:, :]-3*t[..., 2:-1, :]+3*t[..., 1:-2, :]-t[..., :-3, :]
    mse = float(np.sum(e*e)/e.size)
    return {"position_mse": mse, "position_rmse": float(np.sqrt(mse)),
            "mean_error_rms": rms(em), "centered_shape_error_rms": rms(e-em),
            "matched_third_difference_error_rms": rms(d3p-d3t),
            "centered_amplitude_ratio_to_gt": rms(pc)/rms(tc)}


def compare(actual: dict, expected: dict) -> int:
    assert set(actual) == set(expected)
    for key, value in actual.items():
        assert abs(value-expected[key]) < 1e-9, (key, value, expected[key])
    return len(actual)


def main() -> None:
    p, summary, split, candidate, e127 = (read(name) for name in
         ("postmortem_protocol.json", "postmortem_summary.json", "protocol.json",
          "candidate_protocol.json", "summary.json"))
    assert p["experiment"] == "E128"
    assert read("completion.json")["status"] == p["frozen_e127_completion_status"]
    assert summary["status"] == "DESCRIPTIVE_PENDING_INDEPENDENT_VERIFICATION"
    assert summary["e127_rejection_unchanged"] is True
    assert digest(ROOT / "assets/audit_v5_brow_information_generalization.py") == summary["analysis_source_sha256"]
    assert digest(ROOT / candidate["candidate_source"]) == candidate["candidate_source_sha256"]
    for name, expected in p["inputs_sha256"].items():
        assert digest(OUT / name) == expected == summary["input_hashes"][name]
    assert digest(OUT / "postmortem_predictions.npz") == summary["postmortem_predictions_sha256"]
    sidecar = torch.load(str(OUT / "sidecar_fit.pt"), map_location="cpu")
    model = BrowDynamicState(sidecar["model"]["face_mean"], sidecar["model"]["face_std"])
    model.load_state_dict(sidecar["model"], strict=True)
    model.eval()
    with np.load(OUT / "fit_rollouts.npz", allow_pickle=False) as bank:
        fg, ft, fm, fh, fs = (bank[k] for k in ("generated", "target", "mel", "hubert", "speaker"))
        mean, std = bank["face_mean"][:5], bank["face_std"][:5]
    with np.load(OUT / "check_rollouts.npz", allow_pickle=False) as bank:
        cg, ct, cm, ch, cs = (bank[k] for k in ("generated", "target", "mel", "hubert", "speaker"))
    with np.load(OUT / "postmortem_predictions.npz", allow_pickle=False) as bank:
        saved = {key: bank[key] for key in bank.files}
    fit_target = ft[:, 1:, :20, 141:146].astype(np.float64)*std+mean
    fit_sp = fs[:, 1:, 0].astype(int)
    constant_by_speaker = np.stack([fit_target[fit_sp == s].mean(axis=(0, 1)) for s in range(4)])
    fields, max_replay = 0, 0.0
    reconstructed = {}
    for name, g, t, mel, hubert, speaker in (
            ("fit", fg, ft, fm, fh, fs), ("check", cg, ct, cm, ch, cs)):
        n = g.shape[0]
        assert n == summary["fit_and_check"][name]["source_clips"]
        assert summary["fit_and_check"][name]["overlapping_conditioned_windows"] == n*15
        raw_norm = g[:, 1:, :20]
        raw = raw_norm[..., 141:146].astype(np.float64)*std+mean
        truth = t[:, 1:, :20, 141:146].astype(np.float64)*std+mean
        sp = speaker[:, 1:, 0].reshape(n*15).astype(np.int64)
        constant = np.broadcast_to(constant_by_speaker[sp].reshape(n, 15, 1, 5), raw.shape)
        mel_20 = mel[:, 1:, :20].reshape(n*15, 20, 128).astype(np.float32)
        hubert_20 = hubert[:, 1:, :20].reshape(n*15, 20, 1024).astype(np.float32)
        mel_z = (mel_20-sidecar["mel_mean"])/sidecar["mel_std"]
        hubert_z = (hubert_20-sidecar["hubert_mean"])/sidecar["hubert_std"]
        x = raw_norm.reshape(n*15, 20, 192).astype(np.float32)
        # Replay in small chunks, independently of the analysis batch shape.
        chunks = []
        with torch.no_grad():
            for start in range(0, n*15, 37):
                end = min(start+37, n*15)
                chunks.append(model(torch.from_numpy(x[start:end]),
                                    torch.from_numpy(np.maximum(-5, np.minimum(5, mel_z[start:end]))),
                                    torch.from_numpy(np.maximum(-5, np.minimum(5, hubert_z[start:end]))),
                                    torch.from_numpy(sp[start:end])).numpy())
        replay = np.concatenate(chunks).reshape(n, 15, 20, 5)
        preclip = saved[name+"_preclip"]
        pred = saved[name+"_candidate"]
        max_replay = max(max_replay, float(np.max(np.abs(replay-preclip))))
        np.testing.assert_allclose(replay, preclip, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(pred, np.clip(preclip, 0, 1))
        if name == "check":
            with np.load(OUT / "input_predictions.npz", allow_pickle=False) as bank:
                np.testing.assert_array_equal(pred, bank["candidate"])
        variants = {"raw_generated": raw, "fit_only_speaker_constant": constant, "candidate": pred}
        for key, value in variants.items():
            fields += compare(metric(value, truth), summary["fit_and_check"][name]["pooled"][key])
        selected = [item for item in split["selected_clips"] if item["split"] == name]
        assert [item["clip"] for item in selected] == [row["clip"] for row in summary["fit_and_check"][name]["by_clip"]]
        for i, row in enumerate(summary["fit_and_check"][name]["by_clip"]):
            for key, value in variants.items():
                fields += compare(metric(value[i], truth[i]), row["metrics"][key])
        f = summary["fit_and_check"][name]["feature_scale"]
        assert abs(f["generated_normalized_fraction_abs_gt5"]-np.mean(np.abs(raw_norm)>5)) < 1e-12
        assert abs(f["mel_fit_standardized_fraction_abs_gt5"]-np.mean(np.abs(mel_z)>5)) < 1e-12
        assert abs(f["hubert_fit_standardized_fraction_abs_gt5"]-np.mean(np.abs(hubert_z)>5)) < 1e-12
        assert abs(f["mel_fit_standardized_rms"]-rms(mel_z)) < 1e-9
        assert abs(f["hubert_fit_standardized_rms"]-rms(hubert_z)) < 1e-9
        assert abs(summary["fit_and_check"][name]["preclip_out_of_range_fraction"]-
                   np.mean((preclip < -1e-6) | (preclip > 1+1e-6))) < 1e-12
        reconstructed[name] = {key: metric(value, truth) for key, value in variants.items()}
    f, c = reconstructed["fit"], reconstructed["check"]
    comp = {
        "candidate_position_mse_check_over_fit": c["candidate"]["position_mse"]/f["candidate"]["position_mse"],
        "raw_position_mse_check_over_fit": c["raw_generated"]["position_mse"]/f["raw_generated"]["position_mse"],
        "speaker_constant_position_mse_check_over_fit": c["fit_only_speaker_constant"]["position_mse"]/f["fit_only_speaker_constant"]["position_mse"],
        "candidate_vs_raw_position_mse_fit": f["candidate"]["position_mse"]/f["raw_generated"]["position_mse"],
        "candidate_vs_raw_position_mse_check": c["candidate"]["position_mse"]/c["raw_generated"]["position_mse"],
        "candidate_vs_raw_third_error_fit": f["candidate"]["matched_third_difference_error_rms"]/f["raw_generated"]["matched_third_difference_error_rms"],
        "candidate_vs_raw_third_error_check": c["candidate"]["matched_third_difference_error_rms"]/c["raw_generated"]["matched_third_difference_error_rms"],
    }
    fields += compare(comp, summary["comparisons"])
    assert fields >= 700
    assert e127["input_gate_passed"] is False and summary["main_model_updates"] == 0
    assert summary["sidecar_updates_after_e127"] == summary["sealed_candidate_output_reads"] == 0
    report = {"status": "PASS_DESCRIPTIVE_FIT_CHECK_AUDIT", "numeric_fields": fields,
              "max_replay_abs": max_replay, "e127_rejection_unchanged": True,
              "postmortem_summary_sha256": digest(OUT / "postmortem_summary.json")}
    out = OUT / "postmortem_verification.json"
    assert not out.exists(), "No overwrite"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
