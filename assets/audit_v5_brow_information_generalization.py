"""E128 descriptive fit/check failure-mode audit of the rejected E127 candidate."""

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
    assert not path.exists(), "No overwrite"
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(a*a)))


def score(pred: np.ndarray, gt: np.ndarray) -> dict:
    assert pred.shape == gt.shape and pred.shape[-2:] == (20, 5)
    err = pred-gt
    bias = np.mean(err, axis=-2, keepdims=True)
    pc = pred-pred.mean(axis=-2, keepdims=True)
    tc = gt-gt.mean(axis=-2, keepdims=True)
    mse = float(np.mean(np.asarray(err, dtype=np.float64)**2))
    return {"position_mse": mse, "position_rmse": float(np.sqrt(mse)),
            "mean_error_rms": rms(bias),
            "centered_shape_error_rms": rms(err-bias),
            "matched_third_difference_error_rms": rms(np.diff(pred, n=3, axis=-2)-np.diff(gt, n=3, axis=-2)),
            "centered_amplitude_ratio_to_gt": rms(pc)/rms(tc)}


def main() -> None:
    assert not (OUT / "postmortem_summary.json").exists()
    p, e127, split, candidate = (read(name) for name in
                                 ("postmortem_protocol.json", "summary.json", "protocol.json", "candidate_protocol.json"))
    assert p["experiment"] == "E128" and e127["input_gate_passed"] is False
    assert read("completion.json")["status"] == p["frozen_e127_completion_status"]
    for name, expected in p["inputs_sha256"].items():
        assert digest(OUT / name) == expected, name
    assert digest(ROOT / candidate["candidate_source"]) == candidate["candidate_source_sha256"]
    sidecar = torch.load(str(OUT / "sidecar_fit.pt"), map_location="cpu")
    model = BrowDynamicState(sidecar["model"]["face_mean"], sidecar["model"]["face_std"])
    model.load_state_dict(sidecar["model"], strict=True)
    model.eval()
    with np.load(OUT / "fit_rollouts.npz", allow_pickle=False) as bank:
        fg, ft, fm, fh, fs = (bank[key] for key in
                             ("generated", "target", "mel", "hubert", "speaker"))
        mean, std = bank["face_mean"][:5], bank["face_std"][:5]
    with np.load(OUT / "check_rollouts.npz", allow_pickle=False) as bank:
        cg, ct, cm, ch, cs = (bank[key] for key in
                             ("generated", "target", "mel", "hubert", "speaker"))
        np.testing.assert_array_equal(mean, bank["face_mean"][:5])
        np.testing.assert_array_equal(std, bank["face_std"][:5])
    assert fg.shape == ft.shape == (32, 16, 34, 192)
    assert cg.shape == ct.shape == (8, 16, 34, 192)
    np.testing.assert_array_equal(fg[:, 1:, :20], fg[:, :-1, 10:30])
    np.testing.assert_array_equal(cg[:, 1:, :20], cg[:, :-1, 10:30])
    fit_phys_target = ft[:, 1:, :20, 141:146].astype(np.float64)*std+mean
    fit_speaker = fs[:, 1:, 0].astype(int)
    constant_by_speaker = np.stack([fit_phys_target[fit_speaker == s].mean(axis=(0, 1)) for s in range(4)])
    results = {}
    predictions = {}
    for split_name, g, t, mel, hubert, speaker in (
            ("fit", fg, ft, fm, fh, fs), ("check", cg, ct, cm, ch, cs)):
        n = g.shape[0]
        raw_norm = g[:, 1:, :20].astype(np.float32)
        truth = t[:, 1:, :20, 141:146].astype(np.float64)*std+mean
        raw = raw_norm[..., 141:146].astype(np.float64)*std+mean
        sp = speaker[:, 1:, 0].reshape(n*15).astype(np.int64)
        constant = np.broadcast_to(constant_by_speaker[sp].reshape(n, 15, 1, 5), raw.shape).copy()
        mel_x = mel[:, 1:, :20].reshape(n*15, 20, 128).astype(np.float32)
        hubert_x = hubert[:, 1:, :20].reshape(n*15, 20, 1024).astype(np.float32)
        mel_z = (mel_x-sidecar["mel_mean"])/sidecar["mel_std"]
        hubert_z = (hubert_x-sidecar["hubert_mean"])/sidecar["hubert_std"]
        with torch.no_grad():
            preclip = model(torch.from_numpy(raw_norm.reshape(n*15, 20, 192)),
                            torch.from_numpy(np.clip(mel_z, -5, 5)),
                            torch.from_numpy(np.clip(hubert_z, -5, 5)),
                            torch.from_numpy(sp)).numpy().reshape(n, 15, 20, 5).astype(np.float64)
        pred = np.clip(preclip, 0, 1)
        if split_name == "check":
            with np.load(OUT / "input_predictions.npz", allow_pickle=False) as bank:
                for name, value in (("raw", raw), ("truth", truth),
                                    ("fit_only_speaker_constant", constant),
                                    ("preclip", preclip), ("candidate", pred)):
                    np.testing.assert_allclose(value, bank[name], atol=1e-7, rtol=0)
        variants = {"raw_generated": raw, "fit_only_speaker_constant": constant, "candidate": pred}
        pooled = {key: score(value, truth) for key, value in variants.items()}
        if split_name == "check":
            for key in variants:
                for metric_name in ("position_mse", "position_rmse", "centered_shape_error_rms",
                                    "matched_third_difference_error_rms", "centered_amplitude_ratio_to_gt"):
                    assert abs(pooled[key][metric_name]-e127["pooled"][key][metric_name]) < 1e-9
        selected = [item for item in split["selected_clips"] if item["split"] == split_name]
        assert len(selected) == n
        by_clip = [{"clip": item["clip"], "speaker": item["speaker"],
                    "metrics": {key: score(value[i], truth[i]) for key, value in variants.items()}}
                   for i, item in enumerate(selected)]
        results[split_name] = {
            "source_clips": n, "overlapping_conditioned_windows": n*15,
            "pooled": pooled, "by_clip": by_clip,
            "preclip_out_of_range_fraction": float(np.mean((preclip < -1e-6) | (preclip > 1+1e-6))),
            "feature_scale": {
                "generated_normalized_fraction_abs_gt5": float(np.mean(np.abs(raw_norm) > 5)),
                "mel_fit_standardized_fraction_abs_gt5": float(np.mean(np.abs(mel_z) > 5)),
                "hubert_fit_standardized_fraction_abs_gt5": float(np.mean(np.abs(hubert_z) > 5)),
                "mel_fit_standardized_rms": rms(mel_z),
                "hubert_fit_standardized_rms": rms(hubert_z),
            },
        }
        predictions[split_name + "_preclip"] = preclip
        predictions[split_name + "_candidate"] = pred
    fit_m = results["fit"]["pooled"]
    check_m = results["check"]["pooled"]
    comparisons = {
        "candidate_position_mse_check_over_fit": check_m["candidate"]["position_mse"]/fit_m["candidate"]["position_mse"],
        "raw_position_mse_check_over_fit": check_m["raw_generated"]["position_mse"]/fit_m["raw_generated"]["position_mse"],
        "speaker_constant_position_mse_check_over_fit": check_m["fit_only_speaker_constant"]["position_mse"]/fit_m["fit_only_speaker_constant"]["position_mse"],
        "candidate_vs_raw_position_mse_fit": fit_m["candidate"]["position_mse"]/fit_m["raw_generated"]["position_mse"],
        "candidate_vs_raw_position_mse_check": check_m["candidate"]["position_mse"]/check_m["raw_generated"]["position_mse"],
        "candidate_vs_raw_third_error_fit": fit_m["candidate"]["matched_third_difference_error_rms"]/fit_m["raw_generated"]["matched_third_difference_error_rms"],
        "candidate_vs_raw_third_error_check": check_m["candidate"]["matched_third_difference_error_rms"]/check_m["raw_generated"]["matched_third_difference_error_rms"],
    }
    assert all(np.isfinite(value) for value in comparisons.values())
    np.savez_compressed(OUT / "postmortem_predictions.npz", **predictions)
    write("postmortem_summary.json", {
        "status": "DESCRIPTIVE_PENDING_INDEPENDENT_VERIFICATION",
        "e127_rejection_unchanged": True,
        "fit_and_check": results, "comparisons": comparisons,
        "input_hashes": p["inputs_sha256"],
        "postmortem_predictions_sha256": digest(OUT / "postmortem_predictions.npz"),
        "analysis_source_sha256": digest(Path(__file__)),
        "main_model_updates": 0, "sidecar_updates_after_e127": 0,
        "sealed_candidate_output_reads": 0,
        "interpretation_limit": "Observed fit/check contrasts do not distinguish model overfitting, clip/session shift, information insufficiency, or original-FM training exposure without another preregistered intervention."
    })
    print(json.dumps({"status": "DESCRIPTIVE_PENDING_INDEPENDENT_VERIFICATION",
                      "fit": results["fit"]["pooled"], "check": results["check"]["pooled"],
                      "feature_scale": {key: value["feature_scale"] for key, value in results.items()},
                      "comparisons": comparisons}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
