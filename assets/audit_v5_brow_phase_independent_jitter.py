"""E122: separate physical brow jerk magnitude from time-matched error."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E114 = BASE / "causal_brow_state_screen_v1"
E120 = BASE / "brow_state_reconstruct_v1"
E121 = BASE / "brow_shape_alignment_v2"
OUT = BASE / "brow_phase_independent_jitter_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def prepare() -> None:
    assert not OUT.exists(), "Preserve evidence; no overwrite"
    assert read(E121 / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    inputs = [E114 / name for name in ("protocol.json", "rollouts.npz", "completion.json")]
    inputs += [E120 / name for name in ("protocol.json", "check_rollouts.npz", "completion.json")]
    inputs += [E121 / name for name in ("protocol.json", "summary.json", "completion.json")]
    source = ROOT / "assets/audit_v5_brow_phase_independent_jitter.py"
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E122",
        "question": "After eliminating duplicate overlap frames, is brow jitter a physical excess in third-difference magnitude, or merely low time-matched correlation with GT?",
        "source_hashes": {source.relative_to(ROOT).as_posix(): digest(source)},
        "input_hashes": {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        "cohorts": {"prior_fit": "E114 12 clips", "fresh_check": "E120 4 disjoint clips"},
        "time_axis": "Per clip stitch first window frames0:30 plus each subsequent window's newly committed frames20:30; 180 unique frames. Verify generated and GT overlap identities. Analyze only endpoints t30:179, 15 later windows x10 frames, so every derivative is in a rolled/conditioned window and no endpoint is double-counted.",
        "metrics": "Physical brow5 third differences x[t]-3x[t-1]+3x[t-2]-x[t-3] at global t30:179. Split entry positions modulo10 0:2 (45 endpoints/clip) from interior3:9 (105 endpoints/clip). Report unpaired predicted/GT jerk RMS and ratio, time-matched jerk-error RMS, derivative cosine, committed brow RMSE/mean bias and within-clip centered amplitude ratio, pooled and by clip. Keep GT and predicted raw magnitudes, not only ratios.",
        "interpretation_gate": "Descriptive excess-high-frequency support requires both pooled entry and interior predicted/GT jerk RMS >1.2 in each cohort, with at least3/4 fresh clips and9/12 prior clips >1.2 in both segments. If not, avoid calling matched derivative error itself proof of absolute excess. No intervention or training gate.",
        "budget": {"new_model_calls": 0, "main_model_updates": 0, "max_analysis_seconds": 20},
        "limits": "Main FM trained on both train-cache cohorts; clips were inspected in prior different diagnostics. Physical third-difference magnitude is not perceptual jitter or naturalness, but avoids exact-phase dependence. Face only, not whole-body motion or lip sync.",
    })
    print("PREPARED E122")


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as bank:
        generated, target = bank["generated"], bank["target"]
        mean, std = bank["face_mean"][:5].astype(np.float64), bank["face_std"][:5].astype(np.float64)
    assert generated.shape == target.shape and generated.shape[1:] == (16, 34, 192)
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    def stitch(data: np.ndarray) -> np.ndarray:
        tail = data[:, 1:, 20:30, 141:146].reshape(len(data), 150, 5)
        whole = np.concatenate((data[:, 0, :30, 141:146], tail), axis=1)
        assert whole.shape == (len(data), 180, 5)
        return whole.astype(np.float64)*std+mean
    return stitch(generated), stitch(target)


def panel(pred: np.ndarray, gt: np.ndarray) -> dict:
    assert pred.shape == gt.shape and pred.shape[-1] == 5
    pred_rms, gt_rms = rms(pred), rms(gt)
    assert gt_rms > 1e-12
    dot = float(np.mean(pred*gt))
    matched = rms(pred-gt)
    np.testing.assert_allclose(matched**2, pred_rms**2+gt_rms**2-2*dot, atol=1e-12, rtol=0)
    return {"pred_rms": pred_rms, "gt_rms": gt_rms,
            "pred_to_gt_rms_ratio": pred_rms/gt_rms,
            "matched_error_rms": matched, "derivative_cosine": dot/(pred_rms*gt_rms)}


def analyze(pred: np.ndarray, gt: np.ndarray) -> dict:
    assert pred.shape == gt.shape and pred.shape[1:] == (180, 5)
    dp = pred[:, 3:] - 3*pred[:, 2:-1] + 3*pred[:, 1:-2] - pred[:, :-3]
    dg = gt[:, 3:] - 3*gt[:, 2:-1] + 3*gt[:, 1:-2] - gt[:, :-3]
    dp, dg = dp[:, 27:], dg[:, 27:]
    assert dp.shape == dg.shape == (len(pred), 150, 5)
    entry_mask = np.arange(150)%10 < 3
    committed_pred, committed_gt = pred[:, 30:180], gt[:, 30:180]
    bias = (committed_pred-committed_gt).mean(axis=1, keepdims=True)
    pc = committed_pred-committed_pred.mean(axis=1, keepdims=True)
    gc = committed_gt-committed_gt.mean(axis=1, keepdims=True)
    return {"entry": panel(dp[:, entry_mask], dg[:, entry_mask]),
            "interior": panel(dp[:, ~entry_mask], dg[:, ~entry_mask]),
            "committed_brow_rmse": rms(committed_pred-committed_gt),
            "committed_brow_mean_bias_rms": rms(bias),
            "within_clip_centered_amplitude_ratio_to_gt": rms(pc)/rms(gc)}


def run() -> None:
    p = read(OUT / "protocol.json")
    assert p["experiment"] == "E122" and not (OUT / "summary.json").exists()
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    cohorts = {}
    for name, path, proto in (("prior_fit", E114 / "rollouts.npz", E114 / "protocol.json"),
                              ("fresh_check", E120 / "check_rollouts.npz", E120 / "protocol.json")):
        pred, gt = load(path)
        selected = read(proto)["selected_clips" if name == "prior_fit" else "selected_check_clips"]
        assert len(selected) == len(pred)
        pooled = analyze(pred, gt)
        by_clip = [{"clip": item["clip"], "speaker": item["speaker"],
                    "metrics": analyze(pred[ci:ci+1], gt[ci:ci+1])}
                   for ci, item in enumerate(selected)]
        cohorts[name] = {"n_clips": len(selected), "unique_committed_frames_per_clip": 150,
                         "entry_endpoints_per_clip": 45, "interior_endpoints_per_clip": 105,
                         "pooled": pooled, "by_clip": by_clip}
    gate = {name: {
        "pooled_entry_gt_1p2": row["pooled"]["entry"]["pred_to_gt_rms_ratio"] > 1.2,
        "pooled_interior_gt_1p2": row["pooled"]["interior"]["pred_to_gt_rms_ratio"] > 1.2,
        "clips_both_gt_1p2": sum(clip["metrics"]["entry"]["pred_to_gt_rms_ratio"] > 1.2 and
                                   clip["metrics"]["interior"]["pred_to_gt_rms_ratio"] > 1.2
                                   for clip in row["by_clip"]),
    } for name, row in cohorts.items()}
    gate["descriptive_excess_high_frequency_supported"] = (
        all(gate[name]["pooled_entry_gt_1p2"] and gate[name]["pooled_interior_gt_1p2"] for name in ("prior_fit", "fresh_check"))
        and gate["prior_fit"]["clips_both_gt_1p2"] >= 9
        and gate["fresh_check"]["clips_both_gt_1p2"] >= 3)
    write(OUT / "summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                                 "cohorts": cohorts, "gate": gate,
                                 "new_model_calls": 0, "main_model_updates": 0,
                                 "analysis_script_sha256": digest(Path(__file__)),
                                 "limits": p["limits"]})
    print(json.dumps({"pooled": {name: row["pooled"] for name, row in cohorts.items()},
                      "gate": gate}, indent=2))


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
