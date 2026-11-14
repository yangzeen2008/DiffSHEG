"""E119: quantify structured generated brow-prefix error versus training noise."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E114 = BASE / "causal_brow_state_screen_v1"
E118 = BASE / "face_prefix_groups_v1"
OUT = BASE / "brow_prefix_train_gap_v1"
CONFIG = BASE / "late_lr_pair_v1/config.json"
TRAIN_STD = .02
PREFIX = 20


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


def prepare() -> None:
    assert not OUT.exists(), "Preserve evidence; no overwrite"
    cfg = read(CONFIG)
    assert cfg["fm_prefix_condition"] and cfg["fm_prefix_frames"] == PREFIX
    assert cfg["fm_prefix_context_noise_std"] == TRAIN_STD
    assert read(E118 / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    inputs = [E114 / name for name in ("protocol.json", "run.json", "rollouts.npz")]
    inputs += [E118 / name for name in ("protocol.json", "summary.json", "completion.json")]
    inputs += [CONFIG]
    sources = [ROOT / relative for relative in (
        "utils/prefix_conditioning.py", "models/flow_matching.py", "trainers/ddpm_beat_trainer.py",
        "assets/audit_v5_brow_prefix_train_gap.py")]
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E119",
        "question": "How much of generated brow5 known-prefix error is a persistent 20-frame offset versus within-prefix shape, compared with the actual iid Gaussian training context noise?",
        "source_hashes": {path.relative_to(ROOT).as_posix(): digest(path) for path in sources},
        "input_hashes": {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        "window_contract": "On E114's 12 clips, windows1:16, generated previous output frames10:30 must equal next output known frames0:20, aligned with next GT frames0:20. Use brow5 channels141:146; no sealed output.",
        "predeclared_metrics": "In normalized and physical brow units: pooled/clip/window RMS generated-minus-GT known-prefix error; orthogonal per-window temporal mean and centered-shape RMS/energy; input centered-amplitude ratio; window mean-error quantiles. Compare normalized mean and shape RMS to exact iid training-noise expectations sigma/sqrt(20) and sigma*sqrt(19/20), sigma=.02. Also report full face51 mean/shape normalized gap. No model updates or new sampling.",
        "interpretation_gate": "If generated mean or centered-shape gap is materially larger than the corresponding training-noise expectation, iid .02 augmentation is not distribution-matched. This alone cannot show learnability, suitable augmentation size, or a quality improvement; no proposal to inflate Gaussian noise or train.",
        "budget": {"new_model_calls": 0, "main_model_updates": 0, "max_analysis_seconds": 20},
        "limits": "Original FM has seen these train-cache clips; 15 windows per clip overlap, only historical input error, no counterfactual output or full closed-loop quality. E099 already found a large mean-gap on different known windows; this is a 12-clip replication with mean/shape separation.",
    })
    print("PREPARED E119")


def main() -> None:
    p = read(OUT / "protocol.json")
    assert p["experiment"] == "E119" and not (OUT / "summary.json").exists()
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
        generated, target = bank["generated"], bank["target"]
        face_std = bank["face_std"].astype(np.float64)
    assert generated.shape == target.shape == (12, 16, 34, 192)
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    selected = read(E114 / "protocol.json")["selected_clips"]
    assert len(selected) == 12
    pred = generated[:, :-1, 10:30, 141:192].astype(np.float64)
    gt = target[:, 1:, :20, 141:192].astype(np.float64)
    diff = pred - gt
    err_mean = diff.mean(axis=-2, keepdims=True)
    err_shape = diff-err_mean
    np.testing.assert_allclose(rms(diff)**2, rms(err_mean)**2+rms(err_shape)**2,
                               atol=1e-12, rtol=0)
    brow_diff, brow_mean, brow_shape = diff[..., :5], err_mean[..., :5], err_shape[..., :5]
    def panel(error: np.ndarray, std: np.ndarray | None = None) -> dict:
        mean = error.mean(axis=-2, keepdims=True)
        shape = error-mean
        if std is not None:
            error, mean, shape = error*std, mean*std, shape*std
        total, persistent, dynamic = rms(error), rms(mean), rms(shape)
        return {"total_rms": total, "window_mean_rms": persistent,
                "centered_shape_rms": dynamic,
                "mean_error_energy_share": persistent**2/total**2}
    brow_normalized = panel(brow_diff)
    brow_physical = panel(brow_diff, face_std[:5])
    face_normalized = panel(diff)
    expected_mean = TRAIN_STD/np.sqrt(PREFIX)
    expected_shape = TRAIN_STD*np.sqrt((PREFIX-1)/PREFIX)
    training_noise = {"normalized_per_frame_std": TRAIN_STD,
                      "normalized_window_mean_rms": expected_mean,
                      "normalized_centered_shape_rms": expected_shape,
                      "brow_mean_gap_ratio": brow_normalized["window_mean_rms"]/expected_mean,
                      "brow_shape_gap_ratio": brow_normalized["centered_shape_rms"]/expected_shape,
                      "face51_mean_gap_ratio": face_normalized["window_mean_rms"]/expected_mean,
                      "face51_shape_gap_ratio": face_normalized["centered_shape_rms"]/expected_shape}
    gt_centered = gt[..., :5]-gt[..., :5].mean(axis=-2, keepdims=True)
    pred_centered = pred[..., :5]-pred[..., :5].mean(axis=-2, keepdims=True)
    brow_amp = rms(pred_centered*face_std[:5])/rms(gt_centered*face_std[:5])
    per_window_mean_physical = np.sqrt(np.mean((brow_mean[..., 0, :]*face_std[:5])**2, axis=-1))
    by_clip = []
    for ci, item in enumerate(selected):
        g = gt_centered[ci]
        q = pred_centered[ci]
        by_clip.append({"clip": item["clip"], "speaker": item["speaker"], "prior_split": item["split"],
                        "brow_normalized": panel(brow_diff[ci]),
                        "brow_physical": panel(brow_diff[ci], face_std[:5]),
                        "brow_history_centered_amplitude_ratio_to_gt": rms(q*face_std[:5])/rms(g*face_std[:5]),
                        "n_overlapping_windows": 15})
    windows = [{"clip": item["clip"], "offset": offset,
                "brow_normalized": panel(brow_diff[ci, offset-1]),
                "brow_physical": panel(brow_diff[ci, offset-1], face_std[:5])}
               for ci, item in enumerate(selected) for offset in range(1, 16)]
    summary = {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
               "n_clips": 12, "n_overlapping_windows": 180,
               "brow_normalized": brow_normalized, "brow_physical": brow_physical,
               "face51_normalized": face_normalized, "training_noise": training_noise,
               "brow_generated_history_centered_amplitude_ratio_to_gt": brow_amp,
               "per_window_physical_mean_error_rms_quantiles": {
                   str(q): float(np.quantile(per_window_mean_physical, q)) for q in (0., .5, .9, .95, 1.)},
               "by_clip": by_clip, "windows": windows,
               "new_model_calls": 0, "main_model_updates": 0,
               "analysis_script_sha256": digest(Path(__file__)), "limits": p["limits"]}
    write(OUT / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("brow_normalized", "brow_physical",
                                                 "face51_normalized", "training_noise",
                                                 "brow_generated_history_centered_amplitude_ratio_to_gt",
                                                 "per_window_physical_mean_error_rms_quantiles")}, indent=2))


if __name__ == "__main__":
    {"prepare": prepare, "run": main}[sys.argv[1]]()
