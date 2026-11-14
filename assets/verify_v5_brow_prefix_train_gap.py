"""Independent arithmetic and provenance checks for E119."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E114 = BASE / "causal_brow_state_screen_v1"
OUT = BASE / "brow_prefix_train_gap_v1"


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


def check_panel(data: np.ndarray, panel: dict) -> None:
    nrows = data.shape[0]*data.shape[1]
    means = data.sum(axis=2)/20
    centered = data-means[:, :, None, :]
    total = float(np.sqrt(np.sum(data*data)/(nrows*20*data.shape[-1])))
    persistent = float(np.sqrt(np.sum(means*means)/(nrows*data.shape[-1])))
    shape = float(np.sqrt(np.sum(centered*centered)/(nrows*20*data.shape[-1])))
    np.testing.assert_allclose(panel["total_rms"], total, atol=1e-12, rtol=0)
    np.testing.assert_allclose(panel["window_mean_rms"], persistent, atol=1e-12, rtol=0)
    np.testing.assert_allclose(panel["centered_shape_rms"], shape, atol=1e-12, rtol=0)
    np.testing.assert_allclose(panel["mean_error_energy_share"], persistent**2/total**2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(total**2, persistent**2+shape**2, atol=1e-12, rtol=0)


def main() -> None:
    p, s = (read(OUT / name) for name in ("protocol.json", "summary.json"))
    assert p["experiment"] == "E119" and s["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert s["new_model_calls"] == s["main_model_updates"] == 0
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert digest(ROOT / "assets/audit_v5_brow_prefix_train_gap.py") == s["analysis_script_sha256"]
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
        pred, truth = bank["generated"], bank["target"]
        std = bank["face_std"][:5].astype(np.float64)
    assert pred.shape == truth.shape == (12, 16, 34, 192)
    np.testing.assert_allclose(pred[:, 1:, :20], pred[:, :-1, 10:30], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(truth[:, 1:, :20], truth[:, :-1, 10:30])
    diff = pred[:, :-1, 10:30, 141:192].astype(np.float64)-truth[:, 1:, :20, 141:192].astype(np.float64)
    check_panel(diff[..., :5], s["brow_normalized"])
    check_panel(diff[..., :5]*std, s["brow_physical"])
    check_panel(diff, s["face51_normalized"])
    for ci, clip in enumerate(s["by_clip"]):
        check_panel(diff[ci:ci+1, ..., :5], clip["brow_normalized"])
        check_panel(diff[ci:ci+1, ..., :5]*std, clip["brow_physical"])
    assert len(s["windows"]) == 180 and len(s["by_clip"]) == 12
    expected_mean = .02/np.sqrt(20)
    expected_shape = .02*np.sqrt(19/20)
    noise = s["training_noise"]
    np.testing.assert_allclose(noise["normalized_window_mean_rms"], expected_mean, atol=1e-15, rtol=0)
    np.testing.assert_allclose(noise["normalized_centered_shape_rms"], expected_shape, atol=1e-15, rtol=0)
    np.testing.assert_allclose(noise["brow_mean_gap_ratio"], s["brow_normalized"]["window_mean_rms"]/expected_mean, atol=1e-10, rtol=0)
    np.testing.assert_allclose(noise["brow_shape_gap_ratio"], s["brow_normalized"]["centered_shape_rms"]/expected_shape, atol=1e-10, rtol=0)
    brow_pred = pred[:, :-1, 10:30, 141:146].astype(np.float64)
    brow_gt = truth[:, 1:, :20, 141:146].astype(np.float64)
    cp = brow_pred-brow_pred.mean(axis=2, keepdims=True)
    cg = brow_gt-brow_gt.mean(axis=2, keepdims=True)
    amplitude_ratio = np.sqrt(np.mean((cp*std)**2)/np.mean((cg*std)**2))
    np.testing.assert_allclose(s["brow_generated_history_centered_amplitude_ratio_to_gt"], amplitude_ratio, atol=1e-12, rtol=0)
    write(OUT / "verification.json", {"status": "PASS", "checks": [
        "frozen source/input hashes", "aligned generated-to-next-window GT prefixes",
        "separate sum-of-squares mean and centered-shape decomposition",
        "per-clip decomposition", "exact iid noise expectation and amplitude ratio"]})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_DESCRIPTIVE",
                                     "new_model_calls": 0, "main_model_updates": 0,
                                     "summary_sha256": digest(OUT / "summary.json"),
                                     "verifier_sha256": digest(Path(__file__))})
    print("PASS E119")


if __name__ == "__main__":
    main()
