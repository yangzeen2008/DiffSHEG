"""Independent E121-v2 lagged brow-correlation and flat-channel checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E114 = BASE / "causal_brow_state_screen_v1"
E120 = BASE / "brow_state_reconstruct_v1"
OUT = BASE / "brow_shape_alignment_v2"
LAGS = tuple(range(-5, 6))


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


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as b:
        pred, gt = b["generated"], b["target"]
        mean, std = b["face_mean"][:5], b["face_std"][:5]
    np.testing.assert_allclose(pred[:, 1:, :20], pred[:, :-1, 10:30], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(gt[:, 1:, :20], gt[:, :-1, 10:30])
    return (pred[:, :-1, 10:30, 141:146].astype(np.float64)*std+mean,
            gt[:, 1:, :20, 141:146].astype(np.float64)*std+mean)


def shape_pair(pred: np.ndarray, truth: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    if lag < 0:
        p, t = pred[..., -lag:, :], truth[..., :20+lag, :]
    else:
        p, t = pred[..., :20-lag, :], truth[..., lag:, :]
    return p-p.mean(axis=2, keepdims=True), t-t.mean(axis=2, keepdims=True)


def matrix(pred: np.ndarray, truth: np.ndarray, lag: int) -> np.ndarray:
    p, t = shape_pair(pred, truth, lag)
    a, b = p.reshape(-1, 5), t.reshape(-1, 5)
    result = np.full((5, 5), np.nan)
    for i in range(5):
        for j in range(5):
            denom = np.linalg.norm(a[:, i])*np.linalg.norm(b[:, j])
            if denom > 1e-12:
                result[i, j] = np.dot(a[:, i], b[:, j])/denom
    return result


def main() -> None:
    p, s = (read(OUT / name) for name in ("protocol.json", "summary.json"))
    assert p["experiment"] == "E121-v2" and s["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert tuple(p["lags"]) == tuple(s["lags"]) == LAGS
    assert s["new_model_calls"] == s["main_model_updates"] == 0
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert digest(ROOT / "assets/audit_v5_brow_shape_alignment_v2.py") == s["analysis_script_sha256"]
    for name, path in (("prior_fit", E114 / "rollouts.npz"),
                       ("fresh_check", E120 / "check_rollouts.npz")):
        pred, truth = load(path)
        panel = s["cohorts"][name]
        assert len(panel["curve"]) == len(panel["shuffled_window_control"]) == 11
        observed = []
        for row in panel["curve"]:
            lag = row["lag_frames"]
            m = matrix(pred, truth, lag)
            saved = np.array([[float("nan") if v is None else v for v in line]
                              for line in row["pearson_5x5"]])
            np.testing.assert_allclose(m, saved, atol=1e-12, rtol=0, equal_nan=True)
            diagonal = np.diag(m)
            valid = np.isfinite(diagonal)
            assert row["valid_diagonal_channels"] == int(np.sum(valid))
            np.testing.assert_allclose(row["diagonal_mean"], np.mean(diagonal[valid]), atol=1e-12, rtol=0)
            score = float(np.mean(np.abs(diagonal[valid])))
            np.testing.assert_allclose(row["diagonal_mean_abs"], score, atol=1e-12, rtol=0)
            observed.append(score)
            control = panel["shuffled_window_control"][lag+5]
            assert control["lag_frames"] == lag
            cm = matrix(pred, np.roll(truth, 5, axis=1), lag)
            cd = np.diag(cm)
            np.testing.assert_allclose(control["diagonal_mean_abs"],
                                       np.mean(np.abs(cd[np.isfinite(cd)])), atol=1e-12, rtol=0)
        assert panel["best_lag_by_abs_diagonal"] == LAGS[int(np.argmax(observed))]
        np.testing.assert_allclose(panel["best_lag_score"], max(observed), atol=1e-12, rtol=0)
        np.testing.assert_allclose(panel["lag0_score"], observed[5], atol=1e-12, rtol=0)
        for ci, item in enumerate(panel["per_clip"]):
            m = matrix(pred[ci:ci+1], truth[ci:ci+1], 0)
            diagonal = np.diag(m)
            valid = np.isfinite(diagonal)
            assert item["lag0_valid_diagonal_channels"] == int(np.sum(valid))
            np.testing.assert_allclose(item["lag0_diagonal_mean_abs"],
                                       np.mean(np.abs(diagonal[valid])), atol=1e-12, rtol=0)
            _, gt_shape = shape_pair(pred[ci:ci+1], truth[ci:ci+1], 0)
            flat = np.where(np.sum(gt_shape**2, axis=(0, 1, 2)) <= 1e-12)[0].tolist()
            assert item["lag0_flat_gt_channels"] == flat
    with np.load(E120 / "estimator.npz", allow_pickle=False) as b:
        gain = b["shape_gain"]
    old_pred, old_gt = load(E114 / "rollouts.npz")
    a, b = shape_pair(old_pred, old_gt, 0)
    expected_gain = np.clip(np.sum(a*b, axis=(0, 1, 2))/np.sum(a*a, axis=(0, 1, 2)), 0, 2)
    np.testing.assert_allclose(gain, expected_gain, atol=1e-12, rtol=0)
    np.testing.assert_allclose(s["frozen_e120_shape_gain"], gain, atol=1e-12, rtol=0)
    write(OUT / "verification.json", {"status": "PASS", "checks": [
        "frozen input/source hashes", "independent Pearson correlation with null flat channels",
        "all lag and shuffled-control matrices", "clip flat-channel masks and scores",
        "E120 shape-gain identity"]})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_DESCRIPTIVE",
                                     "v1_stopped_zero_variance": True,
                                     "new_model_calls": 0, "main_model_updates": 0,
                                     "summary_sha256": digest(OUT / "summary.json"),
                                     "verifier_sha256": digest(Path(__file__))})
    print("PASS E121-v2")


if __name__ == "__main__":
    main()
