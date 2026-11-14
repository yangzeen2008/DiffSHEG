"""E121: fixed-lag and channel-correlation audit of generated brow-history shape."""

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
V1 = BASE / "brow_shape_alignment_v1"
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


def prepare() -> None:
    assert not OUT.exists(), "Preserve evidence; no overwrite"
    assert read(E120 / "completion.json")["status"] == "COMPLETE_VERIFIED_INPUT_SCREEN"
    assert read(V1 / "failure.json")["status"] == "STOPPED_BEFORE_SUMMARY"
    inputs = [E114 / name for name in ("protocol.json", "rollouts.npz", "completion.json")]
    inputs += [E120 / name for name in ("protocol.json", "check_rollouts.npz", "fit.json", "summary.json", "completion.json")]
    inputs += [V1 / name for name in ("protocol.json", "failure.json")]
    sources = [ROOT / "assets/audit_v5_brow_shape_alignment_v2.py",
               ROOT / "assets/screen_v5_causal_brow_state.py",
               ROOT / "assets/screen_v5_brow_state_reconstruct.py"]
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E121-v2",
        "question": "Are the near-zero E120 brow-shape gains explained by a simple +/-5-frame lag or a stable brow-channel misassignment?",
        "lags": LAGS, "cohorts": {"prior_fit": "E114 12 train clips x15 known-history windows",
                                     "fresh_check": "E120 four separate train clips x15 known-history windows"},
        "source_hashes": {x.relative_to(ROOT).as_posix(): digest(x) for x in sources},
        "input_hashes": {x.relative_to(ROOT).as_posix(): digest(x) for x in inputs},
        "alignment": "Use previous generated output frames10:30 and next GT frames0:20, physical brow channels141:146. At lag d>=0 pair generated times0:20-d with GT d:20; at d<0 pair generated -d:20 with GT 0:20+d. Demean each paired segment per window/channel before pooling Pearson cross-channel5x5. No time warping. Preserve all lags and per-clip results.",
        "control": "Circularly shift the 15 GT-history windows by five positions within each clip, then repeat lag correlations; this breaks local alignment while retaining each clip distribution, but overlapping windows mean it is only a descriptive control.",
        "metrics": "For each cohort and lag report full5x5 Pearson matrix, diagonal mean signed and absolute, per-channel diagonal; undefined correlations from zero-variance channels are null and excluded from means, with valid counts reported. At lag0 report each generated channel's maximum absolute target channel where defined. Descriptive best lag maximizes mean absolute valid diagonal in fixed -5..5 range. Check E114 zero-lag least-squares shape gains against E120 frozen fit. No selected-lag intervention, no correction/optimization.",
        "interpretation": "Only a coherent off-zero peak with consistent per-clip/channel pattern could motivate a fresh timing hypothesis; strong off-diagonal correlations alone do not prove a channel order bug because facial coefficients covary. Weak alignment does not prove information-theoretic impossibility or model architecture failure.",
        "budget": {"new_model_calls": 0, "main_model_updates": 0, "max_analysis_seconds": 20},
        "limits": "Both cohorts are train-cache clips for the original FM, windows overlap, and E120 checks were already inspected for a different estimator. v1 stopped at zero-variance GT channels and is retained. This is a descriptive input-output alignment audit, not an independent holdout or deployment method.",
    })
    print("PREPARED E121")


def paired(generated: np.ndarray, target: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    if lag >= 0:
        left = generated[..., :20-lag, :]
        right = target[..., lag:, :]
    else:
        left = generated[..., -lag:, :]
        right = target[..., :20+lag, :]
    assert left.shape == right.shape and left.shape[-1] == 5
    left = left-left.mean(axis=-2, keepdims=True)
    right = right-right.mean(axis=-2, keepdims=True)
    return left, right


def correlation(generated: np.ndarray, target: np.ndarray, lag: int) -> np.ndarray:
    left, right = paired(generated, target, lag)
    left = left.reshape(-1, 5)
    right = right.reshape(-1, 5)
    numerator = left.T@right
    denominator = np.sqrt(np.sum(left*left, axis=0)[:, None]*np.sum(right*right, axis=0)[None, :])
    return np.divide(numerator, denominator, out=np.full((5, 5), np.nan), where=denominator > 1e-12)


def score(matrix: np.ndarray) -> tuple[float, int]:
    diagonal = np.diag(matrix)
    valid = np.isfinite(diagonal)
    assert np.any(valid)
    return float(np.mean(np.abs(diagonal[valid]))), int(np.sum(valid))


def safe_list(array: np.ndarray) -> list:
    return np.where(np.isfinite(array), array, None).tolist()


def load_histories(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as bank:
        generated, target = bank["generated"], bank["target"]
        mean, std = bank["face_mean"][:5].astype(np.float64), bank["face_std"][:5].astype(np.float64)
    assert generated.shape[1:] == target.shape[1:] == (16, 34, 192)
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    return (generated[:, :-1, 10:30, 141:146].astype(np.float64)*std+mean,
            target[:, 1:, :20, 141:146].astype(np.float64)*std+mean, std)


def analyze_cohort(generated: np.ndarray, target: np.ndarray, names: list[str]) -> dict:
    assert generated.shape == target.shape == (len(names), 15, 20, 5)
    curve = []
    for lag in LAGS:
        matrix = correlation(generated, target, lag)
        diagonal = np.diag(matrix)
        abs_score, valid_count = score(matrix)
        curve.append({"lag_frames": lag, "pearson_5x5": safe_list(matrix),
                      "diagonal": safe_list(diagonal),
                      "valid_diagonal_channels": valid_count,
                      "diagonal_mean": float(np.nanmean(diagonal)),
                      "diagonal_mean_abs": abs_score})
    shuffled = np.roll(target, 5, axis=1)
    control = [{"lag_frames": lag,
                "diagonal_mean_abs": score(correlation(generated, shuffled, lag))[0]}
               for lag in LAGS]
    best = max(curve, key=lambda x: x["diagonal_mean_abs"])
    zero = curve[LAGS.index(0)]
    zero_matrix = np.asarray(zero["pearson_5x5"])
    per_clip = []
    for ci, name in enumerate(names):
        rows = [correlation(generated[ci:ci+1], target[ci:ci+1], lag) for lag in LAGS]
        scores = [score(row)[0] for row in rows]
        zero_lag = rows[LAGS.index(0)]
        _, valid_count = score(zero_lag)
        _, right = paired(generated[ci:ci+1], target[ci:ci+1], 0)
        flat_gt = np.where(np.sum(right**2, axis=(0, 1, 2)) <= 1e-12)[0].tolist()
        per_clip.append({"clip": name,
                         "lag0_diagonal_mean_abs": scores[LAGS.index(0)],
                         "lag0_valid_diagonal_channels": valid_count,
                         "lag0_flat_gt_channels": flat_gt,
                         "best_lag_frames": LAGS[int(np.argmax(scores))],
                         "best_lag_diagonal_mean_abs": max(scores),
                         "lag0_diagonal": safe_list(np.diag(zero_lag))})
    return {"curve": curve, "shuffled_window_control": control,
            "best_lag_by_abs_diagonal": best["lag_frames"],
            "best_lag_score": best["diagonal_mean_abs"],
            "lag0_score": zero["diagonal_mean_abs"],
            "lag0_each_generated_channel_best_abs_target_index": np.nanargmax(np.abs(zero_matrix), axis=1).tolist(),
            "per_clip": per_clip}


def run() -> None:
    p = read(OUT / "protocol.json")
    assert p["experiment"] == "E121-v2" and tuple(p["lags"]) == LAGS
    assert not (OUT / "summary.json").exists()
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    prior_g, prior_t, prior_std = load_histories(E114 / "rollouts.npz")
    fresh_g, fresh_t, fresh_std = load_histories(E120 / "check_rollouts.npz")
    np.testing.assert_array_equal(prior_std, fresh_std)
    prior_names = [x["clip"] for x in read(E114 / "protocol.json")["selected_clips"]]
    fresh_names = [x["clip"] for x in read(E120 / "protocol.json")["selected_check_clips"]]
    assert not set(prior_names) & set(fresh_names)
    with np.load(E120 / "estimator.npz", allow_pickle=False) as bank:
        frozen_gain = bank["shape_gain"]
    left, right = paired(prior_g, prior_t, 0)
    gain = np.clip(np.sum(left*right, axis=(0, 1, 2))/np.sum(left*left, axis=(0, 1, 2)), 0, 2)
    np.testing.assert_allclose(gain, frozen_gain, atol=1e-12, rtol=0)
    cohorts = {"prior_fit": analyze_cohort(prior_g, prior_t, prior_names),
               "fresh_check": analyze_cohort(fresh_g, fresh_t, fresh_names)}
    write(OUT / "summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                                 "lags": LAGS, "cohorts": cohorts,
                                 "frozen_e120_shape_gain": frozen_gain.tolist(),
                                 "new_model_calls": 0, "main_model_updates": 0,
                                 "analysis_script_sha256": digest(Path(__file__)),
                                 "limits": p["limits"]})
    print(json.dumps({name: {"best_lag": row["best_lag_by_abs_diagonal"],
                            "best_score": row["best_lag_score"], "lag0_score": row["lag0_score"],
                            "channel_matches_at_zero": row["lag0_each_generated_channel_best_abs_target_index"],
                            "per_clip": row["per_clip"]}
                      for name, row in cohorts.items()}, indent=2))


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
