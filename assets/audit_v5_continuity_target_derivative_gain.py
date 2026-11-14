"""Read-only decomposition of the failed E132 quintic correction.

Uses the frozen four-fit-clip rollout only. The three polynomial terms are an
exact algebraic decomposition, not new candidate trajectories or quality gates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets"))
import screen_v5_continuity_target_fit as fit

BASE = fit.BASE
OUT = BASE / "continuity_target_derivative_gain_v1"
SOURCE = BASE / "continuity_target_fit_v1/fit_rollout.npz"
REPORT = BASE / "continuity_target_fit_eval_v2/report.json"


def rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(value), dtype=np.float64)))


def basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.arange(1, 15, dtype=np.float64)/14
    h0 = 1 - 10*u**3 + 15*u**4 - 6*u**5
    h1 = u - 6*u**3 + 8*u**4 - 3*u**5
    h2 = .5*u**2 - 1.5*u**3 + 1.5*u**4 - .5*u**5
    assert max(abs(h0[-1]), abs(h1[-1]), abs(h2[-1])) < 1e-13
    return h0, h1, h2


def components(history: np.ndarray) -> dict[str, np.ndarray]:
    e17, e18, e19 = [history[:, i].astype(np.float64) for i in range(3)]
    d1 = e19 - e18
    d2 = e19 - 2*e18 + e17
    h0, h1, h2 = basis()
    tail = (1,) * (e19.ndim-1)
    return {
        "position": e19[:, None]*h0.reshape(1, 14, *tail),
        "first_derivative": (14*d1)[:, None]*h1.reshape(1, 14, *tail),
        "second_derivative": (14**2*d2)[:, None]*h2.reshape(1, 14, *tail),
        "history_position": e19,
        "history_d1": d1,
        "history_d2": d2,
    }


def summary(value: dict[str, np.ndarray], vector: bool,
            selection: slice) -> dict:
    pos = value["position"][selection, :10]
    first = value["first_derivative"][selection, :10]
    second = value["second_derivative"][selection, :10]
    total = pos + first + second
    derivative = first + second
    if vector:
        pos_mag = np.rad2deg(np.linalg.norm(pos, axis=-1))
        first_mag = np.rad2deg(np.linalg.norm(first, axis=-1))
        second_mag = np.rad2deg(np.linalg.norm(second, axis=-1))
        total_mag = np.rad2deg(np.linalg.norm(total, axis=-1))
        derivative_mag = np.rad2deg(np.linalg.norm(derivative, axis=-1))
        hist = [np.rad2deg(np.linalg.norm(value[key][selection], axis=-1))
                for key in ("history_position", "history_d1", "history_d2")]
        branch_rate = float(np.mean(total_mag > 180))
        unit = "deg"
    else:
        pos_mag, first_mag, second_mag, total_mag, derivative_mag = (
            pos, first, second, total, derivative)
        hist = [value[key][selection] for key in
                ("history_position", "history_d1", "history_d2")]
        branch_rate = None
        unit = "physical_coefficient"
    return {
        "unit": unit,
        "history_e19_rms": rms(hist[0]),
        "history_first_difference_rms": rms(hist[1]),
        "history_second_difference_rms": rms(hist[2]),
        "committed_position_term_rms": rms(pos_mag),
        "committed_first_derivative_term_rms": rms(first_mag),
        "committed_second_derivative_term_rms": rms(second_mag),
        "committed_derivative_sum_rms": rms(derivative_mag),
        "committed_total_tangent_rms": rms(total_mag),
        "committed_total_tangent_p95_abs": float(np.percentile(np.abs(total_mag), 95)),
        "committed_derivative_magnitude_exceeds_position_rate": float(
            np.mean(np.abs(derivative_mag) > np.abs(pos_mag))),
        "committed_second_term_magnitude_exceeds_first_rate": float(
            np.mean(np.abs(second_mag) > np.abs(first_mag))),
        "committed_tangent_over_180deg_rate": branch_rate,
    }


def main() -> None:
    OUT.mkdir(exist_ok=False)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["status"] == "FIT_FAIL_STOP"
    assert report["source_fit_rollout_sha256"] == fit.preflight.digest(SOURCE)
    assert fit.preflight.digest(fit.preflight.CANDIDATE) == fit.preflight.EXPECTED["candidate"]
    with np.load(SOURCE) as loaded:
        pred = loaded["prediction"]
        gt = loaded["target"]
    assert pred.shape == gt.shape == (4, 4, 34, 192)
    pred = pred[1:].transpose(1, 0, 2, 3).reshape(12, 34, 192)
    gt = gt[1:].transpose(1, 0, 2, 3).reshape(12, 34, 192)
    mean = np.load(fit.CACHE / "axis_angle_mean.npy")
    std = np.maximum(np.load(fit.CACHE / "axis_angle_std.npy"), .01)
    p_rot = fit.prior.rotations(pred, mean, std)
    g_rot = fit.prior.rotations(gt, mean, std)
    relative = p_rot[:, 17:20] @ np.swapaxes(g_rot[:, 17:20], -1, -2)
    rotation_history = fit.rotvec(relative)
    face_mean = np.load(fit.CACHE / "facial52/json_mean.npy").astype(np.float64)
    face_std = np.load(fit.CACHE / "facial52/json_std.npy").astype(np.float64)
    p_face = pred[..., 141:].astype(np.float64)*face_std + face_mean
    g_face = gt[..., 141:].astype(np.float64)*face_std + face_mean
    face_history = p_face[:, 17:20] - g_face[:, 17:20]
    rotation = components(rotation_history)
    face = components(face_history)
    rotation_quintic, rc = fit.quintic(rotation_history)
    face_quintic, fc = fit.quintic(face_history)
    rotation_max = float(np.max(np.abs(
        rotation["position"] + rotation["first_derivative"] +
        rotation["second_derivative"] - rotation_quintic)))
    face_max = float(np.max(np.abs(
        face["position"] + face["first_derivative"] +
        face["second_derivative"] - face_quintic)))
    assert rotation_max < 1e-11 and face_max < 1e-11
    assert max(rc.values()) < 1e-8 and max(fc.values()) < 1e-8
    pooled = {"all_rotations": summary(rotation, True, slice(None)),
              "arms": summary({key: value[:, :, fit.ARMS] if value.ndim == 4 else value[:, fit.ARMS]
                               for key, value in rotation.items()}, True, slice(None)),
              "fingers": summary({key: value[:, :, fit.FINGERS] if value.ndim == 4 else value[:, fit.FINGERS]
                                  for key, value in rotation.items()}, True, slice(None)),
              "face": summary(face, False, slice(None))}
    clips = []
    for i, clip in enumerate(report["fit_clips"]):
        sl = slice(3*i, 3*i+3)
        clips.append({"clip": clip["clip"], "speaker": clip["speaker"],
                      "arms": summary({key: value[:, :, fit.ARMS] if value.ndim == 4 else value[:, fit.ARMS]
                                       for key, value in rotation.items()}, True, sl),
                      "face": summary(face, False, sl)})
    h0, h1, h2 = basis()
    result = {
        "status": "READ_ONLY_DECOMPOSITION",
        "source_fit_rollout_sha256": fit.preflight.digest(SOURCE),
        "source_corrected_report_sha256": fit.preflight.digest(REPORT),
        "new_model_windows": 0, "optimizer_updates": 0, "check_clips_opened": False,
        "definition": "e(s)=h0(s/14)e19 + h1(s/14)(14*d1) + h2(s/14)(14^2*d2); d1=e19-e18, d2=e19-2e18+e17; each term is algebraic, not a new trajectory or independent cause.",
        "basis_committed_max_abs": {"h0": float(np.max(np.abs(h0[:10]))),
                                     "14_h1": float(np.max(np.abs(14*h1[:10]))),
                                     "196_h2": float(np.max(np.abs(196*h2[:10])))},
        "reconstruction_max_abs": {"rotvec_radians": rotation_max,
                                    "face_coefficient": face_max},
        "pooled": pooled, "by_clip": clips,
        "limits": "The 12 continuation windows overlap within four clips. A component RMS or dominance rate is descriptive; nonlinear SO(3) pose errors and interaction/cancellation do not permit causal energy attribution. No check or holdout outputs were opened.",
    }
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "basis_max": result["basis_committed_max_abs"],
                      "pooled": pooled}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
