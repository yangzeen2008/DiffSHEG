"""Correct E132 float32 polynomial arithmetic using frozen fit rollout only.

The candidate formula and gates are unchanged. This script does not run FM,
load a checkpoint, or open the reserved check clips.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import screen_v5_continuity_target_fit as fit

OUT = fit.BASE / "continuity_target_fit_eval_v2"
SOURCE = fit.BASE / "continuity_target_fit_v1"
SOURCE_SCRIPT_SHA256 = "2762b4c6ba30cfbcfb11296dd718625a494574c9c50a405f20b5486ea7cd1534"


def main() -> None:
    OUT.mkdir(exist_ok=False)
    archived = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    assert archived["status"] == "FIT_FAIL_STOP"
    assert fit.preflight.digest(Path(fit.__file__)) == SOURCE_SCRIPT_SHA256
    assert archived["fit_rollout_sha256"] == fit.preflight.digest(SOURCE / "fit_rollout.npz")
    assert fit.preflight.digest(fit.preflight.CANDIDATE) == fit.preflight.EXPECTED["candidate"]
    assert fit.preflight.digest(fit.preflight.SPLIT) == fit.preflight.EXPECTED["split"]
    with np.load(SOURCE / "fit_rollout.npz") as arrays:
        pred = arrays["prediction"]
        gt = arrays["target"]
    assert pred.shape == gt.shape == (4, 4, 34, 192)
    follow_pred = pred[1:].transpose(1, 0, 2, 3).reshape(12, 34, 192)
    follow_gt = gt[1:].transpose(1, 0, 2, 3).reshape(12, 34, 192)
    mean = np.load(fit.CACHE / "axis_angle_mean.npy")
    std = np.maximum(np.load(fit.CACHE / "axis_angle_std.npy"), .01)
    face_mean = np.load(fit.CACHE / "facial52/json_mean.npy").astype(np.float64)
    face_std = np.load(fit.CACHE / "facial52/json_std.npy").astype(np.float64)
    gt_rot = fit.prior.rotations(follow_gt, mean, std)
    pred_rot = fit.prior.rotations(follow_pred, mean, std)
    gt_face = follow_gt[..., 141:].astype(np.float64)*face_std + face_mean
    pred_face = follow_pred[..., 141:].astype(np.float64)*face_std + face_mean
    # The v1 implementation formed the face RHS in float32. Upcast before the
    # same linear constraints to prevent cancellation at the terminal frame.
    original_quintic = fit.quintic
    fit.quintic = lambda value: original_quintic(value.astype(np.float64))
    variants, checks = fit.construct(gt_rot, pred_rot, gt_face, pred_face)
    variants["E4_pure_output"] = pred_rot, pred_face
    truths, scored = fit.evaluate(variants, gt_rot, gt_face)
    decisions = fit.gates(truths, scored, checks, variants)
    result = {
        "status": "FIT_PASS" if all(decisions.values()) else "FIT_FAIL_STOP",
        "arithmetic_correction": "Upcast physical 51D face GT/history and quintic inputs to float64 before polynomial RHS; formula, clips, outputs and gates unchanged.",
        "source_fit_rollout_sha256": archived["fit_rollout_sha256"],
        "source_v1_report_sha256": fit.preflight.digest(SOURCE / "report.json"),
        "source_v1_script_sha256": SOURCE_SCRIPT_SHA256,
        "model_windows_new": 0, "optimizer_updates": 0,
        "check_clips_opened": False,
        "candidate_identity": checks, "gates": decisions,
        "truth": truths, "variants": scored,
        "fit_clips": archived["fit_clips"],
    }
    (OUT / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "identity": decisions["finite_and_identity"],
                      "failed_gates": [name for name, ok in decisions.items() if not ok]}), flush=True)


if __name__ == "__main__":
    main()
