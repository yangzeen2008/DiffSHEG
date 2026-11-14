"""Pure-array R-052 numerical gate; no model, cache, or candidate file access."""

import numpy as np

from analyze_v5_independent_holdout_expression_gt import GROUPS, derivative_masks


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _mse(values, truth, indices):
    return float(np.mean(np.square(values[..., indices] - truth[..., indices])))


def _per_case_mse(values, truth, indices):
    return np.mean(np.square(values[..., indices] - truth[..., indices]), axis=(1, 2))


def _case_velocity_rms(values, indices):
    velocity = np.diff(values[..., indices], axis=1)
    return np.sqrt(np.mean(np.square(velocity), axis=(1, 2)))


def _jerk_by_region(values, indices):
    velocity = np.diff(values[..., indices], axis=1)
    jerk = np.diff(velocity, n=2, axis=1)
    _, seam = derivative_masks()
    return {"interior": _rms(jerk[:, ~seam]),
            "seam": _rms(jerk[:, seam])}


def evaluate(reference, candidate, gt):
    """Evaluate exactly four fixed chains x two seeds x 200 committed frames."""
    arrays = {"reference": np.asarray(reference, dtype=np.float64),
              "candidate": np.asarray(candidate, dtype=np.float64),
              "gt": np.asarray(gt, dtype=np.float64)}
    if any(value.shape != (8, 200, 51) for value in arrays.values()):
        raise ValueError("Expected reference/candidate/GT arrays [8,200,51]")
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("All raw coefficients must be finite")
    reference, candidate, gt = (arrays[key] for key in
                                ("reference", "candidate", "gt"))
    checks = {}
    metrics = {"pooled_mse": {}, "mouth_jaw_mse_per_case": {},
               "velocity_ratio_per_case": {}, "velocity_ratio_mean8": {},
               "mouth_jaw_jerk_rms": {}, "out_of_range_rate": {}}
    for group, maximum_ratio in (("all51", 1.02), ("mouth_jaw", 1.02),
                                  ("upper_face", 1.02), ("jawOpen", 1.05)):
        indices = GROUPS[group]
        baseline = _mse(reference, gt, indices)
        proposed = _mse(candidate, gt, indices)
        metrics["pooled_mse"][group] = {"reference": baseline,
                                         "candidate": proposed}
        checks["pooled_mse_" + group] = proposed <= maximum_ratio * baseline

    mouth = GROUPS["mouth_jaw"]
    reference_mse = _per_case_mse(reference, gt, mouth)
    candidate_mse = _per_case_mse(candidate, gt, mouth)
    metrics["mouth_jaw_mse_per_case"] = {
        "reference": reference_mse.tolist(), "candidate": candidate_mse.tolist()}
    checks["mouth_jaw_mse_each_case"] = bool(np.all(np.where(
        reference_mse < 1e-4,
        candidate_mse <= reference_mse + 1e-4,
        candidate_mse <= 1.10 * reference_mse)))

    for group in ("mouth_jaw", "jawOpen"):
        indices = GROUPS[group]
        gt_velocity = _case_velocity_rms(gt, indices)
        if np.any(gt_velocity <= 1e-8):
            raise ValueError(f"GT {group} velocity near zero; ratio undefined")
        ref_ratios = _case_velocity_rms(reference, indices) / gt_velocity
        cand_ratios = _case_velocity_rms(candidate, indices) / gt_velocity
        ref_mean, cand_mean = float(np.mean(ref_ratios)), float(np.mean(cand_ratios))
        metrics["velocity_ratio_per_case"][group] = {
            "reference": ref_ratios.tolist(), "candidate": cand_ratios.tolist()}
        metrics["velocity_ratio_mean8"][group] = {
            "reference": ref_mean, "candidate": cand_mean}
        checks["velocity_" + group] = (0.80 <= cand_mean <= 1.25
                                         and abs(cand_mean - 1) <= abs(ref_mean - 1) + 0.05)

    ref_jerk = _jerk_by_region(reference, mouth)
    cand_jerk = _jerk_by_region(candidate, mouth)
    metrics["mouth_jaw_jerk_rms"] = {"reference": ref_jerk, "candidate": cand_jerk}
    for region in ("interior", "seam"):
        checks["mouth_jaw_jerk_" + region] = (
            cand_jerk[region] <= 1.10 * ref_jerk[region])

    for label, values in (("reference", reference), ("candidate", candidate)):
        metrics["out_of_range_rate"][label] = float(np.mean(
            (values < -0.01) | (values > 1.01)))
    checks["out_of_range_rate"] = (
        metrics["out_of_range_rate"]["candidate"]
        <= metrics["out_of_range_rate"]["reference"] + 0.005)
    return {"status": "NUMERIC_ONLY_NEEDS_VISUAL" if all(checks.values())
            else "NUMERIC_GATE_FAILED", "numeric_gate_pass": bool(all(checks.values())),
            "checks": {key: bool(value) for key, value in checks.items()},
            "metrics": metrics,
            "scope": "8 correlated chain-seed cases, raw 51 coefficients, 200 committed frames each; no visual/audio-sync conclusion"}
