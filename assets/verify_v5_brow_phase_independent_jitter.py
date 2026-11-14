"""Independent source-array verification for E122 (no model calls)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "brow_phase_independent_jitter_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def root_mean_square(data: np.ndarray) -> float:
    return float(np.linalg.norm(data) / np.sqrt(data.size))


def reconstruct(array: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    n = array.shape[0]
    joined = np.full((n, 180, 5), np.nan, dtype=np.float64)
    max_overlap_error = 0.0
    coverage = np.zeros((n, 180), dtype=int)
    for window in range(16):
        physical = array[:, window, :30, 141:146].astype(np.float64) * std + mean
        start = 10 * window
        existing = joined[:, start:start + 30]
        seen = coverage[:, start:start + 30] != 0
        if np.any(seen):
            max_overlap_error = max(max_overlap_error, float(np.max(np.abs(existing[seen] - physical[seen]))))
        existing[~seen] = physical[~seen]
        coverage[:, start:start + 30] += 1
    assert np.isfinite(joined).all() and (coverage >= 1).all()
    assert np.count_nonzero(coverage[:, 30:] == 1) == n * 10
    assert max_overlap_error < 1e-5, max_overlap_error
    return joined


def metric(pred: np.ndarray, target: np.ndarray) -> dict:
    pred_rms = root_mean_square(pred)
    gt_rms = root_mean_square(target)
    dot = float(np.vdot(pred, target).real / pred.size)
    return {
        "pred_rms": pred_rms,
        "gt_rms": gt_rms,
        "pred_to_gt_rms_ratio": pred_rms / gt_rms,
        "matched_error_rms": root_mean_square(pred - target),
        "derivative_cosine": dot / (pred_rms * gt_rms),
    }


def recompute(pred: np.ndarray, target: np.ndarray) -> dict:
    # NumPy's difference operator is intentionally independent of E122's stencil.
    pred_diff = np.diff(pred, n=3, axis=1)[:, 27:]
    gt_diff = np.diff(target, n=3, axis=1)[:, 27:]
    assert pred_diff.shape == gt_diff.shape == (pred.shape[0], 150, 5)
    entry_indices = np.concatenate([np.arange(10 * i, 10 * i + 3) for i in range(15)])
    interior_indices = np.setdiff1d(np.arange(150), entry_indices)
    pc = pred[:, 30:] - pred[:, 30:].mean(axis=1, keepdims=True)
    gc = target[:, 30:] - target[:, 30:].mean(axis=1, keepdims=True)
    return {
        "entry": metric(pred_diff[:, entry_indices], gt_diff[:, entry_indices]),
        "interior": metric(pred_diff[:, interior_indices], gt_diff[:, interior_indices]),
        "committed_brow_rmse": root_mean_square(pred[:, 30:] - target[:, 30:]),
        "committed_brow_mean_bias_rms": root_mean_square((pred[:, 30:] - target[:, 30:]).mean(axis=1, keepdims=True)),
        "within_clip_centered_amplitude_ratio_to_gt": root_mean_square(pc) / root_mean_square(gc),
    }


def compare(actual: object, expected: object, label: str = "summary") -> int:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), label
        return sum(compare(actual[key], value, label + "." + key) for key, value in expected.items())
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), label
        return sum(compare(a, e, f"{label}[{i}]") for i, (a, e) in enumerate(zip(actual, expected)))
    if isinstance(expected, (float, int)) and not isinstance(expected, bool):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-10, err_msg=label)
        return 1
    assert actual == expected, label
    return 1


def main() -> None:
    protocol, summary = read(OUT / "protocol.json"), read(OUT / "summary.json")
    assert summary["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert not (OUT / "verification.json").exists() and not (OUT / "completion.json").exists()
    for section in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[section].items():
            assert digest(ROOT / relative) == expected, relative
    assert digest(ROOT / "assets/audit_v5_brow_phase_independent_jitter.py") == summary["analysis_script_sha256"]
    results = {}
    checked = 0
    for name, archive in (("prior_fit", BASE / "causal_brow_state_screen_v1/rollouts.npz"),
                          ("fresh_check", BASE / "brow_state_reconstruct_v1/check_rollouts.npz")):
        with np.load(archive, allow_pickle=False) as data:
            assert data["generated"].shape == data["target"].shape
            mean = data["face_mean"][:5].astype(np.float64)
            std = data["face_std"][:5].astype(np.float64)
            pred = reconstruct(data["generated"], mean, std)
            target = reconstruct(data["target"], mean, std)
        row = summary["cohorts"][name]
        assert len(pred) == row["n_clips"] == len(row["by_clip"])
        assert row["unique_committed_frames_per_clip"] == 150
        assert row["entry_endpoints_per_clip"] == 45 and row["interior_endpoints_per_clip"] == 105
        checked += compare(recompute(pred, target), row["pooled"], name + ".pooled")
        for i, item in enumerate(row["by_clip"]):
            checked += compare(recompute(pred[i:i + 1], target[i:i + 1]), item["metrics"], f"{name}.clip{i}")
        results[name] = {
            "n_clips": len(pred),
            "pooled_entry_ratio": row["pooled"]["entry"]["pred_to_gt_rms_ratio"],
            "pooled_interior_ratio": row["pooled"]["interior"]["pred_to_gt_rms_ratio"],
            "clips_both_gt_1p2": sum(item["metrics"]["entry"]["pred_to_gt_rms_ratio"] > 1.2 and
                                      item["metrics"]["interior"]["pred_to_gt_rms_ratio"] > 1.2
                                      for item in row["by_clip"]),
        }
    expected_gate = {name: {
        "pooled_entry_gt_1p2": result["pooled_entry_ratio"] > 1.2,
        "pooled_interior_gt_1p2": result["pooled_interior_ratio"] > 1.2,
        "clips_both_gt_1p2": result["clips_both_gt_1p2"],
    } for name, result in results.items()}
    expected_gate["descriptive_excess_high_frequency_supported"] = (
        all(expected_gate[name]["pooled_entry_gt_1p2"] and expected_gate[name]["pooled_interior_gt_1p2"]
            for name in ("prior_fit", "fresh_check"))
        and expected_gate["prior_fit"]["clips_both_gt_1p2"] >= 9
        and expected_gate["fresh_check"]["clips_both_gt_1p2"] >= 3
    )
    checked += compare(expected_gate, summary["gate"], "gate")
    assert summary["new_model_calls"] == summary["main_model_updates"] == 0
    write(OUT / "verification.json", {
        "status": "PASS", "numeric_fields_checked": checked, "cohorts": results,
        "independent_method": "Reconstruct all overlapping windows by coverage, then use numpy.diff(n=3) and index endpoints; independently recompute ratios, errors, cosines and gate.",
        "verifier_sha256": digest(Path(__file__)),
    })
    write(OUT / "completion.json", {
        "status": "COMPLETE_VERIFIED_DESCRIPTIVE",
        "protocol_sha256": digest(OUT / "protocol.json"),
        "summary_sha256": digest(OUT / "summary.json"),
        "verification_sha256": digest(OUT / "verification.json"),
        "new_model_calls": 0, "main_model_updates": 0,
    })
    print(json.dumps({"status": "PASS", "numeric_fields_checked": checked,
                      "gate": expected_gate}, indent=2))


if __name__ == "__main__":
    main()
