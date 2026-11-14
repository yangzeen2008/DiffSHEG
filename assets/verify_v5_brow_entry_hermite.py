"""Independent replay and numerical verification of E123."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "brow_entry_hermite_screen_v1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def rebuild(data: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    output = np.zeros((len(data), 180, 5), dtype=np.float64)
    coverage = np.zeros(180, dtype=int)
    for window in range(16):
        section = data[:, window, :30, 141:146].astype(np.float64)*std+mean
        start = 10*window
        overlap = coverage[start:start+30] > 0
        if np.any(overlap):
            np.testing.assert_allclose(output[:, start:start+30][:, overlap], section[:, overlap], rtol=0, atol=1e-5)
        output[:, start:start+30][:, ~overlap] = section[:, ~overlap]
        coverage[start:start+30] += 1
    assert (coverage > 0).all() and (coverage == 1).sum() == 20
    return output


def interpolate(original: np.ndarray) -> np.ndarray:
    changed = original.copy()
    for boundary in range(30, 180, 10):
        left, right = original[:, boundary-1], original[:, boundary+3]
        slope_left = original[:, boundary-1]-original[:, boundary-2]
        slope_right = original[:, boundary+4]-original[:, boundary+3]
        r1 = right-left-4*slope_left
        r2 = slope_right-slope_left
        cubic = (2*r2-r1)/32
        quadratic = (r1-64*cubic)/16
        for offset in range(1, 4):
            changed[:, boundary+offset-1] = cubic*offset**3+quadratic*offset**2+slope_left*offset+left
    return changed


def norm(data: np.ndarray) -> float:
    return float(np.linalg.norm(data)/np.sqrt(data.size))


def measure(pred: np.ndarray, gt: np.ndarray) -> dict:
    p3, g3 = np.diff(pred, n=3, axis=1)[:, 27:], np.diff(gt, n=3, axis=1)[:, 27:]
    assert p3.shape == g3.shape == (len(pred), 150, 5)
    result = {}
    for key, loc in {"entry": (0, 1, 2), "post_entry": (3, 4, 5),
                     "late": (6, 7, 8, 9), "all": tuple(range(10))}.items():
        mask = np.isin(np.arange(150)%10, loc)
        result[key] = {"matched_jerk_error_rms": norm(p3[:, mask]-g3[:, mask]),
                       "absolute_jerk_rms": norm(p3[:, mask]),
                       "absolute_jerk_to_gt_ratio": norm(p3[:, mask])/norm(g3[:, mask])}
    p = pred[:, 30:].reshape(len(pred), 15, 10, 5)
    g = gt[:, 30:].reshape(len(gt), 15, 10, 5)
    result["committed_brow_rmse"] = norm(p-g)
    result["within_window_centered_amplitude_ratio_to_gt"] = norm(p-p.mean(axis=2, keepdims=True))/norm(g-g.mean(axis=2, keepdims=True))
    result["out_of_range_count"] = int(((p < -0.000001) | (p > 1.000001)).sum())
    return result


def changes(before: dict, after: dict) -> dict:
    return {"entry_error_change_fraction": after["entry"]["matched_jerk_error_rms"]/before["entry"]["matched_jerk_error_rms"]-1,
            "post_entry_error_change_fraction": after["post_entry"]["matched_jerk_error_rms"]/before["post_entry"]["matched_jerk_error_rms"]-1,
            "all_error_change_fraction": after["all"]["matched_jerk_error_rms"]/before["all"]["matched_jerk_error_rms"]-1,
            "position_rmse_change_fraction": after["committed_brow_rmse"]/before["committed_brow_rmse"]-1,
            "amplitude_distance_to_one_change": abs(after["within_window_centered_amplitude_ratio_to_gt"]-1)-abs(before["within_window_centered_amplitude_ratio_to_gt"]-1),
            "extra_out_of_range_count": after["out_of_range_count"]-before["out_of_range_count"]}


def compare(expected: object, actual: object, label: str) -> int:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and expected.keys() == actual.keys(), label
        return sum(compare(value, actual[key], label+"."+key) for key, value in expected.items())
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual), label
        return sum(compare(a, b, f"{label}[{i}]") for i, (a, b) in enumerate(zip(expected, actual)))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        np.testing.assert_allclose(expected, actual, atol=2e-10, rtol=0, err_msg=label)
        return 1
    assert expected == actual, label
    return 1


def main() -> None:
    protocol, summary = read(OUT / "protocol.json"), read(OUT / "summary.json")
    assert protocol["experiment"] == "E123" and summary["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert not (OUT / "verification.json").exists() and not (OUT / "completion.json").exists()
    for key in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[key].items():
            assert sha(ROOT / relative) == expected, relative
    assert sha(ROOT / "assets/screen_v5_brow_entry_hermite.py") == summary["analysis_script_sha256"]
    checked, independent = 0, {}
    for name, archive, source in (
        ("prior_fit", BASE / "causal_brow_state_screen_v1/rollouts.npz", BASE / "causal_brow_state_screen_v1/protocol.json"),
        ("fresh_check", BASE / "brow_state_reconstruct_v1/check_rollouts.npz", BASE / "brow_state_reconstruct_v1/protocol.json")):
        with np.load(archive, allow_pickle=False) as data:
            mean = data["face_mean"][:5].astype(np.float64)
            std = data["face_std"][:5].astype(np.float64)
            original = rebuild(data["generated"], mean, std)
            target = rebuild(data["target"], mean, std)
        candidate = interpolate(original)
        np.testing.assert_array_equal(original[:, :30], candidate[:, :30])
        for boundary in range(30, 180, 10):
            np.testing.assert_array_equal(original[:, boundary+3:boundary+10], candidate[:, boundary+3:boundary+10])
        before, after = measure(original, target), measure(candidate, target)
        row = summary["cohorts"][name]
        assert row["n_clips"] == len(original) == len(row["by_clip"])
        checked += compare(before, row["before"], name+".before")
        checked += compare(after, row["after"], name+".after")
        checked += compare(changes(before, after), row["change"], name+".change")
        checked += compare(norm((candidate-original)[:, 30:]), row["modified_value_rms"], name+".modified")
        clipped = []
        for i, item in enumerate(row["by_clip"]):
            source_clip = read(source)["selected_clips" if name == "prior_fit" else "selected_check_clips"][i]
            assert item["clip"] == source_clip["clip"] and item["speaker"] == source_clip["speaker"]
            b = measure(original[i:i+1], target[i:i+1])
            a = measure(candidate[i:i+1], target[i:i+1])
            c = changes(b, a)
            for key, value in (("before", b), ("after", a), ("change", c)):
                checked += compare(value, item[key], f"{name}.clip{i}.{key}")
            clipped.append(c)
        change = changes(before, after)
        independent[name] = {"entry_error_reduction_ge_10pct": change["entry_error_change_fraction"] <= -.10,
                             "post_entry_error_rise_le_5pct": change["post_entry_error_change_fraction"] <= .05,
                             "all_error_rise_le_2pct": change["all_error_change_fraction"] <= .02,
                             "position_rmse_rise_le_1pct": change["position_rmse_change_fraction"] <= .01,
                             "no_extra_out_of_range": change["extra_out_of_range_count"] <= 0,
                             "clips_amplitude_not_worse": sum(c["amplitude_distance_to_one_change"] <= 1e-12 for c in clipped)}
    independent["offline_admission_pass"] = (
        all(all(row[k] for k in ("entry_error_reduction_ge_10pct", "post_entry_error_rise_le_5pct",
                                 "all_error_rise_le_2pct", "position_rmse_rise_le_1pct", "no_extra_out_of_range"))
            for row in independent.values())
        and independent["prior_fit"]["clips_amplitude_not_worse"] >= 9
        and independent["fresh_check"]["clips_amplitude_not_worse"] >= 3)
    checked += compare(independent, summary["gate"], "gate")
    assert summary["new_model_calls"] == summary["model_updates"] == 0
    write(OUT / "verification.json", {"status": "PASS", "numeric_fields_checked": checked,
                                      "method": "Independent overlap reconstruction, polynomial-coefficient Hermite solution, NumPy third differences and all per-clip gate recomputation.",
                                      "verifier_sha256": sha(Path(__file__)), "gate": independent})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_OFFLINE_REJECT",
                                    "protocol_sha256": sha(OUT / "protocol.json"),
                                    "summary_sha256": sha(OUT / "summary.json"),
                                    "verification_sha256": sha(OUT / "verification.json"),
                                    "new_model_calls": 0, "model_updates": 0})
    print(json.dumps({"status": "PASS", "numeric_fields_checked": checked, "gate": independent}, indent=2))


if __name__ == "__main__":
    main()
