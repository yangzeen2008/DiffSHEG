"""Independent E126 numerical replay from saved four-cell model outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "brow_history_rng_factorial_v1"
E107 = BASE / "brow_initial_seed_transfer_v1"
CAPTURE = BASE / "brow_train_target_feasibility_v1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def norm(data: np.ndarray) -> float:
    return float(np.linalg.norm(data)/np.sqrt(data.size))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.vdot(a, b).real/(np.linalg.norm(a)*np.linalg.norm(b)))


def third(array: np.ndarray) -> np.ndarray:
    return array[..., 3:, :] - 3*array[..., 2:-1, :] + 3*array[..., 1:-2, :] - array[..., :-3, :]


def cell(data: np.ndarray, truth: np.ndarray) -> dict:
    assert data.shape == truth.shape and data.shape[1:] == (34, 5)
    pred, gt = data[:, 20:30], truth[:, 20:30]
    d, dg = third(data)[:, 17:27], third(truth)[:, 17:27]
    result = {"brow_position_rmse": norm(pred-gt),
              "window_centered_amplitude_to_gt": norm(pred-pred.mean(axis=1, keepdims=True))/norm(gt-gt.mean(axis=1, keepdims=True)),
              "out_of_range_count": int(((pred < -.000001) | (pred > 1.000001)).sum())}
    for name, ids in (("entry", np.arange(3)), ("interior", np.arange(3, 10)), ("all", np.arange(10))):
        result[name] = {"jerk_rms": norm(d[:, ids]),
                        "jerk_to_gt_ratio": norm(d[:, ids])/norm(dg[:, ids]),
                        "matched_jerk_error_rms": norm(d[:, ids]-dg[:, ids])}
    return result


def effect(d: np.ndarray) -> dict:
    assert d.shape[:2] == (2, 2)
    h = np.stack((d[1, 0]-d[0, 0], d[1, 1]-d[0, 1]))
    r = np.stack((d[0, 1]-d[0, 0], d[1, 1]-d[1, 0]))
    interaction = (d[1, 1]-d[1, 0])-(d[0, 1]-d[0, 0])
    same_rng = [cosine(d[0, i], d[1, i]) for i in range(2)]
    same_history = [cosine(d[i, 0], d[i, 1]) for i in range(2)]
    return {"history_change_rms": norm(h), "current_rng_change_rms": norm(r),
            "current_rng_to_history_change_ratio": norm(r)/norm(h),
            "interaction_rms": norm(interaction),
            "same_rng_different_history_cosines": same_rng,
            "same_history_different_rng_cosines": same_history,
            "mean_same_rng_cosine": float(np.mean(same_rng)),
            "mean_same_history_cosine": float(np.mean(same_history)),
            "cosine_gap": float(np.mean(same_rng)-np.mean(same_history))}


def compare(expected: object, actual: object, label: str) -> int:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and expected.keys() == actual.keys(), label
        return sum(compare(item, actual[key], label+"."+key) for key, item in expected.items())
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual), label
        return sum(compare(e, a, f"{label}[{i}]") for i, (e, a) in enumerate(zip(expected, actual)))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        np.testing.assert_allclose(expected, actual, rtol=0, atol=2e-10, err_msg=label)
        return 1
    assert expected == actual, label
    return 1


def main() -> None:
    p, s, run = read(OUT / "protocol.json"), read(OUT / "summary.json"), read(OUT / "run.json")
    assert p["experiment"] == "E126" and s["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert not (OUT / "verification.json").exists() and not (OUT / "completion.json").exists()
    for section in ("source_hashes", "input_hashes"):
        for relative, expected in p[section].items():
            assert sha(ROOT / relative) == expected, relative
    assert sha(Path(p["checkpoint"]["path"])) == p["checkpoint"]["sha256"]
    assert sha(OUT / "outputs.npy") == run["outputs_sha256"]
    assert run["status"] == "COMPLETE_PENDING_ANALYSIS" and run["batched_calls"] == 4
    assert run["replay_calls"] == run["new_model_calls"] == 2 and run["model_updates"] == 0
    assert run["model_unchanged"] is True
    gate = read(OUT / "replay_gate.json")
    assert gate["status"] == "PASS_BEFORE_NEW_CALLS" and gate["calls"] == 2
    assert gate["max_abs_normalized_diff"] <= 1e-5
    output = np.load(OUT / "outputs.npy", allow_pickle=False)
    prior = np.load(E107 / "predictions.npy", allow_pickle=False)
    assert output.shape == (2, 2, 4, 34, 192)
    np.testing.assert_allclose(output[:, 0], prior[:2, :, 1], rtol=0, atol=1e-5)
    np.testing.assert_array_equal(output[:, :, :, :20], np.broadcast_to(prior[:2, :, 0, 10:30][:, None], (2, 2, 4, 20, 192)))
    with np.load(CAPTURE / "train_data.npz", allow_pickle=False) as bank:
        mean, std = bank["face_mean"][:5], bank["face_std"][:5]
        gt = bank["target"][:, 1, :, 141:146].astype(np.float64)*std+mean
    brow = output[..., 141:146].astype(np.float64)*std+mean
    d = third(brow)[..., 17:27, :]
    assert d.shape == (2, 2, 4, 10, 5)
    checked = compare([100925, 107001], s["first_seeds"], "first_seeds")
    checked += compare([100926, 126001], s["current_seeds"], "current_seeds")
    for h in range(2):
        for r in range(2):
            checked += compare(cell(brow[h, r], gt), s["pooled_cells"][h][r], f"cell{h}{r}")
    pooled = effect(d)
    checked += compare(pooled, s["pooled_derivative_effects"], "pooled_effect")
    chain_effects = []
    for ci, row in enumerate(s["by_chain"]):
        assert row["chain"] == ci
        single = effect(d[:, :, ci:ci+1])
        chain_effects.append(single)
        checked += compare(single, row["derivative_effects"], f"chain{ci}.effect")
        for h in range(2):
            for r in range(2):
                checked += compare(cell(brow[h, r, ci:ci+1], gt[ci:ci+1]), row["cells"][h][r], f"chain{ci}.cell{h}{r}")
    checked += compare(norm(third(gt)[:, 17:27]), s["gt_jerk_rms"], "gt_jerk")
    checks = {"pooled_rng_dominance_ratio_ge_1p5": pooled["current_rng_to_history_change_ratio"] >= 1.5,
              "pooled_cosine_gap_ge_0p25": pooled["cosine_gap"] >= .25,
              "chains_positive_cosine_gap": sum(x["cosine_gap"] > 0 for x in chain_effects)}
    checks["local_rng_dominance_supported"] = (checks["pooled_rng_dominance_ratio_ge_1p5"]
                                                and checks["pooled_cosine_gap_ge_0p25"]
                                                and checks["chains_positive_cosine_gap"] >= 3)
    checked += compare(checks, s["interpretation_checks"], "checks")
    assert s["new_model_calls"] == s["replay_calls"] == 2 and s["model_updates"] == 0
    write(OUT / "verification.json", {"status": "PASS", "numeric_fields_checked": checked,
                                      "method": "Independent explicit third differences, physical denormalization, all 2x2 per-chain/pooled metrics, input replay and source/checkpoint hashes.",
                                      "verifier_sha256": sha(Path(__file__)), "interpretation_checks": checks})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_DESCRIPTIVE",
                                    "protocol_sha256": sha(OUT / "protocol.json"),
                                    "run_sha256": sha(OUT / "run.json"),
                                    "summary_sha256": sha(OUT / "summary.json"),
                                    "verification_sha256": sha(OUT / "verification.json"),
                                    "new_model_calls": 2, "replay_calls": 2, "model_updates": 0})
    print(json.dumps({"status": "PASS", "numeric_fields_checked": checked,
                      "interpretation_checks": checks}, indent=2))


if __name__ == "__main__":
    main()
