"""Independent E125 replay using explicit third-difference stencil."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "brow_seed_jerk_coherence_v1"
E107 = BASE / "brow_initial_seed_transfer_v1"
E100 = BASE / "brow_train_target_feasibility_v1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def length(x: np.ndarray) -> float:
    return float(np.linalg.norm(x)/np.sqrt(x.size))


def direction(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.vdot(x, y).real/(np.linalg.norm(x)*np.linalg.norm(y)))


def third(x: np.ndarray, axis: int) -> np.ndarray:
    moved = np.moveaxis(x, axis, -2)
    d = moved[..., 3:, :] - 3*moved[..., 2:-1, :] + 3*moved[..., 1:-2, :] - moved[..., :-3, :]
    return np.moveaxis(d, -2, axis)


def check_panel(seed_bank: np.ndarray, truth: np.ndarray, expected: dict, label: str) -> int:
    assert seed_bank.shape[0] == 5 and seed_bank.shape[1:] == truth.shape
    avg = seed_bank.sum(axis=0)/5
    variation = seed_bank-avg
    total = float(np.sum(seed_bank**2)/seed_bank.size)
    shared = float(np.sum(avg**2)/avg.size)
    specific = float(np.sum(variation**2)/variation.size)
    np.testing.assert_allclose(total, shared+specific, rtol=0, atol=1e-12)
    pairs = [{"seed_a": i, "seed_b": j, "cosine": direction(seed_bank[i], seed_bank[j])}
             for i in range(5) for j in range(i+1, 5)]
    to_gt = [{"seed": i, "cosine": direction(seed_bank[i], truth)} for i in range(5)]
    replay = {"generated_jerk_rms": length(seed_bank), "gt_jerk_rms": length(truth),
              "generated_to_gt_jerk_rms_ratio": length(seed_bank)/length(truth),
              "matched_jerk_error_rms": length(seed_bank-truth),
              "common_jerk_rms": float(np.sqrt(shared)),
              "seed_specific_jerk_rms": float(np.sqrt(specific)),
              "seed_specific_energy_fraction": specific/total,
              "mean_pairwise_seed_cosine": float(np.mean([x["cosine"] for x in pairs])),
              "mean_generated_to_gt_cosine": float(np.mean([x["cosine"] for x in to_gt])),
              "pairwise_seed_cosines": pairs, "generated_to_gt_cosines": to_gt}
    return compare(replay, expected, label)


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
    protocol, summary = read(OUT / "protocol.json"), read(OUT / "summary.json")
    assert protocol["experiment"] == "E125" and summary["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert not (OUT / "verification.json").exists() and not (OUT / "completion.json").exists()
    for section in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[section].items():
            assert sha(ROOT / relative) == expected, relative
    assert sha(ROOT / "assets/audit_v5_brow_seed_jerk_coherence.py") == summary["analysis_script_sha256"]
    assert summary["seeds"] == read(E107 / "protocol.json")["seeds"]
    pred = np.load(E107 / "predictions.npy", allow_pickle=False)
    with np.load(E100 / "train_data.npz", allow_pickle=False) as data:
        truth = data["target"][:, :2]
        mean, std = data["face_mean"][:5], data["face_std"][:5]
    replay = np.load(E100 / "train_rolling.npy", allow_pickle=False)
    np.testing.assert_allclose(pred[0], replay[:, :2], rtol=0, atol=1e-5)
    np.testing.assert_allclose(pred[:, :, 1, :20], pred[:, :, 0, 10:30], rtol=0, atol=1e-5)
    pred_physical = pred[..., 141:146].astype(np.float64)*std+mean
    true_physical = truth[..., 141:146].astype(np.float64)*std+mean
    pred_d3 = third(pred_physical, 3)[..., 17:27, :]
    true_d3 = third(true_physical, 2)[..., 17:27, :]
    assert pred_d3.shape == (5, 4, 2, 10, 5)
    checked, fractions = 0, []
    all_chain_fractions = []
    for wi, name in enumerate(("first", "second")):
        row = summary["windows"][name]
        checked += check_panel(pred_d3[:, :, wi], true_d3[:, wi], row["pooled"], name+".pooled")
        fractions.append(row["pooled"]["seed_specific_energy_fraction"])
        for ci, chain in enumerate(row["by_chain"]):
            assert chain["chain"] == ci
            checked += check_panel(pred_d3[:, ci, wi], true_d3[ci, wi], chain["derivative"], f"{name}.chain{ci}")
            all_chain_fractions.append(chain["derivative"]["seed_specific_energy_fraction"])
            gt = true_physical[ci, wi, 20:30]
            gt_rms = length(gt-gt.mean(axis=0, keepdims=True))
            amplitudes = [length(p-p.mean(axis=0, keepdims=True))/gt_rms
                          for p in pred_physical[:, ci, wi, 20:30]]
            checked += compare(amplitudes, chain["per_seed_window_amplitude_to_gt"], f"{name}.chain{ci}.amp")
    category = ("mostly_seed_or_history_specific" if all(f >= .5 for f in fractions)
                and all(f >= .5 for f in all_chain_fractions)
                else "mostly_shared" if all(f <= .25 for f in fractions) else "mixed")
    assert summary["descriptive_category"] == category == "mixed"
    assert summary["model_calls"] == summary["model_updates"] == 0
    write(OUT / "verification.json", {"status": "PASS", "numeric_fields_checked": checked,
                                      "method": "Explicit third-difference stencil, direct norm/dot energy split, pairwise seed vectors, amplitude and exact replay identities independently recomputed.",
                                      "verifier_sha256": sha(Path(__file__)), "descriptive_category": category})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_DESCRIPTIVE",
                                    "protocol_sha256": sha(OUT / "protocol.json"),
                                    "summary_sha256": sha(OUT / "summary.json"),
                                    "verification_sha256": sha(OUT / "verification.json"),
                                    "model_calls": 0, "model_updates": 0})
    print(json.dumps({"status": "PASS", "numeric_fields_checked": checked,
                      "descriptive_category": category, "seed_specific_fractions": fractions}, indent=2))


if __name__ == "__main__":
    main()
