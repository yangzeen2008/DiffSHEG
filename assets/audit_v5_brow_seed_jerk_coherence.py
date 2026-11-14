"""E125: archived five-seed brow derivative coherence, no inference."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E107 = BASE / "brow_initial_seed_transfer_v1"
E100 = BASE / "brow_train_target_feasibility_v1"
OUT = BASE / "brow_seed_jerk_coherence_v1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64)**2)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    x, y = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(np.dot(x, y)/(np.linalg.norm(x)*np.linalg.norm(y)))


def prepare() -> None:
    assert not OUT.exists(), "Preserve evidence"
    assert read(E107 / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    paths = [E107 / p for p in ("protocol.json", "predictions.npy", "completion.json")]
    paths += [E100 / p for p in ("train_data.npz", "train_rolling.npy")]
    source = Path(__file__)
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E125",
        "question": "For the archived five-seed two-window rollouts, is brow third-difference timing common across seeds or seed/history-specific?",
        "source_hashes": {source.relative_to(ROOT).as_posix(): sha(source)},
        "input_hashes": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
        "identity": "E107 four previously inspected train chains x five fixed first-window seeds x two windows. First window samples independently from same audio; second window uses identical current RNG but the corresponding generated first-window history. Reference seed 100925 and fixed second-window seed 100926. Only t20:29 new committed brow5 endpoints scored, third difference uses generated preceding t17:19. GT from E100 aligned target. Physical face units via same archive mean/std.",
        "metrics": "For each chain/window and pooled: physical brow jerk RMS versus GT, matched error RMS, all 10 pairwise same-time seed cosine values, five generated-vs-GT cosine values, and exact squared-energy split E_s||d_s||^2=||mean_seed(d)||^2+E_s||d_s-mean_seed(d)||^2. Retain per-chain and per-seed amplitude ratio. Avoid treating 10 seed pairs or 10 frames as independent clips.",
        "interpretation_rule": "Call this subset mostly seed/history-specific only if residual jerk energy fraction >=0.5 in both windows AND all four chains of both windows >=0.5; mostly shared only if both pooled fractions <=0.25; otherwise mixed. This is a descriptive rule, not statistical confidence or a mechanism proof. Second-window seed effects combine prior-history changes with fixed current noise, so cannot isolate fresh-sampling variance.",
        "budget": {"model_calls": 0, "model_updates": 0, "analysis_seconds_max": 20},
        "limits": "Four old train clips and two windows; first20 of first-window generated output not separately emitted but are causal context for t20:29, second-window histories differ in all192 channels. Low matched cosine may reflect legitimate stochastic variation or model error; no visual/naturalness inference and no sealed holdout.",
    })
    print("PREPARED E125")


def panel(data: np.ndarray, target: np.ndarray) -> dict:
    assert data.shape[0] == 5 and data.shape[1:] == target.shape
    common = data.mean(axis=0)
    residual = data-common
    total_sq = float(np.mean(data*data))
    common_sq = float(np.mean(common*common))
    residual_sq = float(np.mean(residual*residual))
    np.testing.assert_allclose(total_sq, common_sq+residual_sq, atol=1e-12, rtol=0)
    pairwise = [{"seed_a": i, "seed_b": j, "cosine": cosine(data[i], data[j])}
                for i in range(5) for j in range(i+1, 5)]
    to_gt = [{"seed": i, "cosine": cosine(data[i], target)} for i in range(5)]
    return {"generated_jerk_rms": rms(data), "gt_jerk_rms": rms(target),
            "generated_to_gt_jerk_rms_ratio": rms(data)/rms(target),
            "matched_jerk_error_rms": rms(data-target),
            "common_jerk_rms": float(np.sqrt(common_sq)),
            "seed_specific_jerk_rms": float(np.sqrt(residual_sq)),
            "seed_specific_energy_fraction": residual_sq/total_sq,
            "mean_pairwise_seed_cosine": float(np.mean([x["cosine"] for x in pairwise])),
            "mean_generated_to_gt_cosine": float(np.mean([x["cosine"] for x in to_gt])),
            "pairwise_seed_cosines": pairwise, "generated_to_gt_cosines": to_gt}


def run() -> None:
    p = read(OUT / "protocol.json")
    assert p["experiment"] == "E125" and not (OUT / "summary.json").exists()
    for section in ("source_hashes", "input_hashes"):
        for relative, expected in p[section].items():
            assert sha(ROOT / relative) == expected, relative
    predictions = np.load(E107 / "predictions.npy", allow_pickle=False)
    with np.load(E100 / "train_data.npz", allow_pickle=False) as data:
        target = data["target"][:, :2]
        mean, std = data["face_mean"][:5], data["face_std"][:5]
    original = np.load(E100 / "train_rolling.npy", allow_pickle=False)
    assert predictions.shape == (5, 4, 2, 34, 192) and target.shape == (4, 2, 34, 192)
    np.testing.assert_allclose(predictions[0], original[:, :2], atol=1e-5, rtol=0)
    np.testing.assert_allclose(predictions[:, :, 1, :20], predictions[:, :, 0, 10:30], atol=1e-5, rtol=0)
    pred_brow = predictions[..., 141:146].astype(np.float64)*std+mean
    gt_brow = target[..., 141:146].astype(np.float64)*std+mean
    d = np.diff(pred_brow, n=3, axis=3)[..., 17:27, :]
    dg = np.diff(gt_brow, n=3, axis=2)[..., 17:27, :]
    assert d.shape == (5, 4, 2, 10, 5) and dg.shape == (4, 2, 10, 5)
    windows = {}
    for window, label in enumerate(("first", "second")):
        chains = []
        for chain in range(4):
            generated = pred_brow[:, chain, window, 20:30]
            truth = gt_brow[chain, window, 20:30]
            centered = generated-generated.mean(axis=1, keepdims=True)
            truth_centered = truth-truth.mean(axis=0, keepdims=True)
            chains.append({"chain": chain, "derivative": panel(d[:, chain, window], dg[chain, window]),
                           "per_seed_window_amplitude_to_gt": [rms(centered[seed])/rms(truth_centered) for seed in range(5)]})
        windows[label] = {"pooled": panel(d[:, :, window], dg[:, window]), "by_chain": chains}
    first, second = windows["first"], windows["second"]
    fractions = [first["pooled"]["seed_specific_energy_fraction"], second["pooled"]["seed_specific_energy_fraction"]]
    category = ("mostly_seed_or_history_specific" if all(f >= .5 for f in fractions)
                and all(chain["derivative"]["seed_specific_energy_fraction"] >= .5
                        for window in windows.values() for chain in window["by_chain"])
                else "mostly_shared" if all(f <= .25 for f in fractions) else "mixed")
    write(OUT / "summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                                  "seeds": read(E107 / "protocol.json")["seeds"],
                                  "windows": windows, "descriptive_category": category,
                                  "model_calls": 0, "model_updates": 0,
                                  "analysis_script_sha256": sha(Path(__file__)), "limits": p["limits"]})
    print(json.dumps({"first": first["pooled"], "second": second["pooled"],
                      "descriptive_category": category}, indent=2))


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
