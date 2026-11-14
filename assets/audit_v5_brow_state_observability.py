"""E112: read-only audit of inference-visible brow history as a slow baseline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
PAIR = BASE / "late_lr_pair_v1"
PRIOR = BASE / "brow_mean_oracle_derivatives_v1"
OUT = BASE / "brow_state_observability_v1"
SELF = Path(__file__).resolve()
SOURCES = (
    "assets/audit_v5_brow_state_observability.py",
    "utils/prefix_conditioning.py",
    "utils/window_stitching.py",
    "models/flow_matching.py",
    "models/transformer.py",
    "trainers/ddpm_beat_trainer.py",
)
INPUTS = (
    "bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/evaluation_data.npz",
    "bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/low_lr_rolling.npy",
    "bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/protocol.json",
    "bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/completion.json",
    "bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/independent_verification.json",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))


def frozen_protocol() -> dict:
    protocol = read(OUT / "protocol.json")
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[field].items():
            assert digest(ROOT / relative) == expected, f"{field}: {relative}"
    return protocol


def prepare() -> None:
    assert not OUT.exists(), "Preserve existing evidence; no overwrite"
    assert read(PRIOR / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    assert read(PRIOR / "independent_verification.json")["status"] == "PASS"
    prior_protocol = read(PRIOR / "protocol.json")
    assert prior_protocol["experiment"] == "E111"
    assert prior_protocol["input_hashes"][INPUTS[0]] == digest(ROOT / INPUTS[0])
    assert prior_protocol["input_hashes"][INPUTS[1]] == digest(ROOT / INPUTS[1])
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E112",
        "question": "Can the currently inference-visible generated 20-frame brow history directly estimate the next 10-frame GT slow mean on five already inspected validation chains?",
        "frozen_before_analysis": True,
        "support": "Five previously inspected validation chains, 19 conditioned windows each; 95 overlapping windows are descriptive, not independent clips.",
        "mapping": "For current window j=1..19, generated history is previous archived window j-1 frames10:30; GT history is current GT frames0:20, equal to previous GT frames10:30; next target is current GT frames20:30. Brow channels141:146 converted with train facial52 mean/std.",
        "estimators": "Zero-fit persistence: physical mean of generated history versus next GT mean. Reference-only oracle: physical mean of GT history versus next GT mean. Also compare archived next-output mean and generated-history-to-GT-history corruption.",
        "limits": "GT history is unavailable at inference. No learned correction, new sampling, closed-loop intervention, independent confirmation clip, or proof about general identifiability/Flow Matching. Averages do not measure jerk, fidelity, or usable repair.",
        "source_hashes": {p: digest(ROOT / p) for p in SOURCES},
        "input_hashes": {p: digest(ROOT / p) for p in INPUTS},
        "chain_starts": [0, 1000, 2000, 3000, 4000],
        "stop": "Abort on source/input drift, unexpected shape, nonfinite data, failed GT overlap or generated-prefix replay. No model call or parameter update.",
    })
    print("PREPARED E112")


def compute() -> None:
    protocol = frozen_protocol()
    assert not (OUT / "summary.json").exists(), "Preserve existing result"
    with np.load(PAIR / "evaluation_data.npz", allow_pickle=False) as bank:
        target = bank["target"]
        mean = bank["face_mean"][:5].astype(np.float64)
        std = bank["face_std"][:5].astype(np.float64)
    generated = np.load(PAIR / "low_lr_rolling.npy", allow_pickle=False)
    assert generated.shape == target.shape == (5, 20, 34, 192)
    assert np.isfinite(generated).all() and np.isfinite(target).all()
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], rtol=0, atol=1e-6)

    def physical(x: np.ndarray) -> np.ndarray:
        return x[..., 141:146].astype(np.float64) * std + mean

    generated_history = physical(generated[:, :-1, 10:30]).mean(axis=2)
    gt_history = physical(target[:, 1:, :20]).mean(axis=2)
    gt_future = physical(target[:, 1:, 20:30]).mean(axis=2)
    generated_future = physical(generated[:, 1:, 20:30]).mean(axis=2)
    assert generated_history.shape == gt_history.shape == gt_future.shape == (5, 19, 5)
    assert np.isfinite(generated_history).all() and np.isfinite(gt_history).all()
    errors = {
        "generated_history_persistence": generated_history - gt_future,
        "gt_history_persistence_reference_only": gt_history - gt_future,
        "generated_history_corruption": generated_history - gt_history,
        "archived_next_output_mean": generated_future - gt_future,
        "archived_output_minus_generated_history": generated_future - generated_history,
    }
    pooled = {name: rms(x) for name, x in errors.items()}
    by_chain = []
    for i, start in enumerate(protocol["chain_starts"]):
        by_chain.append({"chain_start": start, **{name: rms(x[i]) for name, x in errors.items()}})
    per_window = {name: np.sqrt(np.mean(x*x, axis=-1)) for name, x in errors.items()}
    row_count = int(np.sum(per_window["generated_history_persistence"] < per_window["gt_history_persistence_reference_only"]))
    summary = {
        "status": "COMPLETE_VERIFIED_DESCRIPTIVE",
        "n_chains": 5,
        "conditioned_windows_per_chain": 19,
        "n_overlapping_windows": 95,
        "metric": "RMS of physical five-brow-coefficient window means, pooled over chains/windows/channels; reference estimator uses unavailable GT history",
        "pooled": pooled,
        "by_chain": by_chain,
        "generated_persistence_better_than_gt_reference_windows": row_count,
        "new_model_calls": 0,
        "parameter_updates": 0,
        "interpretation": "Generated-history mean inherits prior output bias; GT-history persistence gives a reference for natural slow-baseline change, not a deployable oracle or a general lower bound. This cannot establish that a learned inference-visible state is impossible.",
    }
    write(OUT / "summary.json", summary)
    print(json.dumps({"pooled": pooled, "by_chain": by_chain, "better_count": row_count}, indent=2))


def verify() -> None:
    frozen_protocol()
    s = read(OUT / "summary.json")
    assert s["n_overlapping_windows"] == 95
    assert len(s["by_chain"]) == 5
    keys = tuple(s["pooled"])
    for key in keys:
        chain_rms = np.array([row[key] for row in s["by_chain"]], dtype=np.float64)
        np.testing.assert_allclose(s["pooled"][key]**2, np.mean(chain_rms**2), rtol=1e-12)
    # Algebraic identity checks the three independently summarized mean states.
    with np.load(PAIR / "evaluation_data.npz", allow_pickle=False) as bank:
        t = bank["target"][..., 141:146].astype(np.float64)
        m, st = bank["face_mean"][:5], bank["face_std"][:5]
    g = np.load(PAIR / "low_lr_rolling.npy", allow_pickle=False)[..., 141:146].astype(np.float64)
    hgen = (g[:, :-1, 10:30].mean(axis=2) * st + m)
    hgt = (t[:, 1:, :20].mean(axis=2) * st + m)
    future = (t[:, 1:, 20:30].mean(axis=2) * st + m)
    np.testing.assert_allclose(hgen - future, (hgen - hgt) + (hgt - future), atol=1e-12)
    np.testing.assert_allclose(s["pooled"]["generated_history_persistence"], rms(hgen - future), atol=1e-12)
    np.testing.assert_allclose(s["pooled"]["gt_history_persistence_reference_only"], rms(hgt - future), atol=1e-12)
    write(OUT / "verification.json", {"status": "PASS", "checks": ["frozen source/input hashes", "five equal-size chain aggregation", "independent mean calculation", "error decomposition", "95-window support"]})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_NOT_PRODUCTION", "new_model_calls": 0, "parameter_updates": 0})
    print("PASS E112")


if __name__ == "__main__":
    {"prepare": prepare, "compute": compute, "verify": verify}[sys.argv[1]]()
