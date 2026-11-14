"""E113: decompose archived generated-brow history error by chain timescale."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "brow_bias_timescale_v1"
DATA = BASE / "late_lr_pair_v1/evaluation_data.npz"
ROLL = BASE / "late_lr_pair_v1/low_lr_rolling.npy"
PRIOR = BASE / "brow_state_observability_v1"
SOURCES = (
    "assets/audit_v5_brow_bias_timescale.py",
    "assets/audit_v5_brow_state_observability.py",
)
INPUTS = (DATA, ROLL, PRIOR / "protocol.json", PRIOR / "summary.json", PRIOR / "verification.json", PRIOR / "completion.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(array: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(array, dtype=np.float64)))))


def check_protocol() -> dict:
    protocol = read(OUT / "protocol.json")
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[field].items():
            assert sha256(ROOT / relative) == expected, f"Drift: {relative}"
    return protocol


def prepare() -> None:
    assert not OUT.exists(), "Preserve existing evidence; no overwrite"
    assert read(PRIOR / "completion.json")["status"] == "COMPLETE_VERIFIED_NOT_PRODUCTION"
    assert read(PRIOR / "verification.json")["status"] == "PASS"
    assert read(PRIOR / "protocol.json")["experiment"] == "E112"
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E113",
        "question": "How much of generated 20-frame brow-history error is a retrospective chain-constant offset versus within-chain variation?",
        "frozen_before_analysis": True,
        "source_hashes": {p: sha256(ROOT / p) for p in SOURCES},
        "input_hashes": {p.relative_to(ROOT).as_posix(): sha256(p) for p in INPUTS},
        "chain_starts": [0, 1000, 2000, 3000, 4000],
        "support": "Five already inspected validation chains, 19 overlapping conditioned windows per chain, five physical brow coefficients. No statistical independence claim for windows.",
        "decomposition": "For each chain and brow channel, e_j = mean(archived previous output frames10:30) - mean(current GT frames0:20), after physical scaling. Let c=mean_j e_j over all 19 windows, v_j=e_j-c. Pool equal-size chains/channels: mean(e²)=mean(c²)+mean(v²). Constant energy fraction is mean(c²)/mean(e²).",
        "limits": "c is estimated retrospectively with GT for all 19 windows, unavailable at inference; it is not a usable correction or a perceptual threshold. Constant position bias creates no jerk by itself. This analysis does not test smoothing, learned states, or generalize to new clips.",
        "stop": "Abort on identity/shape/nonfinite/hash failure; zero model calls, fits or updates.",
    })
    print("PREPARED E113")


def load_error() -> np.ndarray:
    with np.load(DATA, allow_pickle=False) as bank:
        gt = bank["target"]
        std = bank["face_std"][:5].astype(np.float64)
    generated = np.load(ROLL, allow_pickle=False)
    assert gt.shape == generated.shape == (5, 20, 34, 192)
    np.testing.assert_array_equal(gt[:, 1:, :20], gt[:, :-1, 10:30])
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], rtol=0, atol=1e-6)
    error = (generated[:, :-1, 10:30, 141:146].astype(np.float64).mean(axis=2)
             - gt[:, 1:, :20, 141:146].astype(np.float64).mean(axis=2)) * std
    assert error.shape == (5, 19, 5) and np.isfinite(error).all()
    return error


def parts(error: np.ndarray) -> dict:
    constant = error.mean(axis=1, keepdims=True)
    varying = error - constant
    total, c, v = rms(error), rms(constant), rms(varying)
    np.testing.assert_allclose(total**2, c**2 + v**2, atol=1e-14, rtol=0)
    return {
        "error_rms": total,
        "retrospective_constant_component_rms": c,
        "within_chain_varying_component_rms": v,
        "constant_error_energy_fraction": c**2 / total**2,
        "oracle_constant_removed_residual_rms": v,
    }


def analyze() -> None:
    protocol = check_protocol()
    assert not (OUT / "summary.json").exists(), "Preserve existing result"
    error = load_error()
    pooled = parts(error)
    by_chain = [{"chain_start": start, **parts(error[i:i+1])}
                for i, start in enumerate(protocol["chain_starts"])]
    previous = read(PRIOR / "summary.json")
    np.testing.assert_allclose(pooled["error_rms"], previous["pooled"]["generated_history_corruption"], atol=1e-12)
    write(OUT / "summary.json", {
        "status": "COMPLETE_VERIFIED_DESCRIPTIVE",
        "pooled": pooled,
        "by_chain": by_chain,
        "chains_with_constant_majority": sum(row["constant_error_energy_fraction"] > .5 for row in by_chain),
        "n_chains": 5,
        "n_overlapping_windows": 95,
        "interpretation": "Heterogeneous positional error: some chains have large persistent offsets, others varying errors. Retrospective constant decomposition is not inference-available, cannot establish causal gain from correction, and says nothing by itself about jerk.",
        "new_model_calls": 0,
        "fits": 0,
        "parameter_updates": 0,
    })
    print(json.dumps({"pooled": pooled, "by_chain": by_chain}, indent=2))


def verify() -> None:
    check_protocol()
    s = read(OUT / "summary.json")
    assert s["n_chains"] == 5 and s["n_overlapping_windows"] == 95
    assert len(s["by_chain"]) == 5
    # Recompute through squared sums and a temporal projection, independent of parts().
    e = load_error()
    temporal_average = np.einsum("ntc->nc", e) / e.shape[1]
    energy = float(np.einsum("ntc,ntc->", e, e) / e.size)
    constant_energy = float(np.einsum("nc,nc->", temporal_average, temporal_average) / temporal_average.size)
    varying_energy = float(np.einsum("ntc,ntc->", e - temporal_average[:, None], e - temporal_average[:, None]) / e.size)
    np.testing.assert_allclose(energy, constant_energy + varying_energy, atol=1e-14)
    np.testing.assert_allclose(s["pooled"]["constant_error_energy_fraction"], constant_energy/energy, atol=1e-13)
    for key in ("error_rms", "retrospective_constant_component_rms", "within_chain_varying_component_rms"):
        np.testing.assert_allclose(s["pooled"][key]**2,
                                   np.mean([row[key]**2 for row in s["by_chain"]]), rtol=1e-12)
    write(OUT / "verification.json", {"status": "PASS", "checks": ["frozen hashes", "GT/rolling overlap", "E112 error identity", "orthogonal energy identity", "independent einsum recomputation", "five equal-size chain aggregation"]})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_NOT_PRODUCTION", "new_model_calls": 0, "fits": 0, "parameter_updates": 0})
    print("PASS E113")


if __name__ == "__main__":
    {"prepare": prepare, "analyze": analyze, "verify": verify}[sys.argv[1]]()
