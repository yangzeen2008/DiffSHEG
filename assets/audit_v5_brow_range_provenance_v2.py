"""E124: physical brow range provenance in archived original rollouts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "brow_range_provenance_v2"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train/facial52"
CHANNELS = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def prepare() -> None:
    assert not OUT.exists(), "Preserve frozen evidence"
    assert read(BASE / "brow_entry_hermite_screen_v1/completion.json")["status"] == "COMPLETE_VERIFIED_OFFLINE_REJECT"
    assert read(BASE / "brow_range_provenance_v1/failure.json")["status"] == "STOPPED_ANALYSIS_ASSERTION"
    inputs = [BASE / "causal_brow_state_screen_v1" / n for n in ("protocol.json", "rollouts.npz")]
    inputs += [BASE / "brow_state_reconstruct_v1" / n for n in ("protocol.json", "check_rollouts.npz")]
    inputs += [BASE / "brow_entry_hermite_screen_v1" / n for n in ("protocol.json", "summary.json", "completion.json")]
    inputs += [BASE / "brow_range_provenance_v1" / n for n in ("protocol.json", "failure.json")]
    inputs += [CACHE / n for n in ("json_mean.npy", "json_std.npy")]
    source = Path(__file__)
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E124",
        "revision": "v2 after v1 stopped on an incorrect single-channel shape assertion; no outcome was computed in v1",
        "question": "Is the [0,1] brow range assumed by E123 present in true target data, and is original-model range violation an entry-only or persistent phenomenon?",
        "source_hashes": {source.relative_to(ROOT).as_posix(): sha(source)},
        "input_hashes": {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
        "method": "For every one of E114 12 and E120 4 already inspected train clips, reconstruct 180 unique brow frames from original 16-window archives and compare target vs generated after physical denormalization. Check both archived face statistics against cache train json_mean/std. Count coefficients outside [0,1] by side, channel, clip, and entry (three of ten committed frames) vs interior (seven of ten). Also report first-window separately, min/max, side of violation, and conditional excess-magnitude quantiles. No selection, threshold optimization, candidate output, or model calls.",
        "interpretation": "If GT violations exist, the hard range gate in E123 requires qualification. If GT has none while original predictions violate, infer a model-output support mismatch on these clips, not a Flow Matching impossibility or a root cause of jerk. Entry concentration requires predicted entry violation rate at least twice interior rate in both cohorts; otherwise call violations persistent/distributed. Counts are coefficient-frame values; windows and channels are not independent samples.",
        "budget": {"model_calls": 0, "model_updates": 0, "analysis_seconds_max": 20},
        "limits": "Existing train-cache clips previously inspected; no sealed validation outputs. These arrays alone do not prove the full training distribution has [0,1] support or that clipping helps quality. Current code-path contract must be cited separately from historical checkpoint hashes.",
    })
    print("PREPARED E124")


def stitch(array: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    assert array.shape[1:] == (16, 34, 192)
    np.testing.assert_allclose(array[:, 1:, :20], array[:, :-1, 10:30], atol=1e-6, rtol=0)
    first = array[:, 0, :30, 141:146]
    rest = array[:, 1:, 20:30, 141:146].reshape(len(array), 150, 5)
    return np.concatenate((first, rest), axis=1).astype(np.float64)*std+mean


def stats(data: np.ndarray) -> dict:
    assert data.ndim == 3 and data.shape[-1] in (1, 5) and np.isfinite(data).all()
    below, above = data < -1e-6, data > 1+1e-6
    excess = np.maximum(-data, data-1)[below | above]
    return {"n_values": int(data.size), "below_zero_count": int(below.sum()),
            "above_one_count": int(above.sum()), "outside_count": int((below | above).sum()),
            "outside_fraction": float((below | above).mean()),
            "minimum": float(data.min()), "maximum": float(data.max()),
            "excess_magnitude_median": float(np.median(excess)) if len(excess) else None,
            "excess_magnitude_p95": float(np.quantile(excess, .95)) if len(excess) else None}


def analyze(data: np.ndarray) -> dict:
    assert data.shape[1:] == (180, 5)
    first = data[:, :30]
    committed = data[:, 30:180]
    masks = np.arange(150)%10 < 3
    return {"whole": stats(data), "first_window": stats(first),
            "committed": stats(committed),
            "entry": stats(committed[:, masks]), "interior": stats(committed[:, ~masks]),
            "by_channel": {name: stats(committed[:, :, i:i+1]) for i, name in enumerate(CHANNELS)}}


def run() -> None:
    protocol = read(OUT / "protocol.json")
    assert protocol["experiment"] == "E124" and not (OUT / "summary.json").exists()
    for section in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[section].items():
            assert sha(ROOT / relative) == expected, relative
    cache_mean = np.load(CACHE / "json_mean.npy")[:5].astype(np.float64)
    cache_std = np.load(CACHE / "json_std.npy")[:5].astype(np.float64)
    cohorts = {}
    for name, archive, source in (
        ("prior_fit", BASE / "causal_brow_state_screen_v1/rollouts.npz", BASE / "causal_brow_state_screen_v1/protocol.json"),
        ("fresh_check", BASE / "brow_state_reconstruct_v1/check_rollouts.npz", BASE / "brow_state_reconstruct_v1/protocol.json")):
        with np.load(archive, allow_pickle=False) as bank:
            mean, std = bank["face_mean"][:5].astype(np.float64), bank["face_std"][:5].astype(np.float64)
            np.testing.assert_array_equal(mean, cache_mean)
            np.testing.assert_array_equal(std, cache_std)
            generated = stitch(bank["generated"], mean, std)
            target = stitch(bank["target"], mean, std)
        selected = read(source)["selected_clips" if name == "prior_fit" else "selected_check_clips"]
        assert len(selected) == len(generated)
        clips = [{"clip": row["clip"], "speaker": row["speaker"],
                  "generated": analyze(generated[i:i+1]), "target": analyze(target[i:i+1])}
                 for i, row in enumerate(selected)]
        cohorts[name] = {"n_clips": len(selected), "generated": analyze(generated),
                         "target": analyze(target), "by_clip": clips}
    gate = {name: {
        "target_committed_outside_count": row["target"]["committed"]["outside_count"],
        "pred_committed_outside_count": row["generated"]["committed"]["outside_count"],
        "pred_entry_to_interior_violation_rate_ratio": (
            row["generated"]["entry"]["outside_fraction"] / row["generated"]["interior"]["outside_fraction"]
            if row["generated"]["interior"]["outside_fraction"] else None),
    } for name, row in cohorts.items()}
    gate["gt_range_gate_supported_on_these_clips"] = all(gate[name]["target_committed_outside_count"] == 0 for name in cohorts)
    gate["pred_violation_entry_concentrated_both_cohorts"] = all(
        gate[name]["pred_entry_to_interior_violation_rate_ratio"] is not None
        and gate[name]["pred_entry_to_interior_violation_rate_ratio"] >= 2 for name in cohorts)
    write(OUT / "summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                                  "channels": CHANNELS, "cohorts": cohorts, "gate": gate,
                                  "cache_face_mean_first5": cache_mean.tolist(),
                                  "cache_face_std_first5": cache_std.tolist(),
                                  "model_calls": 0, "model_updates": 0,
                                  "analysis_script_sha256": sha(Path(__file__)), "limits": protocol["limits"]})
    print(json.dumps({"cohorts": {name: {"generated": row["generated"], "target": row["target"]}
                                   for name, row in cohorts.items()}, "gate": gate}, indent=2))


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
