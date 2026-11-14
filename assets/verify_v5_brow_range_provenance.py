"""Independent full-array verification of E124 range provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "brow_range_provenance_v2"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train/facial52"
CHANNELS = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reconstruct(array: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    n = len(array)
    output = np.full((n, 180, 5), np.nan)
    for window in range(16):
        segment = array[:, window, :30, 141:146].astype(np.float64)*std+mean
        start = 10*window
        old = output[:, start:start+30]
        seen = np.isfinite(old)
        if np.any(seen):
            np.testing.assert_allclose(old[seen], segment[seen], rtol=0, atol=1e-5)
        old[~seen] = segment[~seen]
    assert np.isfinite(output).all()
    return output


def values(array: np.ndarray) -> dict:
    flat = array.ravel()
    neg = flat < -0.000001
    pos = flat > 1.000001
    exceed = np.concatenate((-flat[neg], flat[pos]-1))
    return {"n_values": len(flat), "below_zero_count": int(neg.sum()),
            "above_one_count": int(pos.sum()), "outside_count": int(neg.sum()+pos.sum()),
            "outside_fraction": float((neg.sum()+pos.sum())/len(flat)),
            "minimum": float(np.min(flat)), "maximum": float(np.max(flat)),
            "excess_magnitude_median": float(np.percentile(exceed, 50)) if exceed.size else None,
            "excess_magnitude_p95": float(np.percentile(exceed, 95)) if exceed.size else None}


def panel(array: np.ndarray) -> dict:
    main = array[:, 30:180]
    entry = np.tile(np.r_[np.ones(3, dtype=bool), np.zeros(7, dtype=bool)], 15)
    return {"whole": values(array), "first_window": values(array[:, :30]),
            "committed": values(main), "entry": values(main[:, entry]),
            "interior": values(main[:, ~entry]),
            "by_channel": {channel: values(main[:, :, i]) for i, channel in enumerate(CHANNELS)}}


def compare(expected: object, actual: object, where: str) -> int:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and expected.keys() == actual.keys(), where
        return sum(compare(item, actual[key], where+"."+key) for key, item in expected.items())
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual), where
        return sum(compare(e, a, f"{where}[{i}]") for i, (e, a) in enumerate(zip(expected, actual)))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        np.testing.assert_allclose(expected, actual, atol=2e-10, rtol=0, err_msg=where)
        return 1
    assert expected == actual, where
    return 1


def main() -> None:
    protocol, summary = read(OUT / "protocol.json"), read(OUT / "summary.json")
    assert protocol["experiment"] == "E124" and summary["status"] == "ANALYZED_PENDING_INDEPENDENT_VERIFICATION"
    assert not (OUT / "verification.json").exists() and not (OUT / "completion.json").exists()
    for section in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[section].items():
            assert sha(ROOT / relative) == expected, relative
    assert sha(ROOT / "assets/audit_v5_brow_range_provenance_v2.py") == summary["analysis_script_sha256"]
    mean, std = np.load(CACHE / "json_mean.npy")[:5], np.load(CACHE / "json_std.npy")[:5]
    checked = compare(mean.tolist(), summary["cache_face_mean_first5"], "mean")
    checked += compare(std.tolist(), summary["cache_face_std_first5"], "std")
    assert tuple(summary["channels"]) == CHANNELS
    independent = {}
    for name, archive, source in (
        ("prior_fit", BASE / "causal_brow_state_screen_v1/rollouts.npz", BASE / "causal_brow_state_screen_v1/protocol.json"),
        ("fresh_check", BASE / "brow_state_reconstruct_v1/check_rollouts.npz", BASE / "brow_state_reconstruct_v1/protocol.json")):
        with np.load(archive, allow_pickle=False) as bank:
            np.testing.assert_array_equal(bank["face_mean"][:5], mean)
            np.testing.assert_array_equal(bank["face_std"][:5], std)
            generated = reconstruct(bank["generated"], mean, std)
            target = reconstruct(bank["target"], mean, std)
        row = summary["cohorts"][name]
        assert len(generated) == row["n_clips"] == len(row["by_clip"])
        g, t = panel(generated), panel(target)
        checked += compare(g, row["generated"], name+".generated")
        checked += compare(t, row["target"], name+".target")
        selected = read(source)["selected_clips" if name == "prior_fit" else "selected_check_clips"]
        for i, clip in enumerate(row["by_clip"]):
            assert clip["clip"] == selected[i]["clip"] and clip["speaker"] == selected[i]["speaker"]
            checked += compare(panel(generated[i:i+1]), clip["generated"], f"{name}.clip{i}.generated")
            checked += compare(panel(target[i:i+1]), clip["target"], f"{name}.clip{i}.target")
        rate_ratio = g["entry"]["outside_fraction"]/g["interior"]["outside_fraction"] if g["interior"]["outside_fraction"] else None
        independent[name] = {"target_committed_outside_count": t["committed"]["outside_count"],
                             "pred_committed_outside_count": g["committed"]["outside_count"],
                             "pred_entry_to_interior_violation_rate_ratio": rate_ratio}
    independent["gt_range_gate_supported_on_these_clips"] = all(independent[k]["target_committed_outside_count"] == 0 for k in ("prior_fit", "fresh_check"))
    independent["pred_violation_entry_concentrated_both_cohorts"] = all(
        independent[k]["pred_entry_to_interior_violation_rate_ratio"] is not None and
        independent[k]["pred_entry_to_interior_violation_rate_ratio"] >= 2
        for k in ("prior_fit", "fresh_check"))
    checked += compare(independent, summary["gate"], "gate")
    assert summary["model_calls"] == summary["model_updates"] == 0
    write(OUT / "verification.json", {"status": "PASS", "numeric_fields_checked": checked,
                                      "method": "Independent overlap reconstruction and flattened boolean counts; all clip/channel/cohort range fields and interpretation flags replayed.",
                                      "verifier_sha256": sha(Path(__file__)), "gate": independent})
    write(OUT / "completion.json", {"status": "COMPLETE_VERIFIED_DESCRIPTIVE",
                                    "protocol_sha256": sha(OUT / "protocol.json"),
                                    "summary_sha256": sha(OUT / "summary.json"),
                                    "verification_sha256": sha(OUT / "verification.json"),
                                    "model_calls": 0, "model_updates": 0})
    print(json.dumps({"status": "PASS", "numeric_fields_checked": checked, "gate": independent}, indent=2))


if __name__ == "__main__":
    main()
