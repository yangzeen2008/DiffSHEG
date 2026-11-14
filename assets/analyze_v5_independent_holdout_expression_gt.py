"""Outcome-blind raw-coefficient facial baseline on the fixed R-016 chains."""

import ast
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

print("stage: stdlib loaded", flush=True)
import lmdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "independent_holdout_expression_gt_baseline.json"
CACHE = "beat_4english_15_141_sync_v3_principal_v4"
STARTS = (250, 1267, 2260, 3250)
WINDOWS = 20
COMMIT = slice(20, 30)
FACE_SOURCE = ROOT / "assets/analyze_full_validation_transitions.py"


def static_face_names(path):
    """Read the literal channel list without importing the heavyweight analyzer."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    matches = [node.value for node in tree.body
               if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "FACE_COEFFICIENTS"
                       for target in node.targets)]
    assert len(matches) == 1
    return tuple(ast.literal_eval(matches[0]))


NAMES = static_face_names(FACE_SOURCE)
GROUPS = {
    "all51": tuple(range(51)),
    "mouth_jaw": tuple(i for i, name in enumerate(NAMES)
                       if name.startswith(("mouth", "jaw"))),
    "upper_face": tuple(i for i, name in enumerate(NAMES)
                        if not name.startswith(("mouth", "jaw"))),
    "jawOpen": (NAMES.index("jawOpen"),),
}
assert len(NAMES) == 51 and len(GROUPS["mouth_jaw"]) + len(GROUPS["upper_face"]) == 51


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rms(array):
    return float(np.sqrt(np.mean(np.square(array))))


def consecutive(first, second):
    """Same person, 24-frame action overlap and 15 FPS-to-16 kHz audio overlap."""
    if not np.array_equal(first[8], second[8]):
        return False
    if not np.allclose(first[1][10:], second[1][:24], rtol=0, atol=1e-5):
        return False
    step = 10 * 16000 / 15
    return any(np.allclose(first[2][-(len(first[2]) - offset):],
                           second[2][:len(second[2]) - offset], rtol=0, atol=1e-7)
               for offset in (math.floor(step), math.ceil(step)))


def derivative_masks():
    seam_velocity = np.zeros(199, dtype=bool)
    seam_velocity[np.arange(10, 200, 10) - 1] = True
    seam_jerk = np.zeros(197, dtype=bool)
    for boundary in range(10, 200, 10):
        seam_jerk[boundary - 3:boundary] = True
    assert seam_velocity.sum() == 19 and seam_jerk.sum() == 57
    assert (~seam_jerk).sum() == 140
    return seam_velocity, seam_jerk


def group_metrics(raw, indices):
    selected = raw[:, indices]
    velocity = np.diff(selected, axis=0)
    jerk = np.diff(velocity, n=2, axis=0)
    seam_velocity, seam_jerk = derivative_masks()
    interior = np.stack([
        np.diff(velocity[i * 10:i * 10 + 9], n=2, axis=0)
        for i in range(20)])
    np.testing.assert_allclose(interior.reshape(140, len(indices)), jerk[~seam_jerk],
                               rtol=0, atol=0)
    return {
        "raw_coefficient_rms": rms(selected),
        "velocity_rms_coefficient_per_frame": rms(velocity),
        "interior_jerk_rms_coefficient_per_frame3": rms(jerk[~seam_jerk]),
        "seam_jerk_rms_coefficient_per_frame3": rms(jerk[seam_jerk]),
        "range_p05": float(np.percentile(selected, 5)),
        "range_p95": float(np.percentile(selected, 95)),
        "significant_out_of_range_rate": float(np.mean(
            (selected < -0.01) | (selected > 1.01))),
    }


def main():
    print("stage: begin fixed-chain GT audit", flush=True)
    verify_existing = sys.argv[1:] == ["--verify-existing"]
    if sys.argv[1:] and not verify_existing:
        raise ValueError("Only --verify-existing is supported")
    if OUT.exists() and not verify_existing:
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    if verify_existing and not OUT.exists():
        raise FileNotFoundError(OUT)
    val = ROOT / "data/BEAT/beat_cache" / CACHE / "val"
    train = ROOT / "data/BEAT/beat_cache" / CACHE / "train"
    cache = val / "bvh_rot_cache_len34_stride10"
    manifest = json.loads((cache / "motion_manifest.json").read_text())
    assert manifest["cache_id"] == "95337d7cf22c4b16b4a7c3906ad40658"
    assert manifest["sample_count"] == 4609
    train_mean = train / "facial52/json_mean.npy"
    train_std = train / "facial52/json_std.npy"
    val_mean = val / "facial52/json_mean.npy"
    val_std = val / "facial52/json_std.npy"
    mean, std = np.load(train_mean), np.load(train_std)
    assert mean.shape == std.shape == (51,)
    np.testing.assert_array_equal(mean, np.load(val_mean))
    np.testing.assert_array_equal(std, np.load(val_std))
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    print("stage: facial stats bound", flush=True)
    assert not any(start < old + 20 and old < start + 20
                   for start in STARTS for old in
                   (0, 1000, 2000, 3000, 4000, 500, 1500, 2500, 3500))
    chains = []
    env = lmdb.open(str(cache), readonly=True, lock=False, readahead=False)
    try:
        with env.begin() as txn:
            for start in STARTS:
                rows = []
                for index in range(start, start + WINDOWS):
                    blob = txn.get(f"{index:05d}".encode("ascii"))
                    if blob is None:
                        raise IndexError(index)
                    row = pickle.loads(blob)
                    assert len(row) == 9 and row[4].shape == (34, 51)
                    rows.append(row)
                assert all(consecutive(a, b) for a, b in zip(rows, rows[1:]))
                assert all(np.allclose(a[4][10:34], b[4][:24], rtol=0, atol=1e-5)
                           for a, b in zip(rows, rows[1:]))
                normalized = np.concatenate([row[4][COMMIT] for row in rows])
                assert normalized.shape == (200, 51) and np.isfinite(normalized).all()
                raw = normalized * std + mean
                assert np.isfinite(raw).all()
                chains.append({
                    "start": start, "person": str(rows[0][8]),
                    "groups": {name: group_metrics(raw, indices)
                               for name, indices in GROUPS.items()},
                })
                print(f"stage: GT chain {start} complete", flush=True)
    finally:
        env.close()
    averages = {name: {key: float(np.mean([chain["groups"][name][key]
                                            for chain in chains]))
                       for key in chains[0]["groups"][name]}
                for name in GROUPS}
    result = {
        "status": "OUTCOME_BLIND_EXPRESSION_GT_ONLY",
        "cache": CACHE, "cache_id": manifest["cache_id"],
        "face_channel_source_sha256": digest(FACE_SOURCE),
        "facial_mean_sha256": digest(train_mean),
        "facial_std_sha256": digest(train_std),
        "facial_channel_names": NAMES,
        "groups": {key: [NAMES[i] for i in indices] for key, indices in GROUPS.items()},
        "chain_starts": STARTS, "windows_per_chain": WINDOWS,
        "frames_per_chain": 200, "fps": 15,
        "committed_slice_per_window": [20, 30],
        "derivative_definition": "Raw coefficient first difference velocity and its second difference jerk; 140 interior and 57 seam jerk time steps per chain, same boundary partition as R-017.",
        "models_loaded": False, "candidate_outputs_read": False,
        "reference_outputs_read": False, "training_updates": 0,
        "means_across_four_chains": averages, "chains": chains,
        "limitations": [
            "GT is one recorded facial sequence, not unique acceptable facial motion.",
            "Coefficient MSE/dynamics cannot establish audio-lip perceptual synchrony.",
            "Four chains are index-disjoint from prior screens, not proven speaker/session independent.",
        ],
    }
    if verify_existing:
        assert json.loads(OUT.read_text(encoding="utf-8")) == json.loads(json.dumps(result))
    else:
        OUT.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "verify_existing": verify_existing,
                      "mouth_jaw_mean": averages["mouth_jaw"],
                      "jawOpen_mean": averages["jawOpen"],
                      "path": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
