"""Read-only train-cache audit of four-window continuous supervision units."""

import hashlib
import json
import math
import pickle
from pathlib import Path

import lmdb
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "multiwindow_training_unit_audit_v1.json"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4"
STARTS = (0, 1000, 5000, 10000, 15000, 20000, 25006, 30003)
WINDOWS = 20
HUBERT = CACHE / "train/aud_feat_cache/hubert_large_ls960_ft"


def row(txn, index):
    blob = txn.get(f"{index:05d}".encode("ascii"))
    if blob is None:
        raise IndexError(index)
    sample = pickle.loads(blob)
    assert len(sample) == 9
    motion = np.asarray(sample[1], dtype=np.float32)
    audio = np.asarray(sample[2], dtype=np.float32).reshape(-1)
    facial = np.asarray(sample[4], dtype=np.float32)
    person = np.asarray(sample[8])
    assert motion.shape == (34, 141) and facial.shape == (34, 51)
    assert np.isfinite(motion).all() and np.isfinite(audio).all() and np.isfinite(facial).all()
    feature = np.load(HUBERT / f"{index:05d}.npy", allow_pickle=False)
    assert feature.shape == (113, 1024) and np.isfinite(feature).all()
    return {"index": index, "motion": motion, "facial": facial,
            "audio": audio, "person": person, "feature": feature}


def consecutive(first, second):
    person = bool(np.array_equal(first["person"], second["person"]))
    motion_error = float(np.max(np.abs(first["motion"][10:] - second["motion"][:24])))
    face_error = float(np.max(np.abs(first["facial"][10:] - second["facial"][:24])))
    first_audio, second_audio = first["audio"], second["audio"]
    exact = 10 * 16000 / 15
    shifts = (math.floor(exact), math.ceil(exact))
    audio_errors = {shift: float(np.max(np.abs(first_audio[shift:] - second_audio[:-shift])))
                    for shift in shifts if len(first_audio) == len(second_audio) and shift < len(first_audio)}
    audio_step = min(audio_errors, key=audio_errors.get)
    audio_error = audio_errors[audio_step]
    feature_errors = {}
    for shift in (33, 34):
        a, b = first["feature"][shift:], second["feature"][:-shift]
        difference = a - b
        baseline = float(np.sqrt((np.mean(a * a) + np.mean(b * b)) / 2))
        feature_errors[shift] = {"rms": float(np.sqrt(np.mean(difference * difference))),
                                 "relative_rms": float(np.sqrt(np.mean(difference * difference))) / max(baseline, 1e-12),
                                 "central_relative_rms": float(np.sqrt(np.mean(difference[10:-10] ** 2))) /
                                      max(float(np.sqrt((np.mean(a[10:-10] ** 2) + np.mean(b[10:-10] ** 2)) / 2)), 1e-12)}
    best_feature_shift = min(feature_errors, key=lambda key: feature_errors[key]["rms"])
    return {"previous": first["index"], "current": second["index"],
            "same_person": person, "motion_overlap_max_abs": motion_error,
            "facial_overlap_max_abs": face_error,
            "raw_audio_step_samples": audio_step, "raw_audio_overlap_max_abs": audio_error,
            "best_hubert_step_frames": best_feature_shift,
            "hubert_overlap": feature_errors[best_feature_shift],
            "all_required_contiguous": person and motion_error <= 1e-5 and face_error <= 1e-5 and audio_error <= 1e-7}


def training_unit(group):
    assert len(group) == 4
    motion = np.concatenate([group[0]["motion"][:20]] +
                            [item["motion"][20:30] for item in group])
    face = np.concatenate([group[0]["facial"][:20]] +
                          [item["facial"][20:30] for item in group])
    reference_motion = np.concatenate([group[0]["motion"]] +
                                      [item["motion"][24:34] for item in group[1:3]] +
                                      [group[3]["motion"][24:30]])
    reference_face = np.concatenate([group[0]["facial"]] +
                                    [item["facial"][24:34] for item in group[1:3]] +
                                    [group[3]["facial"][24:30]])
    assert motion.shape == reference_motion.shape == (60, 141)
    assert face.shape == reference_face.shape == (60, 51)
    motion_error = float(np.max(np.abs(motion - reference_motion)))
    face_error = float(np.max(np.abs(face - reference_face)))
    assert motion_error <= 1e-5 and face_error <= 1e-5
    assert np.isfinite(motion).all() and np.isfinite(face).all()
    return {"indices": [item["index"] for item in group],
            "frames": 60, "known_prefix_frames": 20, "committed_frames": 40,
            "motion_reconstruction_max_abs": motion_error,
            "facial_reconstruction_max_abs": face_error,
            "motion_sha256": hashlib.sha256(motion.tobytes()).hexdigest(),
            "facial_sha256": hashlib.sha256(face.tobytes()).hexdigest()}


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    train_manifest = json.loads((CACHE / "train/bvh_rot_cache_len34_stride10/motion_manifest.json").read_text())
    val_manifest = json.loads((CACHE / "val/bvh_rot_cache_len34_stride10/motion_manifest.json").read_text())
    assert (train_manifest["split"], val_manifest["split"]) == ("train", "val")
    assert (train_manifest["sample_count"], val_manifest["sample_count"]) == (38468, 4609)
    assert train_manifest["axis_angle_stats_id"] == val_manifest["axis_angle_stats_id"]
    assert train_manifest["cache_id"] != val_manifest["cache_id"]
    assert train_manifest["target_pose_fps"] == train_manifest["target_facial_fps"] == 15
    assert train_manifest["audio_sample_rate"] == 16000
    env = lmdb.open(str(CACHE / "train/bvh_rot_cache_len34_stride10"), readonly=True, lock=False)
    adjacencies, units = [], []
    try:
        with env.begin() as txn:
            for start in STARTS:
                windows = [row(txn, index) for index in range(start, start + WINDOWS)]
                pairs = [consecutive(a, b) for a, b in zip(windows, windows[1:])]
                adjacencies.extend(pairs)
                assert all(item["all_required_contiguous"] for item in pairs), start
                for offset in range(0, WINDOWS, 4):
                    units.append(training_unit(windows[offset:offset + 4]))
    finally:
        env.close()
    assert len(adjacencies) == 152 and len(units) == 40
    feature_relative = np.array([item["hubert_overlap"]["relative_rms"] for item in adjacencies])
    feature_central = np.array([item["hubert_overlap"]["central_relative_rms"] for item in adjacencies])
    result = {"status": "READ_ONLY_TRAIN_MULTIWINDOW_UNIT_DATA_AUDIT",
              "train_cache_id": train_manifest["cache_id"],
              "val_cache_id_read_from_manifest_only": val_manifest["cache_id"],
              "stats_id": train_manifest["axis_angle_stats_id"],
              "starts": STARTS, "windows_per_chain": WINDOWS,
              "adjacency_count": len(adjacencies), "unit_count": len(units),
              "unit_pose_frames": 60, "unit_velocity_samples": 59,
              "unit_full_first_nonzero_hz": 15 / 59,
              "unit_generated_dependent_velocity_endpoints": 40,
              "unit_generated_support_first_nonzero_hz": 15 / 40,
              "max_motion_overlap_abs": max(item["motion_overlap_max_abs"] for item in adjacencies),
              "max_facial_overlap_abs": max(item["facial_overlap_max_abs"] for item in adjacencies),
              "max_raw_audio_overlap_abs": max(item["raw_audio_overlap_max_abs"] for item in adjacencies),
              "max_unit_motion_reconstruction_abs": max(item["motion_reconstruction_max_abs"] for item in units),
              "max_unit_facial_reconstruction_abs": max(item["facial_reconstruction_max_abs"] for item in units),
              "hubert_relative_overlap_rms_median": float(np.median(feature_relative)),
              "hubert_relative_overlap_rms_range": [float(np.min(feature_relative)), float(np.max(feature_relative))],
              "hubert_central_relative_overlap_rms_median": float(np.median(feature_central)),
              "hubert_best_shift_counts": {str(shift): sum(item["best_hubert_step_frames"] == shift for item in adjacencies)
                                           for shift in (33, 34)},
              "adjacencies": adjacencies, "units": units,
              "validation_rows_read": 0, "model_loaded": False, "training_updates": 0,
              "limitations": ["Different train/val cache IDs do not prove raw recording source disjointness.",
                              "Per-window HuBERT contextual embeddings need not match at overlap; naive long-feature concatenation is unsupported.",
                              "Data continuity does not establish a feasible differentiable multiwindow generator or diversity-safe spectral objective."]}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("adjacency_count", "unit_count", "max_motion_overlap_abs",
                       "max_facial_overlap_abs", "max_raw_audio_overlap_abs",
                       "hubert_relative_overlap_rms_median", "hubert_best_shift_counts")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
