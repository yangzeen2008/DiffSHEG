"""Reconstruct and verify the v3 validation LMDB index-to-source map.

Reads only GT cache rows, their manifests, and the original cache build log.
Prints a JSON sidecar to stdout; never reads candidate/model outputs or writes files.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import re
from pathlib import Path

import lmdb
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CACHE = "beat_4english_15_141_sync_v3_principal_v4"
VAL = ROOT / "data" / "BEAT" / "beat_cache" / CACHE / "val"
LMDB = VAL / "bvh_rot_cache_len34_stride10"
MOTION_MANIFEST = LMDB / "motion_manifest.json"
TEMPORAL_MANIFEST = VAL / "temporal_alignment_manifest.json"
BUILD_LOG = ROOT / "logs" / "build_beat_4english_15_141_sync_v3_principal_v4.log"
EXPECTED_CACHE_ID = "95337d7cf22c4b16b4a7c3906ad40658"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audio_continuous(first: np.ndarray, second: np.ndarray) -> bool:
    step = 10 * 16000 / 15
    return any(
        np.allclose(first[-(len(first) - offset) :], second[: len(second) - offset], rtol=0, atol=1e-7)
        for offset in (math.floor(step), math.ceil(step))
    )


def main() -> None:
    motion = json.loads(MOTION_MANIFEST.read_text(encoding="utf-8"))
    temporal = json.loads(TEMPORAL_MANIFEST.read_text(encoding="utf-8"))
    assert motion["cache_id"] == EXPECTED_CACHE_ID
    assert motion["sample_count"] == 4609
    assert motion["gesture_layout"] == "beat_spine_neck_141_canonical_v1"
    assert motion["pose_length"] == 34 and motion["stride"] == 10
    assert motion["target_pose_fps"] == temporal["target_pose_fps"] == 15
    assert motion["audio_sample_rate"] == temporal["audio_sample_rate"] == 16000
    assert motion["temporal_manifest_id"] == temporal["manifest_id"]
    assert len(temporal["clips"]) == temporal["clip_count"] == 52

    log = BUILD_LOG.read_text(encoding="utf-8", errors="replace")
    train_done = log.index("Prepared BEAT train motion cache")
    val_done = log.index("Prepared BEAT val motion cache", train_done)
    val_log = log[train_done:val_done]
    log_names = re.findall(r"Building cache for Pose\s+(\S+)\s+----", val_log)
    log_counts = [int(value) for value in re.findall(r"(\d+) clips is expected with stride 10", val_log)]
    assert len(log_names) == len(log_counts) == 52
    assert log_names == [clip["clip"] for clip in temporal["clips"]]
    assert re.search(r"no\. of excluded samples: 0 \(0\.0%\)", val_log)

    clips = []
    next_index = 0
    naive_total = 0
    for clip, log_count in zip(temporal["clips"], log_counts):
        frames = int(clip["target_frames"])
        full_seconds_frames = (frames // 15) * 15
        count = (full_seconds_frames - 34) // 10 + 1
        naive_total += (frames - 34) // 10 + 1
        assert count == log_count and count > 0, clip["clip"]
        speaker_id = int(clip["clip"].split("_")[0]) - 1
        clips.append(
            {
                "clip": clip["clip"],
                "speaker_id": speaker_id,
                "first_index": next_index,
                "end_index_exclusive": next_index + count,
                "window_count": count,
                "target_frames": frames,
                "full_seconds_frames": full_seconds_frames,
            }
        )
        next_index += count
    assert naive_total == 4612
    assert next_index == sum(log_counts) == motion["sample_count"]

    env = lmdb.open(str(LMDB), readonly=True, lock=False, readahead=False)
    checked_rows = checked_motion_edges = checked_audio_edges = 0
    try:
        with env.begin(write=False) as txn:
            assert txn.stat()["entries"] == motion["sample_count"]
            for clip in clips:
                previous_motion = previous_audio = None
                for index in range(clip["first_index"], clip["end_index_exclusive"]):
                    blob = txn.get(f"{index:05d}".encode("ascii"))
                    assert blob is not None, index
                    row = pickle.loads(blob)
                    assert isinstance(row, (list, tuple)) and len(row) == 9, index
                    current_motion = np.asarray(row[1])
                    current_audio = np.asarray(row[2])
                    speaker = np.asarray(row[8]).reshape(-1)
                    assert current_motion.shape == (34, 141), index
                    assert speaker.size == 1 and int(speaker[0]) == clip["speaker_id"], index
                    if previous_motion is not None:
                        assert np.allclose(previous_motion[10:], current_motion[:24], rtol=0, atol=1e-5), index
                        assert audio_continuous(previous_audio, current_audio), index
                        checked_motion_edges += 1
                        checked_audio_edges += 1
                    previous_motion, previous_audio = current_motion, current_audio
                    checked_rows += 1
    finally:
        env.close()
    assert checked_rows == 4609
    assert checked_motion_edges == checked_audio_edges == 4609 - 52

    result = {
        "status": "GT_SOURCE_MAP_VERIFIED",
        "cache": CACHE,
        "cache_id": motion["cache_id"],
        "axis_angle_stats_id": motion["axis_angle_stats_id"],
        "temporal_manifest_id": temporal["manifest_id"],
        "input_sha256": {
            "motion_manifest": sha256(MOTION_MANIFEST),
            "temporal_manifest": sha256(TEMPORAL_MANIFEST),
            "build_log": sha256(BUILD_LOG),
        },
        "window_frame_mapping": {
            "local_window_index": "sample_index - first_index",
            "source_frame_start_inclusive": "10 * local_window_index",
            "source_frame_end_exclusive": "source_frame_start_inclusive + 34",
            "committed_frame_start_inclusive": "source_frame_start_inclusive + 20",
            "committed_frame_end_exclusive": "source_frame_start_inclusive + 30",
        },
        "validation": {
            "clip_count": 52,
            "sample_count": checked_rows,
            "naive_unrounded_window_count": naive_total,
            "full_seconds_window_count": next_index,
            "build_log_excluded_samples": 0,
            "speaker_rows_checked": checked_rows,
            "intra_clip_motion_edges_checked": checked_motion_edges,
            "intra_clip_audio_edges_checked": checked_audio_edges,
            "candidate_outputs_read": False,
            "model_loaded": False,
        },
        "clips": clips,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
