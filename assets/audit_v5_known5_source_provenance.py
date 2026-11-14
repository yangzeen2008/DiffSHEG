"""Map the repeatedly used E-095 five chains to GT source clips and speakers."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
SOURCE_MAP = ROOT / "paper-workbench/records/2026-09-25-val-source-index-map.json"
E095 = BASE / "late_lr_pair_v1"
SPECTRUM = BASE / "late_lr_physical_spectrum_v1/summary.json"
JERK = BASE / "late_lr_jerk_support_v1/summary.json"
OUT = BASE / "known5_source_provenance_v1/summary.json"
STARTS = (0, 1000, 2000, 3000, 4000)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Preserve existing audit: {OUT}")
    paths = [SOURCE_MAP, E095 / "protocol.json", E095 / "summary.json", SPECTRUM, JERK]
    mapping, protocol, e095, spectrum, jerk = [read(path) for path in paths]
    assert mapping["status"] == "GT_SOURCE_MAP_VERIFIED"
    val_manifest = next(value for key, value in protocol["cache_bindings"].items()
                        if "/val/bvh_rot_cache_len34_stride10/motion_manifest.json" in key.replace("\\", "/"))
    assert val_manifest == mapping["input_sha256"]["motion_manifest"]
    assert protocol["evaluation_indices"] == [start + i for start in STARTS for i in range(20)]
    assert [row["start"] for row in spectrum["results"]["e9"]["chains"]] == list(STARTS)
    assert [row["start"] for row in jerk["chains"]] == list(STARTS)

    metric_specs = {
        "arm_jerk_ratio": "e095",
        "arm_pose_rms_deg": "e095",
        "face_rmse": "e095",
        "arm_high_band_rms": "spectrum",
        "arm_stitched_jerk_rms": "jerk",
        "arm_interior_jerk_rms": "jerk",
        "arm_seam_jerk_rms": "jerk",
    }
    rows = []
    for i, start in enumerate(STARTS):
        matches = [clip for clip in mapping["clips"]
                   if clip["first_index"] <= start and start + 20 <= clip["end_index_exclusive"]]
        if len(matches) != 1:
            raise AssertionError(f"Chain {start} does not fit exactly one source clip")
        clip = matches[0]
        metrics = {}
        for label in ("e9", "control", "low_lr"):
            e095_row = e095["models"][label]["rolling"]["chains"][i]
            assert e095_row["start"] == start
            metrics[label] = {
                "arm_jerk_ratio": e095_row["metrics"]["arm_jerk_ratio"],
                "arm_pose_rms_deg": e095_row["metrics"]["arm_pose_rms_deg"],
                "face_rmse": e095_row["metrics"]["face_rmse"],
                "arm_high_band_rms": spectrum["results"][label]["chains"][i]
                                     ["groups"]["arm8"]["velocity_high_band_rms_deg_per_frame"],
                "arm_stitched_jerk_rms": jerk["chains"][i]["models"][label]["stitched_rms"],
                "arm_interior_jerk_rms": jerk["chains"][i]["models"][label]["interior_rms"],
                "arm_seam_jerk_rms": jerk["chains"][i]["models"][label]["seam_rms"],
            }
        rows.append({"start": start, "clip": clip["clip"], "speaker_id": clip["speaker_id"],
                     "local_window_start": start - clip["first_index"],
                     "clip_window_range": [clip["first_index"], clip["end_index_exclusive"]],
                     "metrics": metrics})

    by_speaker = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker_id"]].append(row)
    assert len({row["clip"] for row in rows}) == 5 and len(by_speaker) == 4
    speaker_rows = []
    for speaker, clips in sorted(by_speaker.items()):
        averages = {label: {metric: sum(row["metrics"][label][metric] for row in clips) / len(clips)
                            for metric in metric_specs}
                    for label in ("e9", "control", "low_lr")}
        speaker_rows.append({"speaker_id": speaker, "clip_starts": [row["start"] for row in clips],
                             "clip_count": len(clips), "descriptive_clip_means": averages})

    def count_better(rows_: list[dict], a: str, b: str, metric: str, key: str) -> int:
        return sum(row[key][a][metric] < row[key][b][metric] for row in rows_)

    comparisons = {}
    for baseline in ("control", "e9"):
        comparisons[f"low_lr_vs_{baseline}"] = {
            metric: {
                "clip_better": count_better(rows, "low_lr", baseline, metric, "metrics"),
                "speaker_better": count_better(speaker_rows, "low_lr", baseline, metric,
                                                "descriptive_clip_means"),
            }
            for metric in metric_specs
        }
    result = {
        "type": "post-hoc provenance and cluster-sensitivity audit, not an admission gate",
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): digest(path) for path in paths},
        "cache_id": mapping["cache_id"],
        "chains": rows,
        "speakers": speaker_rows,
        "comparisons": comparisons,
        "metric_sources": metric_specs,
        "limits": "Five previously reused validation clips from four speakers; two clips share speaker 0. Speaker means are descriptive equal-within-speaker clip averages, not independent repetitions, uncertainty estimates, or model admission.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=False)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "starts_clips_speakers":
                      [(row["start"], row["clip"], row["speaker_id"]) for row in rows],
                      "comparisons": comparisons}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
