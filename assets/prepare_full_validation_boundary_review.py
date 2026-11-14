"""Prepare bounded GT/blend5/blend7 clips around full-validation outliers."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import soundfile as sf


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets.sync_v1_bvh_export import (  # noqa: E402
    rotation_error_degrees,
    write_sync_v1_bvh,
)


EXPERIMENT = "beat_FM_aa_x0_aligned_sync_v1"
RESULT_PREFIX = "BestPCK_e499_sequential_overlap24_sync_fullval"
PRED_BASE = (
    ROOT / "results" / "beat_34" / "test_on_val" / EXPERIMENT / "fixStart24"
)
GT_ROOT = (
    ROOT
    / "results"
    / "beat_34"
    / "test_on_val_GT"
    / EXPERIMENT
    / "fixStart24"
    / f"{RESULT_PREFIX}_gt_v1"
)
PRED_ROOTS = {
    "blend5": PRED_BASE / f"{RESULT_PREFIX}_blend5_v1",
    "blend7": PRED_BASE / f"{RESULT_PREFIX}_blend7_v1",
}
METRIC_PATHS = {
    "blend5": ROOT / "bvh_output" / "full_validation" / "sync_fullval_blend5_metrics.json",
    "blend7": ROOT / "bvh_output" / "full_validation" / "sync_fullval_blend7_metrics.json",
}
STATS_ROOT = ROOT / "bvh_output" / "sync_v1_visual" / "stats"
OUTPUT_ROOT = ROOT / "bvh_output" / "final_boundary_review"
WINDOW_INDICES = (1392, 1447)
WINDOW_LENGTH = 34
OVERLAP = 24
STRIDE = WINDOW_LENGTH - OVERLAP
POSE_FPS = 15
AUDIO_FPS = 16000
CONTEXT_BEFORE_WINDOWS = 5
CONTEXT_AFTER_WINDOWS = 6
SOURCE_BY_CHAIN = {
    16: (
        ROOT
        / "data"
        / "BEAT"
        / "raw"
        / "beat_english_v0.2.1"
        / "beat_english_v0.2.1"
        / "2"
        / "2_scott_0_90_90.bvh"
    )
}


def numbered_path(root: pathlib.Path, kind: str, index: int, suffix: str) -> pathlib.Path:
    path = root / kind / f"{index:05d}{suffix}"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_windows(root: pathlib.Path, kind: str, start: int, end: int) -> list[np.ndarray]:
    return [
        np.load(numbered_path(root, kind, index, ".npy"))
        for index in range(start, end)
    ]


def stitch_windows(windows: list[np.ndarray]) -> tuple[np.ndarray, float]:
    if not windows:
        raise RuntimeError("No windows to stitch")
    joined = [windows[0]]
    max_overlap_rms = 0.0
    for previous, current in zip(windows, windows[1:]):
        difference = previous[-OVERLAP:] - current[:OVERLAP]
        overlap_rms = float(np.sqrt(np.mean(np.square(difference), dtype=np.float64)))
        max_overlap_rms = max(max_overlap_rms, overlap_rms)
        if overlap_rms != 0.0:
            raise RuntimeError(f"Non-zero gesture overlap RMS: {overlap_rms}")
        joined.append(current[-STRIDE:])
    return np.concatenate(joined, axis=0), max_overlap_rms


def load_audio(root: pathlib.Path, start: int, end: int) -> list[np.ndarray]:
    chunks = []
    for index in range(start, end):
        audio, sample_rate = sf.read(
            numbered_path(root, "audio", index, ".wav"), dtype="float32"
        )
        if sample_rate != AUDIO_FPS:
            raise RuntimeError(f"Unexpected audio rate {sample_rate} at window {index}")
        chunks.append(audio)
    return chunks


def stitch_audio(chunks: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    joined = [chunks[0]]
    steps = []
    exact_step = STRIDE * AUDIO_FPS / POSE_FPS
    for previous, current in zip(chunks, chunks[1:]):
        for step in {int(np.floor(exact_step)), int(np.ceil(exact_step))}:
            overlap = len(current) - step
            if overlap > 0 and np.allclose(
                previous[-overlap:], current[:overlap], rtol=0.0, atol=1e-7
            ):
                joined.append(current[-step:])
                steps.append(step)
                break
        else:
            raise RuntimeError("Audio windows are not consecutive")
    return np.concatenate(joined), steps


def chain_bounds(lengths: list[int], window_index: int) -> tuple[int, int, int]:
    start = 0
    for chain_index, length in enumerate(lengths):
        end = start + int(length)
        if start <= window_index < end:
            return chain_index, start, end
        start = end
    raise RuntimeError(f"Window {window_index} is outside the reported chains")


def event_for(report: dict, window_index: int) -> dict | None:
    events = report["metrics"]["arm_boundary"]["top_events"]
    return next(
        (event for event in events if event["output_window_index"] == window_index),
        None,
    )


def main() -> None:
    reports = {
        label: json.loads(path.read_text(encoding="utf-8"))
        for label, path in METRIC_PATHS.items()
    }
    chain_lengths = reports["blend5"]["chain_lengths_windows"]
    if reports["blend7"]["chain_lengths_windows"] != chain_lengths:
        raise RuntimeError("Blend5/blend7 chain definitions differ")

    mean = np.load(STATS_ROOT / "bvh_mean.npy")
    std = np.load(STATS_ROOT / "bvh_std.npy")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    cases = []

    for window_index in WINDOW_INDICES:
        chain_index, chain_start, chain_end = chain_bounds(chain_lengths, window_index)
        clip_start = max(chain_start, window_index - CONTEXT_BEFORE_WINDOWS)
        clip_end = min(chain_end, window_index + CONTEXT_AFTER_WINDOWS + 1)
        if not (clip_start < window_index < clip_end):
            raise RuntimeError(f"Insufficient context around window {window_index}")

        output_dir = OUTPUT_ROOT / f"window_{window_index:05d}"
        output_dir.mkdir(parents=True, exist_ok=True)
        overlap_report = {}
        export_report = {}
        source_bvh = SOURCE_BY_CHAIN.get(chain_index)
        if source_bvh is None:
            raise RuntimeError(f"No verified source BVH mapping for chain {chain_index}")
        if not source_bvh.exists():
            raise FileNotFoundError(source_bvh)
        source_start_frame = (clip_start - chain_start) * STRIDE
        sources = {"ground_truth": GT_ROOT, **PRED_ROOTS}
        for label, source_root in sources.items():
            stitched, max_overlap = stitch_windows(
                load_windows(source_root, "gesture", clip_start, clip_end)
            )
            euler, source_euler = write_sync_v1_bvh(
                output_dir / f"{label}.bvh",
                stitched,
                mean,
                std,
                source_bvh,
                source_start_frame,
                grounded_visualization=True,
            )
            overlap_report[label] = max_overlap
            export_report[label] = {
                "source_bvh": str(source_bvh),
                "source_start_frame_15fps": source_start_frame,
                "layout": "beat_sync_v1_141_channels_v1",
                "visualization_normalization": {
                    "root_translation": "fixed_to_source_start",
                    "hips_rotation": "fixed_to_source_start",
                    "unmodeled_channels": "fixed_to_source_start",
                    "model_output_smoothing": "none_added_by_exporter",
                },
            }
            if label == "ground_truth":
                roundtrip = rotation_error_degrees(source_euler, euler)
                export_report[label]["source_rotation_roundtrip_error_degrees"] = roundtrip
                if roundtrip["max"] > 1e-3:
                    raise RuntimeError(
                        "Saved GT does not round-trip to its raw source BVH: "
                        f"{roundtrip}"
                    )

        reference_audio = load_audio(PRED_ROOTS["blend5"], clip_start, clip_end)
        for label, source_root in {"ground_truth": GT_ROOT, "blend7": PRED_ROOTS["blend7"]}.items():
            candidate_audio = load_audio(source_root, clip_start, clip_end)
            if any(
                left.shape != right.shape or not np.array_equal(left, right)
                for left, right in zip(reference_audio, candidate_audio)
            ):
                raise RuntimeError(f"{label} audio differs around window {window_index}")
        audio, audio_steps = stitch_audio(reference_audio)
        sf.write(output_dir / "audio.wav", audio, AUDIO_FPS)

        boundary_frame = WINDOW_LENGTH + (window_index - clip_start - 1) * STRIDE
        case = {
            "output_window_index": window_index,
            "chain_index": chain_index,
            "chain_window_bounds": [chain_start, chain_end],
            "clip_window_bounds": [clip_start, clip_end],
            "window_count": clip_end - clip_start,
            "frame_count": WINDOW_LENGTH + (clip_end - clip_start - 1) * STRIDE,
            "duration_seconds": (
                WINDOW_LENGTH + (clip_end - clip_start - 1) * STRIDE
            ) / POSE_FPS,
            "boundary_frame_zero_based": boundary_frame,
            "boundary_time_seconds": boundary_frame / POSE_FPS,
            "events": {
                label: event_for(report, window_index)
                for label, report in reports.items()
            },
            "overlap_rms": overlap_report,
            "bvh_export": export_report,
            "audio_step_samples": sorted(set(audio_steps)),
            "output_dir": str(output_dir),
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(case, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        cases.append(case)

    summary = {
        "experiment": EXPERIMENT,
        "checkpoint": "pck_best.tar",
        "checkpoint_epoch": 499,
        "comparison": ["ground_truth", "blend5", "blend7"],
        "cases": cases,
    }
    (OUTPUT_ROOT / "review_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
