"""CPU-only timeline audit of archived E095 teacher/rolling error curves.

Descriptive known-chain reuse. No cache, model, optimizer, or holdout access.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
SOURCE = BASE / "late_lr_pair_v1"
OUT = BASE / "history_gap_timeline_v1/summary.json"
MODELS = ("e9", "control", "low_lr")
METRICS = ("arm_pose_rms_deg", "finger_pose_rms_deg", "face_rmse")
PHASES = {"second_window": (1,), "early_conditioned": tuple(range(1, 5)),
          "middle_conditioned": tuple(range(5, 10)),
          "late_conditioned": tuple(range(10, 20))}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms(values: list[list[float]], indices: tuple[int, ...], chain: int | None = None) -> float:
    selected = (values[chain],) if chain is not None else values
    return math.sqrt(sum(row[i] ** 2 for row in selected for i in indices)
                     / (len(selected) * len(indices)))


def main() -> None:
    drift_path = SOURCE / "drift_description.json"
    summary_path = SOURCE / "summary.json"
    report_path = SOURCE / "report.json"
    drift = json.loads(drift_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert drift["extra_training_or_sampling"] == 0
    assert tuple(drift["models"]) == MODELS
    # Verify archived curves still refer to the exact saved inference arrays.
    for name in MODELS:
        for mode in ("teacher", "rolling"):
            saved = SOURCE / f"{name}_{mode}.npy"
            digest = sha(saved)
            assert digest == drift["input_output_hashes"][name][mode]
            assert digest == report["evaluation"][name]["outputs"][mode]
        teacher_array = np.load(SOURCE / f"{name}_teacher.npy", mmap_mode="r", allow_pickle=False)
        rolling_array = np.load(SOURCE / f"{name}_rolling.npy", mmap_mode="r", allow_pickle=False)
        assert teacher_array.shape == rolling_array.shape == (5, 20, 34, 192)
        assert np.array_equal(teacher_array[:, 0], rolling_array[:, 0])
    result = {
        "status": "ARCHIVED_KNOWN5_TIMELINE_ONLY",
        "source_sha256": {"drift_description": sha(drift_path),
                          "E095_summary": sha(summary_path), "E095_report": sha(report_path)},
        "saved_output_hashes_checked": 6,
        "new_model_windows": 0, "optimizer_updates": 0,
        "sealed_candidates_opened": False,
        "window_indices": {key: list(value) for key, value in PHASES.items()},
        "first_unconditional_window": 0,
        "models": {},
        "limits": "Retrospective differences of pooled RMS on five repeatedly used validation development clips (four speakers), one random stream, overlapping windows. First window is identical between modes but already has nonzero error. Early/late differences do not identify a feedback gain, independent sample count, or causal error share.",
    }
    for name in MODELS:
        result["models"][name] = {}
        for metric in METRICS:
            teacher = drift["models"][name]["teacher"][metric]
            rolling = drift["models"][name]["rolling"][metric]
            t = teacher["chain_window_rms"]
            r = rolling["chain_window_rms"]
            assert len(t) == len(r) == 5
            assert all(len(row) == 20 for row in t + r)
            assert all(t[c][0] == r[c][0] for c in range(5))
            for mode, values in (("teacher", t), ("rolling", r)):
                global_rms = rms(values, tuple(range(20)))
                assert math.isclose(global_rms,
                                    drift["models"][name][mode][metric]["global_rms"],
                                    rel_tol=1e-10, abs_tol=1e-10)
                assert math.isclose(global_rms,
                                    summary["models"][name][mode]["global"][metric],
                                    rel_tol=1e-10, abs_tol=1e-10)
                for i in range(20):
                    assert math.isclose(rms(values, (i,)),
                                        drift["models"][name][mode][metric]["window_rms"][i],
                                        rel_tol=1e-10, abs_tol=1e-10)
            phases = {}
            for label, indices in PHASES.items():
                a, b = rms(t, indices), rms(r, indices)
                clip_gaps = [rms(r, indices, c) - rms(t, indices, c) for c in range(5)]
                phases[label] = {"teacher": a, "rolling": b,
                                 "rolling_minus_teacher": b - a,
                                 "per_clip_gap": clip_gaps,
                                 "clips_positive_gap": sum(x > 0 for x in clip_gaps)}
            early = phases["early_conditioned"]["per_clip_gap"]
            late = phases["late_conditioned"]["per_clip_gap"]
            result["models"][name][metric] = {
                "first_window_teacher_equals_rolling": True,
                "first_window_rms": rms(t, (0,)),
                "phases": phases,
                "clips_late_gap_greater_than_early": sum(y > x for x, y in zip(early, late)),
                "conditioned_windows_rolling_rms_greater_by_clip":
                    [sum(r[c][i] > t[c][i] for i in range(1, 20)) for c in range(5)],
            }
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        assert json.loads(OUT.read_text(encoding="utf-8")) == result
    else:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "output_hashes_checked": 6,
                      "arm_second_window_positive_clips":
                          {name: result["models"][name]["arm_pose_rms_deg"]["phases"]["second_window"]["clips_positive_gap"] for name in MODELS},
                      "arm_late_gap_greater_than_early_clips":
                          {name: result["models"][name]["arm_pose_rms_deg"]["clips_late_gap_greater_than_early"] for name in MODELS}}), flush=True)


if __name__ == "__main__":
    main()
