"""CPU-only teacher/rolling interaction audit of archived E094/E095 results.

No model call, validation-cache read, optimizer update, or new candidate score.
This describes already-known five source clips, not independent confirmation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E094 = BASE / "full_cache_lr_pair_v1/summary.json"
E095 = BASE / "late_lr_pair_v1/summary.json"
OUT = BASE / "history_mode_interaction_v1"
METRICS = (
    "arm_pose_rms_deg", "finger_pose_rms_deg", "arm_jerk_ratio",
    "boundary_arm_jerk_ratio", "arm_speed_ratio", "arm_excursion_ratio",
    "face_rmse",
)
STARTS = (0, 1000, 2000, 3000, 4000)
MODELS = ("e9", "control", "low_lr")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(model: dict, key: str) -> dict:
    teacher = float(model["teacher"]["global"][key])
    rolling = float(model["rolling"]["global"][key])
    pairs = []
    for left, right in zip(model["teacher"]["chains"], model["rolling"]["chains"]):
        assert left["start"] == right["start"]
        a = float(left["metrics"][key])
        b = float(right["metrics"][key])
        pairs.append({"start": left["start"], "teacher": a, "rolling": b,
                      "rolling_minus_teacher": b-a})
    assert tuple(x["start"] for x in pairs) == STARTS
    return {"teacher": teacher, "rolling": rolling,
            "rolling_minus_teacher": rolling-teacher,
            "rolling_over_teacher": rolling/teacher,
            "per_clip": pairs,
            "clips_rolling_greater": sum(x["rolling_minus_teacher"] > 0 for x in pairs),
            "clips_rolling_less": sum(x["rolling_minus_teacher"] < 0 for x in pairs)}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    a = json.loads(E094.read_text(encoding="utf-8"))
    b = json.loads(E095.read_text(encoding="utf-8"))
    assert a["scope"] == b["scope"]
    assert a["support"] == b["support"]
    assert set(MODELS) <= set(b["models"])
    # E095's common E9 parent was replayed from E094. Verify all saved summary
    # fields, not just the metrics later selected for description.
    compared = 0
    for mode in ("teacher", "rolling"):
        old = a["models"]["control"][mode]
        new = b["models"]["e9"][mode]
        assert old["global"] == new["global"]
        assert old["chains"] == new["chains"]
        compared += len(old["global"]) + sum(len(x["metrics"]) for x in old["chains"])
    rows = {key: {name: measure(b["models"][name], key) for name in MODELS}
            for key in METRICS}
    contrasts = {}
    for key, models in rows.items():
        control, low, e9 = models["control"], models["low_lr"], models["e9"]
        contrasts[key] = {
            "low_vs_control_teacher_percent": 100*(low["teacher"]/control["teacher"]-1),
            "low_vs_control_rolling_percent": 100*(low["rolling"]/control["rolling"]-1),
            "history_gap_change_low_minus_control":
                low["rolling_minus_teacher"]-control["rolling_minus_teacher"],
            "history_gap_change_low_minus_e9":
                low["rolling_minus_teacher"]-e9["rolling_minus_teacher"],
        }
    result = {
        "status": "ARCHIVED_PAIRED_MODES_ONLY",
        "source_sha256": {"E094_summary": digest(E094), "E095_summary": digest(E095)},
        "e9_parent_replay_summary_fields_equal": compared,
        "new_model_windows": 0, "optimizer_updates": 0,
        "sealed_candidates_opened": False,
        "source_clips": list(STARTS), "source_speakers": 4,
        "conditions": "Same model, audio, target and per-window seed within teacher vs rolling; first window is unconditional and identical. Teacher conditions on GT history in every later window and is oracle-only. Metrics include first window except boundary metrics.",
        "metrics": rows,
        "contrasts": contrasts,
        "limits": "Five repeatedly used validation development clips, only four speakers, one seed and 20 overlapping windows per clip. Differences between global RMS values and their differences-in-differences are descriptive, not additive error shares or causal source decomposition. Teacher-mode stitched cross-window jerk is excluded because its GT-prefix resets create artificial joins.",
    }
    destination = OUT / "summary.json"
    if destination.exists():
        assert json.loads(destination.read_text(encoding="utf-8")) == result
    else:
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "e9_replay_fields": compared,
                      "arm_pose": {k: rows["arm_pose_rms_deg"][k]["rolling_minus_teacher"] for k in MODELS},
                      "face": {k: rows["face_rmse"][k]["rolling_minus_teacher"] for k in MODELS},
                      "arm_jerk": {k: rows["arm_jerk_ratio"][k]["rolling_minus_teacher"] for k in MODELS}}), flush=True)


if __name__ == "__main__":
    main()
