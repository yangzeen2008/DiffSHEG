"""Read-only, post-hoc comparison of archived E-094/E-095 development outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
FIRST = BASE / "full_cache_lr_pair_v1/summary.json"
SECOND = BASE / "late_lr_pair_v1/summary.json"
OUT = BASE / "training_candidate_pareto_v1/summary.json"
METRICS = {
    "arm_jerk_ratio": "lower",
    "arm_pose_rms_deg": "lower",
    "finger_pose_rms_deg": "lower",
    "face_rmse": "lower",
    "mouth_jaw_rmse": "lower",
    "arm_speed_ratio": "near_one",
    "arm_excursion_ratio": "near_one",
}


def transformed(metric: str, value: float) -> float:
    return abs(value - 1) if METRICS[metric] == "near_one" else value


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a: dict, b: dict) -> dict:
    return {
        metric: {
            "a_better_clips": sum(
                transformed(metric, x["metrics"][metric]) < transformed(metric, y["metrics"][metric])
                for x, y in zip(a["chains"], b["chains"])
            ),
            "b_better_clips": sum(
                transformed(metric, x["metrics"][metric]) > transformed(metric, y["metrics"][metric])
                for x, y in zip(a["chains"], b["chains"])
            ),
            "a_global": a["global"][metric],
            "b_global": b["global"][metric],
        }
        for metric in METRICS
    }


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Preserve existing audit: {OUT}")
    first = json.loads(FIRST.read_text(encoding="utf-8"))
    second = json.loads(SECOND.read_text(encoding="utf-8"))
    for key in ("scope", "aggregation", "support"):
        if first[key] != second[key]:
            raise ValueError(f"Mismatch in {key}")

    e9_a = first["models"]["control"]["rolling"]
    e9_b = second["models"]["e9"]["rolling"]
    if e9_a != e9_b:
        raise ValueError("E9 replay differs between the archived comparisons")

    models = {
        "e4": first["models"]["e4"]["rolling"],
        "e9": e9_a,
        "e14_original_lr": second["models"]["control"]["rolling"],
        "e14_lower_lr": second["models"]["low_lr"]["rolling"],
    }
    starts = [0, 1000, 2000, 3000, 4000]
    if any([row["start"] for row in model["chains"]] != starts for model in models.values()):
        raise ValueError("The models do not share the five source-chain identifiers")

    global_scores = {
        name: {metric: transformed(metric, model["global"][metric]) for metric in METRICS}
        for name, model in models.items()
    }
    global_dominance = {
        name: [
            other for other, other_scores in global_scores.items()
            if other != name
            and all(other_scores[k] <= scores[k] for k in METRICS)
            and any(other_scores[k] < scores[k] for k in METRICS)
        ]
        for name, scores in global_scores.items()
    }
    result = {
        "type": "post-hoc descriptive audit, not an admission gate",
        "source_sha256": {str(p.relative_to(ROOT)).replace('\\', '/'): digest(p) for p in (FIRST, SECOND)},
        "scope": first["scope"],
        "source_chain_starts": starts,
        "metric_directions": METRICS,
        "e9_replay_exact": True,
        "e14_lower_lr_vs_e14_original_lr": compare(models["e14_lower_lr"], models["e14_original_lr"]),
        "e14_lower_lr_vs_e9": compare(models["e14_lower_lr"], models["e9"]),
        "global_dominated_by": global_dominance,
        "limits": "Five repeatedly used development clips; overlapping windows, one sampling stream, no independent confirmation. Pareto and clip counts are descriptive, not naturalness or statistical claims.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=False)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "e9_replay_exact": True,
                      "low_vs_control": {k: v["a_better_clips"] for k, v in result["e14_lower_lr_vs_e14_original_lr"].items()},
                      "dominated_by": global_dominance}, ensure_ascii=False))


if __name__ == "__main__":
    main()
