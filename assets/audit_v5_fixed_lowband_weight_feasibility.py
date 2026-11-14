"""E-076: read-only fixed-coefficient feasibility arithmetic on E-073 evidence."""

import hashlib
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
SOURCE = BASE / "lowband_vs_formal_temporal_same_forward.json"
SOURCE_SCRIPT = ROOT / "assets/audit_v5_lowband_against_formal_temporal.py"
OUT = BASE / "fixed_lowband_weight_feasibility.json"
TIMES = (0.02, 0.22, 0.80)
CAP_MAIN = 0.01
CAP_FORMAL = 0.05
LOW_MAIN_SCREEN = 0.0001
MODALITIES = {
    "gesture": ("encoder_ges", "candidate_gesture_lowband_unweighted",
                "candidate_vs_formal_gesture"),
    "expression": ("encoder_exp", "candidate_expression_lowband_unweighted",
                   "candidate_vs_formal_expression"),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ratio(row, comparison, group):
    report = row["gradient_comparisons"][comparison][group]
    main = float(report["main_norm"])
    aux = float(report["aux_norm_unweighted"])
    value = float(report["aux_to_main_norm_ratio_unweighted"])
    assert all(math.isfinite(number) and number > 0 for number in (main, aux, value))
    assert math.isclose(value, aux / main, rel_tol=1e-10, abs_tol=0)
    return value


def analyze(rows):
    result = {}
    for modality, (group, vs_main, vs_formal) in MODALITIES.items():
        by_time = {}
        for t in TIMES:
            selected = [row for row in rows if float(row["t"]) == t]
            assert len(selected) == 4
            main_values = [ratio(row, vs_main, group) for row in selected]
            formal_values = [ratio(row, vs_formal, group) for row in selected]
            by_time[str(t)] = {
                "candidate_to_main_encoder_min": min(main_values),
                "candidate_to_main_encoder_max": max(main_values),
                "candidate_to_formal_encoder_min": min(formal_values),
                "candidate_to_formal_encoder_max": max(formal_values),
            }
        low = by_time[str(TIMES[0])]
        high = by_time[str(TIMES[-1])]
        lambda_main_cap = CAP_MAIN / high["candidate_to_main_encoder_max"]
        lambda_formal_cap = CAP_FORMAL / high["candidate_to_formal_encoder_max"]
        lambda_upper = min(lambda_main_cap, lambda_formal_cap)
        low_main = lambda_upper * low["candidate_to_main_encoder_min"]
        low_formal = lambda_upper * low["candidate_to_formal_encoder_min"]
        result[modality] = {
            "parameter_group": group,
            "times": by_time,
            "high_to_low_main_ratio_extreme": (
                high["candidate_to_main_encoder_max"] /
                low["candidate_to_main_encoder_min"]),
            "lambda_upper_from_main_cap": lambda_main_cap,
            "lambda_upper_from_formal_cap": lambda_formal_cap,
            "lambda_upper_under_both_caps": lambda_upper,
            "low_t_min_candidate_to_main_at_upper": low_main,
            "low_t_min_candidate_to_formal_at_upper": low_formal,
            "low_t_below_0_01pct_main_screen": low_main < LOW_MAIN_SCREEN,
        }
    return result


def self_test():
    row = {"t": TIMES[0], "gradient_comparisons": {}}
    for group, vs_main, vs_formal in MODALITIES.values():
        row["gradient_comparisons"][vs_main] = {
            group: {"main_norm": 10.0, "aux_norm_unweighted": 0.1,
                    "aux_to_main_norm_ratio_unweighted": 0.01}}
        row["gradient_comparisons"][vs_formal] = {
            group: {"main_norm": 2.0, "aux_norm_unweighted": 0.1,
                    "aux_to_main_norm_ratio_unweighted": 0.05}}
    rows = []
    for t in TIMES:
        for _ in range(4):
            rows.append({**row, "t": t})
    checked = analyze(rows)
    assert checked["gesture"]["lambda_upper_under_both_caps"] == 1.0
    assert checked["expression"]["low_t_min_candidate_to_main_at_upper"] == 0.01
    print("synthetic feasibility arithmetic passed")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    assert len(sys.argv) == 1
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    assert source["status"] == "SAME_FORWARD_FORMAL_REFERENCE_ONLY"
    assert source["script_sha256"] == digest(SOURCE_SCRIPT)
    assert source["chains"] == [5000, 15000]
    assert source["seeds"] == [1207, 3059]
    assert source["times"] == list(TIMES)
    assert source["optimizer_step_called"] is False
    assert source["validation_rows_read"] == 0
    assert source["weights_and_buffers_unchanged"] is True
    assert source["checkpoint_unchanged"] is True
    assert source["optimizer_state_step_before_after"] == [755, [755]]
    assert len(source["cases"]) == 4
    assert all(len(case["rows"]) == 3 for case in source["cases"])
    rows = [row for case in source["cases"] for row in case["rows"]]
    assert sorted(float(row["t"]) for row in rows) == sorted(TIMES * 4)
    result = {
        "status": "DESCRIPTIVE_FIXED_SCALAR_BUDGET_ONLY",
        "script_sha256": digest(__file__),
        "source_json_sha256": digest(SOURCE),
        "source_script_sha256": source["script_sha256"],
        "checkpoint_sha256_from_source_only": source["checkpoint_sha256"],
        "sample_count": len(rows),
        "diagnostic_caps": {
            "high_t_candidate_to_same_encoder_main": CAP_MAIN,
            "high_t_candidate_to_same_encoder_formal": CAP_FORMAL,
            "low_t_main_screen": LOW_MAIN_SCREEN,
        },
        "modality": analyze(rows),
        "limitations": [
            "All ratios are L2 norms, not signed gradient directions or loss efficacy.",
            "Four pre-used train chain/seed cases; no independent data or closed-loop output.",
            "Caps are diagnostic stress assumptions, not approved coefficients or training gates.",
            "No model, checkpoint, cache, validation or optimizer is read or executed here.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "modality": {name: {
                          "lambda_upper": item["lambda_upper_under_both_caps"],
                          "low_t_min_to_main": item["low_t_min_candidate_to_main_at_upper"]}
                          for name, item in result["modality"].items()}}, indent=2))


if __name__ == "__main__":
    main()
