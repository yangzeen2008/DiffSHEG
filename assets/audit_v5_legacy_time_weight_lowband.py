"""E-078: arithmetic screen of the previously tested bounded time weight."""

import hashlib
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
SOURCES = {
    "e072": BASE / "one_pass_four_window_lowband_replication.json",
    "e077": BASE / "one_pass_four_window_lowband_independent.json",
}
E072_SCRIPT = ROOT / "assets/replicate_v5_one_pass_four_window_lowband.py"
E077_WRAPPER = ROOT / "assets/replicate_v5_one_pass_four_window_independent.py"
OUT = BASE / "legacy_time_weight_lowband_screen.json"
TIMES = (0.02, 0.22, 0.80)
GROUPS = {"gesture": "encoder_ges", "expression": "encoder_exp"}
LOW_SCREEN = 0.0001


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weight(t):
    return (0.5 / max(t, 0.1)) ** 2


def check_source(label, data):
    assert data["status"] == "REPLICATED_LOW_T_WEAKNESS_ONLY"
    assert data["script_sha256"] == digest(E072_SCRIPT)
    if label == "e077":
        assert data["independent_wrapper_sha256"] == digest(E077_WRAPPER)
        assert data["original_e072_json_sha256"] == digest(SOURCES["e072"])
        assert data["chains"] == [8000, 20000]
        assert data["seeds"] == [8191, 16381]
    else:
        assert data["chains"] == [5000, 15000]
        assert data["seeds"] == [1207, 3059]
    assert data["times"] == list(TIMES)
    assert data["optimizer_step_called"] is False
    assert data["validation_rows_read"] == 0
    assert data["weights_and_buffers_unchanged"] is True
    assert data["checkpoint_unchanged"] is True
    assert data["optimizer_state_step_before_after"] == [755, [755]]
    assert len(data["cases"]) == 4
    assert all(len(case["rows"]) == 3 for case in data["cases"])
    assert all(tuple(row["t"] for row in case["rows"]) == TIMES
               for case in data["cases"])


def group_ratio(row, group):
    report = row["gradient_comparison"][group]
    main = float(report["main_norm"])
    aux = float(report["aux_norm_unweighted"])
    ratio = float(report["aux_to_main_norm_ratio_unweighted"])
    assert all(math.isfinite(value) and value > 0 for value in (main, aux, ratio))
    assert math.isclose(ratio, aux / main, rel_tol=1e-10)
    return ratio


def summarize(data):
    output = {}
    for name, group in GROUPS.items():
        per_time = {}
        for time_index, t in enumerate(TIMES):
            unweighted = [group_ratio(case["rows"][time_index], group)
                          for case in data["cases"]]
            weighted = [weight(t) * value for value in unweighted]
            per_time[str(t)] = {
                "legacy_weight": weight(t),
                "unweighted_min": min(unweighted),
                "unweighted_max": max(unweighted),
                "weighted_min": min(weighted),
                "weighted_max": max(weighted),
            }
        paired_high_low = []
        for case in data["cases"]:
            low = group_ratio(case["rows"][0], group) * weight(TIMES[0])
            high = group_ratio(case["rows"][2], group) * weight(TIMES[2])
            paired_high_low.append(high / low)
        output[name] = {
            "parameter_group": group,
            "times": per_time,
            "paired_weighted_high_low_min": min(paired_high_low),
            "paired_weighted_high_low_max": max(paired_high_low),
        }
    return output


def self_test():
    assert weight(0.02) == 25.0
    assert weight(0.80) == 0.390625
    sample = {"gradient_comparison": {"encoder_ges": {
        "main_norm": 2.0, "aux_norm_unweighted": 0.2,
        "aux_to_main_norm_ratio_unweighted": 0.1}}}
    assert group_ratio(sample, "encoder_ges") * weight(0.02) == 2.5
    print("synthetic legacy-weight arithmetic passed")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    assert len(sys.argv) == 1
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    source_data = {name: json.loads(path.read_text(encoding="utf-8"))
                   for name, path in SOURCES.items()}
    for name, data in source_data.items():
        check_source(name, data)
    reports = {name: summarize(data) for name, data in source_data.items()}
    max_low = {
        modality: max(reports[source][modality]["times"][str(TIMES[0])]["weighted_max"]
                      for source in SOURCES)
        for modality in GROUPS
    }
    output = {
        "status": "LEGACY_BOUNDED_TIME_WEIGHT_BELOW_SCREEN_ONLY",
        "script_sha256": digest(__file__),
        "source_json_sha256": {name: digest(path) for name, path in SOURCES.items()},
        "weight_formula": "(0.5 / max(t, 0.1)) ** 2",
        "low_t_screen_relative_to_same_encoder_main": LOW_SCREEN,
        "reports": reports,
        "maximum_low_t_weighted_candidate_to_main": max_low,
        "all_modalities_below_screen": all(value < LOW_SCREEN for value in max_low.values()),
        "limitations": [
            "Only arithmetic rescaling of frozen gradient norms at fixed t; no new forward/backward.",
            "Combined low-band auxiliary grouped by encoder, not separately differentiated modalities.",
            "Prior E-030 trained a different temporal objective; its visual outcome is not transferable.",
            "No model, checkpoint, cache, validation, optimizer or video is read here.",
        ],
    }
    OUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"status": output["status"],
                      "maximum_low_t_weighted_candidate_to_main": max_low,
                      "all_modalities_below_screen": output["all_modalities_below_screen"]},
                     indent=2))


if __name__ == "__main__":
    main()
