"""Read-only arithmetic gate for repeated four-window RK4/50 graph work."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
GATE50 = BASE / "four_window_dual_modal_50_step_gate.json"
GATE32 = BASE / "four_window_dual_modal_32_step_gate.json"
UNITS = BASE / "multiwindow_training_unit_audit_v1.json"
OUT = BASE / "four_window_training_cost_audit.json"
TRAIN_ROWS_VERIFIED_IN_GATE_SCRIPT = 38468


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    fifty = json.loads(GATE50.read_text(encoding="utf-8"))
    thirty_two = json.loads(GATE32.read_text(encoding="utf-8"))
    units = json.loads(UNITS.read_text(encoding="utf-8"))
    assert fifty["status"] == "PASS_BOUNDED_FOUR_WINDOW_RK4_50_DUAL_MODAL_GRAPH"
    assert thirty_two["status"] == "PASS_BOUNDED_FOUR_WINDOW_RK4_BUDGET_DUAL_MODAL_GRAPH"
    assert units["status"] == "READ_ONLY_TRAIN_MULTIWINDOW_UNIT_DATA_AUDIT"
    assert fifty["checkpoint_sha256"] == thirty_two["checkpoint_sha256"]
    assert fifty["axis_angle_stats_id"] == units["stats_id"]
    assert fifty["optimizer_step_called"] is False and fifty["weights_unchanged"] is True
    assert fifty["validation_rows_read"] == 0
    assert fifty["rk4_steps_per_window"] == 50 and thirty_two["rk4_steps_per_window"] == 32
    assert units["unit_count"] == 40 and units["windows_per_chain"] == 20
    fifty_graph = fifty["graph_forward_seconds"] + fifty["graph_gradient_seconds"]
    thirty_two_graph = thirty_two["graph_forward_seconds"] + thirty_two["graph_gradient_seconds"]
    if not 0 < thirty_two_graph < fifty_graph:
        raise AssertionError("Unexpected graph timing order")
    audited_units = units["unit_count"]
    conditional_units = TRAIN_ROWS_VERIFIED_IN_GATE_SCRIPT // 4
    scenarios = {
        "one_unit": 1,
        "audited_40_units_one_pass": audited_units,
        "audited_40_units_five_passes": 5 * audited_units,
        "64_updates": 64,
        "hypothetical_all_rows_packed_one_pass": conditional_units,
        "hypothetical_all_rows_packed_five_passes": 5 * conditional_units,
    }
    scenario_hours = {key: {
        "unit_count": count,
        "50_step_graph_hours": count * fifty_graph / 3600,
        "32_step_graph_hours_not_fidelity_approved": count * thirty_two_graph / 3600,
    } for key, count in scenarios.items()}
    eight_hour_gate_failed = scenario_hours["audited_40_units_five_passes"]["50_step_graph_hours"] > 8
    result = {
        "status": ("STOP_FULL_FREQUENCY_5EPOCH_COST_GATE" if eight_hour_gate_failed
                   else "PASS_TO_FURTHER_LOSS_AUDIT_ONLY"),
        "script_sha256": sha256(Path(__file__)),
        "input_sha256": {path.name: sha256(path) for path in (GATE50, GATE32, UNITS)},
        "checkpoint_sha256": fifty["checkpoint_sha256"],
        "zero_update_only": True,
        "validation_rows_read": 0,
        "audited_contiguous_unit_count": audited_units,
        "train_rows_verified_in_50_step_probe_source": TRAIN_ROWS_VERIFIED_IN_GATE_SCRIPT,
        "hypothetical_all_rows_packed_units_not_contiguity_audited": conditional_units,
        "50_step_graph_forward_seconds": fifty["graph_forward_seconds"],
        "50_step_graph_gradient_seconds": fifty["graph_gradient_seconds"],
        "50_step_graph_total_seconds": fifty_graph,
        "32_step_graph_total_seconds_not_fidelity_approved": thirty_two_graph,
        "graph_time_ratio_50_over_32": fifty_graph / thirty_two_graph,
        "scenarios": scenario_hours,
        "full_frequency_five_pass_cost_gate_hours": 8,
        "full_frequency_five_pass_cost_gate_failed": eight_hour_gate_failed,
        "limitations": [
            "Same-GPU serial optimistic projections, not measured training epochs.",
            "Exclude primary FM loss, data loading, optimizer step, checkpointing and validation.",
            "Only 40 four-window train units have audited continuity; 9617 is hypothetical row packing.",
            "32-step cost does not establish output, gradient-direction or quality fidelity to 50 steps.",
            "No candidate weights, optimizer step, validation data or training run.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
