"""Read-only aggregation of R-020 fixed-time gradients; no model is loaded."""

import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/commit_lookahead_gradient_replication"
OUT = BASE / "fm_temporal_gradient_priority.json"
LAYERS = ("input_embedding", "early_self_attention", "late_self_attention")
TERMS = ("gesture_temporal", "x0_reconstruction", "arm_topk")


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    summary = json.loads((BASE / "summary_v2.json").read_text(encoding="utf-8"))
    assert summary["status"] == "COMPLETE_NO_UPDATE"
    assert tuple(map(tuple, summary["pairs"])) == ((11000, 18000), (29000, 36000))
    assert tuple(summary["times"]) == (0.02, 0.22, 0.8)
    assert len(summary["rows"]) == 6
    rows = []
    hashes = set()
    for item in summary["rows"]:
        source = json.loads((BASE / item["file"]).read_text(encoding="utf-8"))
        assert source["indices"] == list(item["indices"])
        assert all(abs(t - item["t"]) < 1e-6 for t in source["flow_matching_times"])
        assert source["model_state_restored_exactly"] and source["checkpoint_unchanged"]
        assert not source["optimizer_instantiated"] and not source["optimizer_step_called"]
        assert tuple(source["shared_parameter_layers"]) == LAYERS
        hashes.add(source["checkpoint_sha256"])
        for layer in LAYERS:
            rows.append({"batch": item["batch"], "t": item["t"], "layer": layer,
                         **{term: source["gradient_metrics"][term][layer]["l2_ratio_to_main_fm"]
                            for term in TERMS}})
    assert len(hashes) == 1 and len(rows) == 18
    aggregate = {}
    for t in summary["times"]:
        subset = [row for row in rows if row["t"] == t]
        assert len(subset) == 6
        aggregate[str(t)] = {
            term: {"min": min(row[term] for row in subset),
                   "median": statistics.median(row[term] for row in subset),
                   "max": max(row[term] for row in subset)}
            for term in TERMS}
    result = {
        "status": "READ_ONLY_SECONDARY_ANALYSIS_OF_E042",
        "source": "commit_lookahead_gradient_replication/summary_v2.json",
        "checkpoint_sha256": next(iter(hashes)),
        "scope": "two train batches by three fixed t by three selected shared gesture matrices",
        "gradient_ratio_definition": "L2 norm of each selected objective gradient / L2 norm of main FM objective gradient in same parameter matrix",
        "rows": rows, "by_time": aggregate,
        "limitations": [
            "Exploratory secondary analysis of preregistered E-042 outputs, not a new preregistered causal test.",
            "Selected matrices, not complete optimizer gradient or final update direction.",
            "Low-t auxiliary gradient suppression alone does not prove generated jitter cause; E-030 compensation short screen failed its quality gate.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["by_time"], indent=2), flush=True)


if __name__ == "__main__":
    main()
