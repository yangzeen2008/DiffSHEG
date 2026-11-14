"""R-020 replication with time override scoped to FM training_losses only.

The first wrapper's module-wide torch.rand patch also intercepted prefix
conditioning. Keep its first output as superseded evidence; rerun all cells.
"""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

import audit_v5_commit_lookahead_gradients as audit
from replicate_v5_commit_lookahead_gradients import PAIRS, TIMES, BASE


AMENDMENT = BASE / "protocol_amendment_v2.json"
SUMMARY = BASE / "summary_v2.json"


def evaluate(pair_id, indices, fixed_time):
    target = BASE / f"batch{pair_id}_t{fixed_time:.2f}_v2.json"
    if target.exists():
        raise FileExistsError(f"Preserve existing evidence: {target}")
    original_rand = torch.rand
    original_training_losses = audit.FlowMatching.training_losses
    draws = []

    def fixed_rand(*args, **kwargs):
        if args == (len(indices),) and kwargs == {"device": torch.device("cuda:0")}:
            draws.append(True)
            return torch.full((len(indices),), fixed_time, device=kwargs["device"])
        return original_rand(*args, **kwargs)

    def fixed_time_training_losses(self, *args, **kwargs):
        with patch("models.flow_matching.torch.rand", side_effect=fixed_rand):
            return original_training_losses(self, *args, **kwargs)

    audit.INDICES = indices
    audit.OUT = target
    with patch.object(audit.FlowMatching, "training_losses", fixed_time_training_losses):
        audit.main()
    assert len(draws) == 1, f"Expected only one FM time draw, saw {len(draws)}"
    report = json.loads(target.read_text(encoding="utf-8"))
    assert all(abs(t - fixed_time) < 1e-6 for t in report["flow_matching_times"])
    assert report["indices"] == list(indices)
    assert report["model_state_restored_exactly"] and report["checkpoint_unchanged"]
    assert not report["optimizer_instantiated"] and not report["optimizer_step_called"]
    return report


def main():
    if not (BASE / "protocol.json").exists() or SUMMARY.exists() or AMENDMENT.exists():
        raise RuntimeError("Expected preserved original protocol, but no v2 outputs")
    AMENDMENT.write_text(json.dumps({
        "status": "SCOPE_FIX_BEFORE_REPLICATION",
        "superseded": "batch0_t0.02.json",
        "reason": "v1 torch.rand patch also intercepted prefix-conditioning random draw",
        "pairs_unchanged": PAIRS, "times_unchanged": TIMES,
        "criterion_unchanged": "same group and t: both batches >=2/3 layers cosine <= -0.05 and lookahead/commit norm >=0.1",
        "audit_source_sha256": hashlib.sha256(Path(audit.__file__).read_bytes()).hexdigest(),
        "wrapper_v2_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2), encoding="utf-8")
    rows = []
    for pair_id, indices in enumerate(PAIRS):
        for fixed_time in TIMES:
            report = evaluate(pair_id, indices, fixed_time)
            rows.append({"batch": pair_id, "indices": indices, "t": fixed_time,
                         "file": f"batch{pair_id}_t{fixed_time:.2f}_v2.json",
                         "comparisons": report["commit_lookahead_comparisons"],
                         "weighted_temporal_loss": sum(report["split_weighted_totals"].values())})
    SUMMARY.write_text(json.dumps({
        "status": "COMPLETE_NO_UPDATE", "pairs": PAIRS, "times": TIMES,
        "rows": rows, "optimizer_step_called": False,
    }, indent=2), encoding="utf-8")
    print(f"Completed {len(rows)} fixed cells: {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
