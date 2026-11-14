"""Pre-registered, no-update R-020 replication of the R-019 gradient split."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

import audit_v5_commit_lookahead_gradients as audit


PAIRS = ((11000, 18000), (29000, 36000))
TIMES = (0.02, 0.22, 0.80)
BASE = audit.BASE / "commit_lookahead_gradient_replication"
PROTOCOL = BASE / "protocol.json"
SUMMARY = BASE / "summary.json"


def evaluate(pair_id, indices, fixed_time):
    target = BASE / f"batch{pair_id}_t{fixed_time:.2f}.json"
    if target.exists():
        raise FileExistsError(f"Preserve existing evidence: {target}")
    original_rand = torch.rand
    draws = []

    def fixed_rand(*args, **kwargs):
        if args == (len(indices),) and kwargs == {"device": torch.device("cuda:0")}:
            draws.append(True)
            return torch.full((len(indices),), fixed_time, device=kwargs["device"])
        return original_rand(*args, **kwargs)

    audit.INDICES = indices
    audit.OUT = target
    with patch("models.flow_matching.torch.rand", side_effect=fixed_rand):
        audit.main()
    assert len(draws) == 1
    report = json.loads(target.read_text(encoding="utf-8"))
    assert all(abs(t - fixed_time) < 1e-6 for t in report["flow_matching_times"])
    assert report["indices"] == list(indices)
    assert report["model_state_restored_exactly"] and report["checkpoint_unchanged"]
    assert not report["optimizer_instantiated"] and not report["optimizer_step_called"]
    return report


def main():
    if BASE.exists():
        raise FileExistsError(f"Preserve existing evidence: {BASE}")
    BASE.mkdir(parents=True)
    PROTOCOL.write_text(json.dumps({
        "status": "PRE_REGISTERED_NO_UPDATE_REPLICATION",
        "record": "paper-workbench/records/2026-09-25-v5-commit-lookahead-gradient-replication.md",
        "pairs": PAIRS, "times": TIMES,
        "audit_source_sha256": hashlib.sha256(Path(audit.__file__).read_bytes()).hexdigest(),
        "wrapper_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "criterion": "same group and t: both batches >=2/3 layers cosine <= -0.05 and lookahead/commit norm >=0.1",
    }, indent=2), encoding="utf-8")
    rows = []
    for pair_id, indices in enumerate(PAIRS):
        for fixed_time in TIMES:
            report = evaluate(pair_id, indices, fixed_time)
            rows.append({"batch": pair_id, "indices": indices, "t": fixed_time,
                         "file": f"batch{pair_id}_t{fixed_time:.2f}.json",
                         "comparisons": report["commit_lookahead_comparisons"],
                         "weighted_temporal_loss": sum(report["split_weighted_totals"].values())})
    SUMMARY.write_text(json.dumps({
        "status": "COMPLETE_NO_UPDATE", "pairs": PAIRS, "times": TIMES,
        "rows": rows, "optimizer_step_called": False,
    }, indent=2), encoding="utf-8")
    print(f"Completed {len(rows)} fixed cells: {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
