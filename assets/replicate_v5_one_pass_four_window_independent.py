"""E-077: independent train-chain rerun of the frozen E-072 zero-update probe."""

import hashlib
import json
from pathlib import Path

import replicate_v5_one_pass_four_window_lowband as previous


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
ORIGINAL_RESULT = BASE / "one_pass_four_window_lowband_replication.json"
OUT = BASE / "one_pass_four_window_lowband_independent.json"
CHAINS = (8000, 20000)
SEEDS = (8191, 16381)
TIMES = (0.02, 0.22, 0.80)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    prior = json.loads(ORIGINAL_RESULT.read_text(encoding="utf-8"))
    assert prior["status"] == "REPLICATED_LOW_T_WEAKNESS_ONLY"
    assert prior["script_sha256"] == digest(previous.__file__)
    assert prior["optimizer_step_called"] is False
    assert prior["validation_rows_read"] == 0
    assert set(CHAINS).isdisjoint(prior["chains"])
    assert set(SEEDS).isdisjoint(prior["seeds"])
    assert tuple(prior["times"]) == TIMES
    previous.OUT = OUT
    previous.CHAINS = CHAINS
    previous.SEEDS = SEEDS
    previous.TIMES = TIMES
    previous.main()
    result = json.loads(OUT.read_text(encoding="utf-8"))
    assert result["script_sha256"] == digest(previous.__file__)
    assert result["chains"] == list(CHAINS)
    assert result["seeds"] == list(SEEDS)
    assert result["times"] == list(TIMES)
    result["independent_wrapper_sha256"] = digest(__file__)
    result["original_e072_json_sha256"] = digest(ORIGINAL_RESULT)
    result["independence_scope"] = (
        "New train window indices and random seeds versus E-071/072/073; "
        "not a held-out recording, speaker or validation split.")
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
