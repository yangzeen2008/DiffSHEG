"""Select outcome-blind validation chains for the next gesture-jitter screen.

This script only reads the bound motion cache and existing experiment protocols.
It does not load a model or score candidate outputs.
"""

import json
from pathlib import Path

import lmdb

from analyze_v5_physical_motion_spectrum import consecutive, load_row


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
CACHE = "beat_4english_15_141_sync_v3_principal_v4"
ANCHORS = (250, 1250, 2250, 3250)
SEARCH_WIDTH = 51
CHAIN_LENGTH = 20


def overlaps(start, previous):
    return any(start < old + CHAIN_LENGTH and old < start + CHAIN_LENGTH for old in previous)


def main():
    old_screen = json.loads((BASE / "generated_history_screen/protocol.json").read_text())
    old_spectrum = json.loads((BASE / "gesture_only_physical_motion_spectrum/report.json").read_text())
    screen_starts = [int(chain["start"]) for chain in old_screen["chains"]["val"]]
    spectrum_starts = [int(start) for start in old_spectrum["validation_chain_starts"]]
    assert screen_starts == [500, 1500, 2500, 3500]
    assert spectrum_starts == [0, 1000, 2000, 3000, 4000]

    cache_dir = ROOT / "data/BEAT/beat_cache" / CACHE / "val/bvh_rot_cache_len34_stride10"
    manifest = json.loads((cache_dir / "motion_manifest.json").read_text())
    assert manifest["sample_count"] == 4609
    assert manifest["gesture_layout"] == "beat_spine_neck_141_canonical_v1"
    assert manifest["cache_id"] == old_spectrum["cache_ids"]["val"]
    prior = screen_starts + spectrum_starts
    selected = []
    env = lmdb.open(str(cache_dir), readonly=True, lock=False, readahead=False)
    try:
        with env.begin() as txn:
            for anchor in ANCHORS:
                for start in range(anchor, anchor + SEARCH_WIDTH):
                    if start + CHAIN_LENGTH > manifest["sample_count"] or overlaps(start, prior + selected):
                        continue
                    rows = [load_row(txn, index) for index in range(start, start + CHAIN_LENGTH)]
                    if all(consecutive(a, b) for a, b in zip(rows, rows[1:])):
                        selected.append(start)
                        break
                else:
                    raise RuntimeError(f"No eligible continuous chain within {SEARCH_WIDTH} of {anchor}")
    finally:
        env.close()

    assert len(selected) == len(ANCHORS)
    print(json.dumps({
        "status": "OUTCOME_BLIND_HOLDOUT_SELECTED",
        "cache": CACHE,
        "cache_id": manifest["cache_id"],
        "selection_rule": "First 20-window continuous chain in each anchor..anchor+50 range, excluding overlap with the nine previously inspected validation chains",
        "anchors": ANCHORS,
        "chain_starts": selected,
        "windows_per_chain": CHAIN_LENGTH,
        "previously_inspected_starts": sorted(prior),
        "candidate_outputs_read": False,
        "model_loaded": False,
    }, indent=2))


if __name__ == "__main__":
    main()
