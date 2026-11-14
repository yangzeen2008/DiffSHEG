"""Reserve fresh train source clips for a future boundary-target feasibility screen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from reserve_v5_brow_information_split import BASE, CACHE, LOG, ROOT, digest, read, source_mapping, strings


OUT = BASE / "continuity_target_split_v1"
SALT = "E132-continuity-target-v1"
MIN_WINDOWS = 80
FIT_PER_SPEAKER = 1
CHECK_PER_SPEAKER = 1
WINDOWS_PER_CLIP = 4
KNOWN_TRAIN_ANCHORS = (0, 1000, 5000, 8000, 10000, 12000, 15000, 20000,
                       25006, 28000, 30003)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Preserve frozen split: {OUT}")
    rows = source_mapping()
    train_names = {row["clip"] for row in rows}
    old_protocols = sorted(BASE.glob("**/protocol.json"))
    excluded = set()
    found = []
    for path in old_protocols:
        names = train_names.intersection(strings(read(path)))
        if names:
            found.append({"path": path.relative_to(ROOT).as_posix(),
                          "sha256": digest(path), "clips": sorted(names)})
            excluded.update(names)
    required = {"brow_information_split_v1", "causal_brow_state_screen_v1",
                "brow_state_reconstruct_v1", "brow_train_target_feasibility_v1"}
    seen = {Path(item["path"]).parent.name for item in found}
    if not required <= seen:
        raise AssertionError(f"Missing prior exclusions: {required - seen}")
    anchor_clips = {}
    for anchor in KNOWN_TRAIN_ANCHORS:
        matches = [row for row in rows if row["start"] <= anchor
                   and anchor + 20 <= row["start"] + row["count"]]
        if len(matches) != 1:
            raise AssertionError(f"Known train chain {anchor} does not fit one source clip")
        anchor_clips[str(anchor)] = matches[0]["clip"]
        excluded.add(matches[0]["clip"])

    selected = []
    available = {}
    for speaker in range(4):
        candidates = [row for row in rows if row["speaker"] == speaker
                      and row["count"] >= MIN_WINDOWS and row["clip"] not in excluded]
        candidates.sort(key=lambda row: hashlib.sha256(
            f"{SALT}|{row['clip']}".encode("utf-8")).hexdigest())
        available[str(speaker)] = len(candidates)
        if len(candidates) < FIT_PER_SPEAKER + CHECK_PER_SPEAKER:
            raise RuntimeError(f"Insufficient unseen clips for speaker {speaker}")
        for ordinal, row in enumerate(candidates[:FIT_PER_SPEAKER + CHECK_PER_SPEAKER]):
            split = "check" if ordinal == 0 else "fit"
            start = row["start"] + 10
            if start + WINDOWS_PER_CLIP > row["start"] + row["count"]:
                raise AssertionError("Selected chain exceeds its source clip")
            selected.append({**row, "split": split,
                             "window_indices": list(range(start, start + WINDOWS_PER_CLIP))})
    names = [row["clip"] for row in selected]
    assert len(names) == len(set(names)) == 8 and not set(names) & excluded
    assert sum(row["split"] == "fit" for row in selected) == 4
    assert sum(row["split"] == "check" for row in selected) == 4

    protocol = {
        "experiment": "E132",
        "stage": "METADATA_ONLY_SPLIT_RESERVED",
        "question": "Before changing the FM model, can a predeclared SO(3) continuation target retain generated history while satisfying boundary, interior and pose/facial guardrails on clip-isolated train data?",
        "selection": {"salt": SALT, "order": "SHA256(salt|clip) within speaker",
                      "minimum_source_windows": MIN_WINDOWS,
                      "first_per_speaker": "check (sealed from target tuning)",
                      "second_per_speaker": "fit (target construction/debug only)",
                      "window_rule": "Four consecutive windows starting 10 windows after source-clip start; first window initializes generated history; other three are potential continuation targets"},
        "train_cache": {"name": CACHE.name, "total_clips": len(rows),
                        "total_windows": sum(row["count"] for row in rows)},
        "provenance": {"metadata_only": True, "protocols_scanned": len(old_protocols),
                       "protocols_with_train_clip_names": found,
                       "known_train_anchor_to_clip": anchor_clips,
                       "excluded_clip_count": len(excluded),
                       "available_per_speaker": available,
                       "metadata_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in
                                           (LOG, CACHE / "temporal_alignment_manifest.json",
                                            Path(__file__))}},
        "selected_clips": selected,
        "limits": "No GT labels, audio samples, generated outputs, model weights, optimizer or validation candidates read. This reserves train clips only; the original FM was trained on all train data, so it cannot establish independent model generalization. No target, inference or training is approved by reservation alone.",
    }
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps({"stage": protocol["stage"], "excluded_clips": len(excluded),
                      "available_per_speaker": available,
                      "selected": [(row["speaker"], row["split"], row["clip"])
                                   for row in selected]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
