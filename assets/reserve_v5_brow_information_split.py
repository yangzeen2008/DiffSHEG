"""Reserve clip-isolated train-cache development clips without reading labels or outputs."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
LOG = ROOT / "logs/build_beat_4english_15_141_sync_v3_principal_v4.log"
OUT = BASE / "brow_information_split_v1"
SALT = "E127-brow-information-split-v1"
MIN_WINDOWS = 80
FIT_PER_SPEAKER = 8
CHECK_PER_SPEAKER = 2


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


def source_mapping() -> list[dict]:
    temporal = read(CACHE / "temporal_alignment_manifest.json")
    log = LOG.read_text(encoding="utf-8")
    log = log[:log.index("Prepared BEAT train motion cache")]
    names = re.findall(r"Building cache for Pose\s+(\S+)\s+----", log)
    counts = [int(n) for n in re.findall(r"(\d+) clips is expected with stride 10", log)]
    assert len(names) == len(counts) == len(temporal["clips"]) == 416
    assert names == [item["clip"] for item in temporal["clips"]]
    offset = 0
    rows = []
    for name, count, entry in zip(names, counts, temporal["clips"]):
        assert (entry["target_frames"] // 15 * 15 - 34) // 10 + 1 == count
        rows.append({"clip": name, "speaker": int(name.split("_")[0]) - 1,
                     "start": offset, "count": count})
        offset += count
    assert offset == 38468
    assert {row["speaker"] for row in rows} == set(range(4))
    return rows


def main() -> None:
    assert not OUT.exists(), "Preserve a frozen split; do not overwrite"
    rows = source_mapping()
    train_names = {row["clip"] for row in rows}
    protocols = sorted(BASE.glob("**/protocol.json"))
    assert len(protocols) >= 20
    excluded = set()
    found = []
    for path in protocols:
        names = train_names.intersection(strings(read(path)))
        if names:
            found.append({"path": path.relative_to(ROOT).as_posix(),
                          "sha256": digest(path), "clips": sorted(names)})
            excluded.update(names)
    # These prior screens must appear in the provenance scan; absence would
    # silently weaken the claimed separation.
    mandatory = {"audio_brow_baseline_v1", "causal_brow_state_screen_v1",
                 "brow_state_reconstruct_v1", "brow_train_target_feasibility_v1"}
    seen = {Path(item["path"]).parent.name for item in found}
    assert mandatory <= seen, mandatory - seen

    selected = []
    available = {}
    for speaker in range(4):
        candidates = [row for row in rows if row["speaker"] == speaker
                      and row["count"] >= MIN_WINDOWS and row["clip"] not in excluded]
        candidates.sort(key=lambda row: hashlib.sha256(
            f"{SALT}|{row['clip']}".encode("utf-8")).hexdigest())
        available[str(speaker)] = len(candidates)
        assert len(candidates) >= FIT_PER_SPEAKER + CHECK_PER_SPEAKER
        for ordinal, row in enumerate(candidates[:FIT_PER_SPEAKER + CHECK_PER_SPEAKER]):
            split = "check" if ordinal < CHECK_PER_SPEAKER else "fit"
            start = row["start"] + 10
            assert start + 16 <= row["start"] + row["count"]
            selected.append({**row, "split": split, "window_indices": list(range(start, start + 16))})

    fit = {row["clip"] for row in selected if row["split"] == "fit"}
    check = {row["clip"] for row in selected if row["split"] == "check"}
    assert len(fit) == 32 and len(check) == 8 and not fit & check
    assert not (fit | check) & excluded
    assert len(fit | check) == 40
    OUT.mkdir()
    protocol = {
        "experiment": "E127",
        "stage": "METADATA_ONLY_SPLIT_RESERVED",
        "question": "Can inference-visible audio, speaker and already generated history support non-collapsed brow dynamics on clip-isolated train development data?",
        "selection": {"salt": SALT, "order": "SHA256(salt|clip) within speaker",
                      "first_per_speaker_check": CHECK_PER_SPEAKER,
                      "next_per_speaker_fit": FIT_PER_SPEAKER,
                      "minimum_source_windows": MIN_WINDOWS,
                      "window_rule": "16 consecutive windows beginning 10 windows after each clip's first index; first window is initialization, remaining 15 have generated history"},
        "train_cache": {"name": CACHE.name, "total_clips": len(rows),
                        "total_windows": sum(row["count"] for row in rows)},
        "provenance": {"metadata_only": True, "protocol_files_scanned": len(protocols),
                       "protocols_with_train_clips": found,
                       "excluded_prior_clip_count": len(excluded),
                       "available_per_speaker_after_exclusion": available,
                       "metadata_hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in
                                           (LOG, CACHE / "temporal_alignment_manifest.json", Path(__file__))}},
        "selected_clips": selected,
        "limits": "No audio, GT/labels, generated outputs, model weights, optimizer, sealed validation, or candidate scores loaded. Clip isolation applies to the future small predictor only; the original FM has trained on these train clips. No candidate architecture or quality result is approved by this reservation.",
    }
    (OUT / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": protocol["stage"], "excluded": len(excluded),
                      "fit_clips": len(fit), "check_clips": len(check),
                      "available_per_speaker": available}, ensure_ascii=False))


if __name__ == "__main__":
    main()
