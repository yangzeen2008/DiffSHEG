"""Read-only actual BeatDataset mel/HuBERT overlap audit on fixed train chains."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from probe_local_v5_gradients import file_hash


ROOT = pilot.ROOT
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "multiwindow_model_condition_overlap_v2.json"
CHECKPOINT = ROOT / "checkpoints/beat" / pilot.PILOT / "model/ckpt_e004.tar"
STARTS = (0, 1000, 5000, 10000, 15000, 20000, 25006, 30003)


def rms(value):
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


def compare(first, second, key):
    a = first[key].detach().cpu().numpy()[10:34]
    b = second[key].detach().cpu().numpy()[:24]
    assert a.shape == b.shape and a.shape[0] == 24
    baseline = np.sqrt((rms(a) ** 2 + rms(b) ** 2) / 2)
    middle_a, middle_b = a[4:-4], b[4:-4]
    middle_base = np.sqrt((rms(middle_a) ** 2 + rms(middle_b) ** 2) / 2)
    adjacent = np.concatenate((np.diff(a, axis=0), np.diff(b, axis=0)))
    return {"rms": rms(a - b),
            "relative_rms": rms(a - b) / max(baseline, 1e-12),
            "middle_relative_rms": rms(middle_a - middle_b) / max(middle_base, 1e-12),
            "within_window_adjacent_relative_rms": rms(adjacent) / max(baseline, 1e-12)}


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    bound = json.loads((BASE / "generated_history_screen/protocol.json").read_text(encoding="utf-8"))
    checkpoint_hash = file_hash(CHECKPOINT)
    assert checkpoint_hash == bound["checkpoint_sha256"]
    source = torch.load(CHECKPOINT, map_location="cpu")
    config = source["config"]
    assert (config["use_aud_feat"], config["addHubert"], config["encode_hubert"],
            config["audio_dim"]) == (None, True, True, 128)
    opt = SimpleNamespace(**config)
    opt.device, opt.mode, opt.is_train, opt.resume = torch.device("cpu"), "test", False, False
    opt.mean_pose_path = str(ROOT / "data/BEAT/beat_cache" / pilot.CACHE / "train") + "/"
    opt.train_data_path = opt.mean_pose_path
    opt.new_cache = opt.rebuild_motion_cache = False
    data = BeatDataset(opt, "train", build_cache=False)
    assert len(data) == 38468
    rows = []
    for start in STARTS:
        windows = [data[index] for index in range(start, start + 20)]
        for offset, (left, right) in enumerate(zip(windows, windows[1:])):
            assert torch.equal(left["id"], right["id"])
            assert torch.allclose(left["pose_axis_angle"][10:], right["pose_axis_angle"][:24], atol=1e-5, rtol=0)
            assert torch.allclose(left["facial"][10:], right["facial"][:24], atol=1e-5, rtol=0)
            assert left["aud_feat"].shape == right["aud_feat"].shape == (34, 128)
            assert left["pretrain_aud_feat"].shape == right["pretrain_aud_feat"].shape == (34, 1024)
            rows.append({"left": start + offset,
                         "right": start + offset + 1,
                         "mel": compare(left, right, "aud_feat"),
                         "hubert_interpolated": compare(left, right, "pretrain_aud_feat")})
    assert len(rows) == 152
    summaries = {}
    for key in ("mel", "hubert_interpolated"):
        summaries[key] = {
            metric: {"median": float(np.median([row[key][metric] for row in rows])),
                     "min": float(np.min([row[key][metric] for row in rows])),
                     "max": float(np.max([row[key][metric] for row in rows]))}
            for metric in ("relative_rms", "middle_relative_rms",
                           "within_window_adjacent_relative_rms")}
        summaries[key]["cross_window_exceeds_adjacent_median"] = (
            summaries[key]["relative_rms"]["median"] >
            summaries[key]["within_window_adjacent_relative_rms"]["median"])
    result = {"status": "READ_ONLY_ACTUAL_MODEL_AUDIO_INPUT_OVERLAP_AUDIT",
              "checkpoint_sha256": checkpoint_hash,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "train_starts": STARTS, "adjacency_count": len(rows),
              "input_contract": "BeatDataset aud_feat=mel 34x128; pretrain_aud_feat=interpolated HuBERT 34x1024",
              "rows": rows, "summary": summaries,
              "validation_rows_read": 0, "model_loaded": False, "training_updates": 0,
              "limitations": ["Window-dependent embeddings may reflect expected context effects; observational mismatch is not gesture-jitter causation.",
                              "Comparing different-physical-frame adjacent variation is a scale reference, not a quality threshold.",
                              "No long-window or global-audio feature extraction was attempted."]}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
