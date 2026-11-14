"""Independent E127 fit-rollout provenance check; no candidate quality metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    split = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    candidate = json.loads((OUT / "candidate_protocol.json").read_text(encoding="utf-8"))
    receipt = json.loads((OUT / "fit_run.json").read_text(encoding="utf-8"))
    assert split["experiment"] == candidate["experiment"] == "E127"
    assert digest(OUT / "protocol.json") == candidate["split_protocol_sha256"]
    assert digest(OUT / "evaluation_gate.json") == candidate["evaluation_gate_sha256"]
    assert digest(ROOT / candidate["candidate_source"]) == candidate["candidate_source_sha256"]
    assert digest(ROOT / candidate["main_checkpoint_path"]) == candidate["main_checkpoint_sha256"]
    assert receipt["status"] == "FIT_ROLLOUTS_COMPLETE_PENDING_SIDECAR"
    assert receipt["fit_clips"] == 32 and receipt["batched_calls"] == 16
    assert receipt["window_outputs"] == 512 and receipt["main_model_updates"] == 0
    assert receipt["main_model_unchanged"] is True
    assert receipt["wall_seconds"] < candidate["resource_caps"]["fit_rollout_max_wall_seconds"]
    assert receipt["peak_allocated_mib"] < candidate["resource_caps"]["max_cuda_allocated_mib_each_stage"]
    assert digest(OUT / "fit_rollouts.npz") == receipt["fit_rollouts_sha256"]
    assert digest(ROOT / "assets/run_v5_brow_information_fit.py") == receipt["runner_source_sha256"]
    fit = [item for item in split["selected_clips"] if item["split"] == "fit"]
    check = [item for item in split["selected_clips"] if item["split"] == "check"]
    assert len(fit) == 32 and len(check) == 8
    assert not {item["clip"] for item in fit} & {item["clip"] for item in check}
    with np.load(OUT / "fit_rollouts.npz", allow_pickle=False) as bank:
        generated, target, mel, hubert, speaker = (bank[key] for key in
                                                   ("generated", "target", "mel", "hubert", "speaker"))
        face_mean, face_std = bank["face_mean"], bank["face_std"]
    assert generated.shape == target.shape == (32, 16, 34, 192)
    assert mel.shape == (32, 16, 34, 128)
    assert hubert.shape == (32, 16, 34, 1024)
    assert speaker.shape == (32, 16, 1)
    assert face_mean.shape == face_std.shape == (51,) and np.all(face_std > 0)
    for value in (generated, target, mel, hubert, face_mean, face_std):
        assert np.isfinite(value).all()
    np.testing.assert_array_equal(generated[:, 1:, :20], generated[:, :-1, 10:30])
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    np.testing.assert_array_equal(speaker[:, :, 0],
                                  np.repeat(np.array([item["speaker"] for item in fit])[:, None], 16, axis=1))
    record = {"status": "PASS_FIT_ROLLOUT_INTEGRITY", "fit_clips": 32,
              "overlapping_window_outputs": 512, "original_batched_calls": 16,
              "generated_full192_prefix_exact": True, "gt_time_overlap_exact": True,
              "candidate_output_or_check_clip_read": False,
              "main_model_updates": 0, "fit_rollouts_sha256": receipt["fit_rollouts_sha256"]}
    path = OUT / "fit_verification.json"
    assert not path.exists(), "Preserve first verification result"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
