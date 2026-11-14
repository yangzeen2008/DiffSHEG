"""E127 sidecar binding and fit-only statistics audit; no check clip read."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main() -> None:
    protocol, split, receipt, fit = (read(name) for name in
                                     ("candidate_protocol.json", "protocol.json",
                                      "fit_run.json", "sidecar_fit.json"))
    assert protocol["experiment"] == split["experiment"] == "E127"
    assert digest(OUT / "protocol.json") == protocol["split_protocol_sha256"]
    assert digest(OUT / "evaluation_gate.json") == protocol["evaluation_gate_sha256"]
    assert digest(ROOT / protocol["candidate_source"]) == protocol["candidate_source_sha256"]
    assert digest(ROOT / "assets/run_v5_brow_information_sidecar.py") == fit["runner_source_sha256"]
    assert fit["status"] == "SIDECAR_FIT_COMPLETE_CHECK_UNREAD"
    assert fit["fit_clips"] == 32 and fit["fit_overlapping_examples"] == 480
    assert fit["steps"] == protocol["fit"]["steps"] == 400
    assert fit["main_model_updates"] == 0
    assert fit["wall_seconds"] < protocol["resource_caps"]["sidecar_fit_max_wall_seconds"]
    assert fit["peak_allocated_mib"] < protocol["resource_caps"]["max_cuda_allocated_mib_each_stage"]
    assert digest(OUT / "sidecar_fit.pt") == fit["sidecar_sha256"]
    assert digest(OUT / "fit_rollouts.npz") == fit["fit_rollouts_sha256"] == receipt["fit_rollouts_sha256"]
    sidecar = torch.load(str(OUT / "sidecar_fit.pt"), map_location="cpu")
    assert sidecar["steps"] == 400
    for key in ("candidate_source_sha256", "split_protocol_sha256", "evaluation_gate_sha256"):
        assert sidecar[key] == protocol[key]
    assert sidecar["fit_rollouts_sha256"] == receipt["fit_rollouts_sha256"]
    assert sidecar["mel_mean"].shape == sidecar["mel_std"].shape == (128,)
    assert sidecar["hubert_mean"].shape == sidecar["hubert_std"].shape == (1024,)
    assert np.all(sidecar["mel_std"] > 0) and np.all(sidecar["hubert_std"] > 0)
    from sys import path
    path.insert(0, str(ROOT / "assets"))
    from v5_brow_dynamic_state_candidate import BrowDynamicState
    state = sidecar["model"]
    model = BrowDynamicState(state["face_mean"], state["face_std"])
    model.load_state_dict(state, strict=True)
    assert sum(parameter.numel() for parameter in model.parameters()) == protocol["network"]["parameter_count"]
    assert all(torch.isfinite(tensor).all() for tensor in state.values())
    with np.load(OUT / "fit_rollouts.npz", allow_pickle=False) as bank:
        mel = bank["mel"][:, 1:, :20].astype(np.float32)
        hubert = bank["hubert"][:, 1:, :20].astype(np.float32)
    for name, value in (("mel", mel), ("hubert", hubert)):
        mean = value.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
        std = value.std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
        std = np.where(std < 1e-6, 1, std)
        np.testing.assert_allclose(mean, sidecar[name + "_mean"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(std, sidecar[name + "_std"], atol=1e-6, rtol=0)
    report = {"status": "PASS_SIDECAR_FIT_ONLY_BINDING", "parameter_count": 149002,
              "optimizer_steps": 400, "fit_clips": 32, "check_clip_read": False,
              "fit_audio_statistics_recomputed": True, "main_model_updates": 0,
              "sidecar_sha256": fit["sidecar_sha256"]}
    out = OUT / "sidecar_verification.json"
    assert not out.exists(), "No overwrite"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
