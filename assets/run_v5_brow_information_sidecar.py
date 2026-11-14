"""E127 stage 2: one frozen 400-step sidecar fit, using fit clips only."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets"))

import numpy as np
import torch

from v5_brow_dynamic_state_candidate import BrowDynamicState, fit_loss


OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def fit() -> None:
    assert not (OUT / "sidecar_fit.pt").exists(), "Preserve existing sidecar"
    protocol = read(OUT / "candidate_protocol.json")
    split = read(OUT / "protocol.json")
    gate = read(OUT / "evaluation_gate.json")
    receipt = read(OUT / "fit_run.json")
    verification = read(OUT / "fit_verification.json")
    assert protocol["experiment"] == split["experiment"] == gate["experiment"] == "E127"
    assert digest(OUT / "protocol.json") == protocol["split_protocol_sha256"]
    assert digest(OUT / "evaluation_gate.json") == protocol["evaluation_gate_sha256"]
    assert digest(ROOT / protocol["candidate_source"]) == protocol["candidate_source_sha256"]
    assert verification["status"] == "PASS_FIT_ROLLOUT_INTEGRITY"
    assert receipt["fit_rollouts_sha256"] == verification["fit_rollouts_sha256"]
    assert digest(OUT / "fit_rollouts.npz") == receipt["fit_rollouts_sha256"]
    assert receipt["main_model_updates"] == 0 and receipt["main_model_unchanged"]
    assert protocol["fit"]["steps"] == 400 and protocol["fit"]["batch_size"] == 64
    assert protocol["fit"]["seed"] == 127127
    assert protocol["resource_caps"]["main_model_optimizer_updates"] == 0
    with np.load(OUT / "fit_rollouts.npz", allow_pickle=False) as bank:
        generated, target, mel, hubert, speaker = (bank[key] for key in
                                                   ("generated", "target", "mel", "hubert", "speaker"))
        face_mean = bank["face_mean"][:5].astype(np.float32)
        face_std = bank["face_std"][:5].astype(np.float32)
    assert generated.shape == target.shape == (32, 16, 34, 192)
    assert mel.shape == (32, 16, 34, 128) and hubert.shape == (32, 16, 34, 1024)
    np.testing.assert_array_equal(generated[:, 1:, :20], generated[:, :-1, 10:30])
    raw_history = generated[:, 1:, :20].reshape(480, 20, 192).astype(np.float32)
    y = target[:, 1:, :20, 141:146].reshape(480, 20, 5).astype(np.float32)
    y = y * face_std + face_mean
    mel = mel[:, 1:, :20].reshape(480, 20, 128).astype(np.float32)
    hubert = hubert[:, 1:, :20].reshape(480, 20, 1024).astype(np.float32)
    speaker = speaker[:, 1:, 0].reshape(480).astype(np.int64)
    assert set(speaker.tolist()) == set(range(4))
    for value in (raw_history, y, mel, hubert):
        assert np.isfinite(value).all()
    mel_mean = mel.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    mel_std = mel.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    hubert_mean = hubert.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    hubert_std = hubert.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    mel_std = np.where(mel_std < 1e-6, 1, mel_std)
    hubert_std = np.where(hubert_std < 1e-6, 1, hubert_std)
    mel = np.clip((mel - mel_mean) / mel_std, -5, 5)
    hubert = np.clip((hubert - hubert_mean) / hubert_std, -5, 5)
    assert all(np.isfinite(value).all() for value in (mel, hubert, mel_mean, hubert_mean))
    began = time.perf_counter()
    steps = 0
    budget = protocol["resource_caps"]

    def status(stage: str, **extra) -> None:
        value = {"stage": stage, "steps": steps,
                 "wall_seconds": time.perf_counter() - began, **extra}
        write(OUT / "sidecar_status.json", value)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def cap() -> None:
        assert time.perf_counter() - began < budget["sidecar_fit_max_wall_seconds"], "Sidecar fit wall cap"
        assert torch.cuda.max_memory_allocated() / 2**20 < budget["max_cuda_allocated_mib_each_stage"], "CUDA allocated cap"

    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available()
        assert torch.cuda.mem_get_info()[0] >= budget["minimum_cuda_free_gib_before_each_stage"] * 2**30
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(protocol["fit"]["seed"])
        torch.cuda.manual_seed_all(protocol["fit"]["seed"])
        device = torch.device("cuda")
        generated_t = torch.from_numpy(raw_history).to(device)
        mel_t = torch.from_numpy(mel).to(device)
        hubert_t = torch.from_numpy(hubert).to(device)
        speaker_t = torch.from_numpy(speaker).to(device)
        target_t = torch.from_numpy(y).to(device)
        model = BrowDynamicState(torch.from_numpy(face_mean), torch.from_numpy(face_std)).to(device)
        assert sum(parameter.numel() for parameter in model.parameters()) == protocol["network"]["parameter_count"]
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        status("FIT_STARTED", examples=len(y))
        final_loss = None
        for step in range(400):
            cap()
            indices = torch.randint(0, 480, (64,), device=device)
            optimizer.zero_grad(set_to_none=True)
            predicted = model(generated_t[indices], mel_t[indices], hubert_t[indices], speaker_t[indices])
            loss = fit_loss(predicted, target_t[indices])
            assert torch.isfinite(loss)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            assert torch.isfinite(grad_norm)
            optimizer.step()
            steps = step + 1
            final_loss = float(loss.detach().cpu())
            if steps % 100 == 0:
                status("FITTING", last_batch_loss=final_loss)
        cap()
        assert steps == 400
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        sidecar = {"model": state, "mel_mean": mel_mean, "mel_std": mel_std,
                   "hubert_mean": hubert_mean, "hubert_std": hubert_std,
                   "candidate_source_sha256": protocol["candidate_source_sha256"],
                   "split_protocol_sha256": protocol["split_protocol_sha256"],
                   "evaluation_gate_sha256": protocol["evaluation_gate_sha256"],
                   "fit_rollouts_sha256": receipt["fit_rollouts_sha256"],
                   "steps": steps}
        temp = OUT / "sidecar_fit.pt.tmp"
        torch.save(sidecar, temp)
        os.replace(temp, OUT / "sidecar_fit.pt")
        write(OUT / "sidecar_fit.json", {
            "status": "SIDECAR_FIT_COMPLETE_CHECK_UNREAD", "fit_clips": 32,
            "fit_overlapping_examples": 480, "steps": steps,
            "final_training_batch_loss": final_loss,
            "sidecar_sha256": digest(OUT / "sidecar_fit.pt"),
            "candidate_source_sha256": protocol["candidate_source_sha256"],
            "fit_rollouts_sha256": receipt["fit_rollouts_sha256"],
            "wall_seconds": time.perf_counter() - began,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "main_model_updates": 0,
            "runner_source_sha256": digest(Path(__file__)),
        })
        status("SIDECAR_FIT_COMPLETE_CHECK_UNREAD")
    except Exception as exc:
        status("STOPPED", error=repr(exc))
        write(OUT / "sidecar_failure.json", {"error": repr(exc), "completed_steps": steps,
                                             "runner_source_sha256": digest(Path(__file__))})
        raise


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] == "fit"
    fit()
