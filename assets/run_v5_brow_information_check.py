"""E127 stage 3: generate the frozen eight check clips once, without tuning."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "assets"))

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

import run_v5_late_lr_pair as r
import run_v5_brow_information_fit as fit_runner
from utils.window_stitching import audio_windows_are_consecutive


OUT = fit_runner.OUT
WINDOWS = 16


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def generate_check() -> None:
    assert not (OUT / "check_rollouts.npz").exists(), "One-time check; no overwrite"
    candidate, split, _ = fit_runner.contracts()
    sidecar = read(OUT / "sidecar_fit.json")
    verified = read(OUT / "sidecar_verification.json")
    assert verified["status"] == "PASS_SIDECAR_FIT_ONLY_BINDING"
    assert sidecar["status"] == "SIDECAR_FIT_COMPLETE_CHECK_UNREAD"
    assert sidecar["sidecar_sha256"] == verified["sidecar_sha256"]
    assert fit_runner.digest(OUT / "sidecar_fit.pt") == sidecar["sidecar_sha256"]
    selected = [item for item in split["selected_clips"] if item["split"] == "check"]
    assert len(selected) == 8 and all(len(item["window_indices"]) == WINDOWS for item in selected)
    budget = candidate["resource_caps"]
    assert budget["check_rollout_batched_calls"] == WINDOWS
    began = time.perf_counter()
    calls = 0

    def status(stage: str, **extra) -> None:
        value = {"stage": stage, "wall_seconds": time.perf_counter() - began,
                 "batched_calls": calls, **extra}
        write(OUT / "check_status.json", value)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def cap() -> None:
        assert time.perf_counter() - began < budget["check_rollout_max_wall_seconds"], "Check wall cap"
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
        config = read(fit_runner.CONFIG)
        opt = r.make_options(config, "low_lr", r.BRANCHES["low_lr"])
        opt.mode = "test"
        dataset = r.p.BeatDataset(opt, "train", build_cache=False)
        assert len(dataset) == 38468
        status("DATASET_READY")
        batches = [default_collate([dataset[item["window_indices"][k]] for item in selected])
                   for k in range(WINDOWS)]
        assert all(batch["aud_feat"].shape == (8, 34, 128) for batch in batches)
        assert all(batch["pretrain_aud_feat"].shape == (8, 34, 1024) for batch in batches)
        for k in range(1, WINDOWS):
            a, b = batches[k - 1], batches[k]
            for ci, item in enumerate(selected):
                assert torch.equal(a["id"][ci], b["id"][ci])
                assert int(a["id"][ci]) == item["speaker"]
                assert torch.allclose(a["pose_axis_angle"][ci, 10:], b["pose_axis_angle"][ci, :24], atol=1e-5, rtol=0)
                assert torch.allclose(a["facial"][ci, 10:], b["facial"][ci, :24], atol=1e-5, rtol=0)
                assert audio_windows_are_consecutive(a["audio"][ci], b["audio"][ci],
                                                     pose_stride=10, pose_fps=15, audio_fps=16000)
        target = np.stack([torch.cat((batch["pose_axis_angle"], batch["facial"]), -1).numpy()
                           for batch in batches], axis=1)
        mel = np.stack([batch["aud_feat"].numpy() for batch in batches], axis=1)
        hubert = np.stack([batch["pretrain_aud_feat"].numpy() for batch in batches], axis=1)
        speaker = np.stack([batch["id"].numpy() for batch in batches], axis=1)
        assert target.shape == (8, 16, 34, 192)
        cap()
        status("INPUTS_VERIFIED")
        trainer = r.p.construct(opt)
        assert not hasattr(trainer, "opt_encoder")
        checkpoint = torch.load(str(ROOT / candidate["main_checkpoint_path"]), map_location="cpu", mmap=True)
        trainer.encoder.load_state_dict(checkpoint["encoder"], strict=True)
        del checkpoint
        assert r.nested_hash(trainer.encoder.state_dict()) == candidate["main_checkpoint_expected_model_sha256"]
        trainer.eval_mode()
        assert trainer.diffusion.sample_steps == 50 and trainer.diffusion.use_rk4
        status("RESTORED")
        outputs = []
        previous = None
        with torch.no_grad():
            for k, batch in enumerate(batches):
                cap()
                r.seed(127000 + k)
                context = torch.zeros((8, 34, 192), device=opt.device)
                mask = torch.zeros_like(context, dtype=torch.bool)
                if previous is not None:
                    context[:, :20] = previous[:, 10:30]
                    mask[:, :20] = True
                condition = {"gt": context, "outpainting_mask": mask}
                result = trainer.diffusion.sample_with_inpaint(
                    trainer.encoder, (8, 34, 192),
                    model_kwargs={"audio_emb": batch["aud_feat"].to(opt.device),
                                  "length": torch.full((8,), 34, dtype=torch.long, device=opt.device),
                                  "person_id": trainer.one_hot(batch["id"], opt.speaker_dim).to(opt.device),
                                  "add_cond": {"pretrain_aud_feat": batch["pretrain_aud_feat"].to(opt.device)},
                                  "y": condition, "pe_type": opt.PE},
                    inpaint_dict=condition, progress=False, device=opt.device)
                calls += 1
                assert result.shape == (8, 34, 192) and torch.isfinite(result).all()
                if previous is not None:
                    assert torch.equal(result[:, :20], previous[:, 10:30])
                outputs.append(result.cpu().numpy())
                previous = result
                status("ROLLING", window=k)
        assert calls == WINDOWS
        assert r.nested_hash(trainer.encoder.state_dict()) == candidate["main_checkpoint_expected_model_sha256"]
        generated = np.stack(outputs, axis=1)
        assert generated.shape == target.shape
        np.testing.assert_array_equal(generated[:, 1:, :20], generated[:, :-1, 10:30])
        np.savez_compressed(OUT / "check_rollouts.npz", generated=generated, target=target,
                            mel=mel, hubert=hubert, speaker=speaker,
                            face_mean=np.asarray(dataset.mean_facial),
                            face_std=np.asarray(dataset.std_facial))
        cap()
        fit_runner.contracts()
        write(OUT / "check_run.json", {
            "status": "CHECK_ROLLOUTS_COMPLETE_PENDING_INPUT_GATE",
            "check_clips": 8, "batched_calls": calls, "window_outputs": 8 * WINDOWS,
            "main_model_updates": 0, "main_model_unchanged": True,
            "check_rollouts_sha256": fit_runner.digest(OUT / "check_rollouts.npz"),
            "sidecar_sha256": sidecar["sidecar_sha256"],
            "wall_seconds": time.perf_counter() - began,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "runner_source_sha256": fit_runner.digest(Path(__file__)),
        })
        status("CHECK_ROLLOUTS_COMPLETE_PENDING_INPUT_GATE")
    except Exception as exc:
        status("STOPPED", error=repr(exc))
        write(OUT / "check_failure.json", {"error": repr(exc), "batched_calls": calls,
                                           "runner_source_sha256": fit_runner.digest(Path(__file__))})
        raise


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] == "generate_check"
    generate_check()
