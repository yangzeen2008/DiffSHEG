"""E127 stage 1: generate only the frozen fit-clip original FM rollouts."""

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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "assets"))

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

import run_v5_late_lr_pair as r
from utils.window_stitching import audio_windows_are_consecutive


OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1"
E120 = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/brow_state_reconstruct_v1/protocol.json"
CONFIG = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/config.json"
WINDOWS = 16


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def contracts() -> tuple[dict, dict, list[dict]]:
    candidate = read(OUT / "candidate_protocol.json")
    split = read(OUT / "protocol.json")
    assert candidate["experiment"] == split["experiment"] == "E127"
    for name, expected in (("protocol.json", candidate["split_protocol_sha256"]),
                           ("evaluation_gate.json", candidate["evaluation_gate_sha256"])):
        assert digest(OUT / name) == expected, f"Drift: {name}"
    assert digest(ROOT / candidate["candidate_source"]) == candidate["candidate_source_sha256"]
    assert digest(ROOT / candidate["main_checkpoint_path"]) == candidate["main_checkpoint_sha256"]
    old = read(E120)
    assert old["checkpoint"]["sha256"] == candidate["main_checkpoint_sha256"]
    assert old["checkpoint"]["model_sha256"] == candidate["main_checkpoint_expected_model_sha256"]
    for relative, expected in old["source_hashes"].items():
        assert digest(ROOT / relative) == expected, f"Original-model source drift: {relative}"
    for relative, expected in split["provenance"]["metadata_hashes"].items():
        assert digest(ROOT / relative) == expected, f"Split metadata drift: {relative}"
    fit = [item for item in split["selected_clips"] if item["split"] == "fit"]
    check = [item for item in split["selected_clips"] if item["split"] == "check"]
    assert len(fit) == 32 and len(check) == 8
    assert not {item["clip"] for item in fit} & {item["clip"] for item in check}
    assert all(len(item["window_indices"]) == WINDOWS for item in fit)
    return candidate, split, fit


def generate_fit() -> None:
    assert not (OUT / "fit_rollouts.npz").exists(), "No overwrite of existing evidence"
    candidate, _, fit = contracts()  # No clip labels or outputs read before binding.
    budget = candidate["resource_caps"]
    assert budget["fit_rollout_batched_calls"] == WINDOWS
    began = time.perf_counter()
    calls = 0

    def status(stage: str, **extra) -> None:
        value = {"stage": stage, "wall_seconds": time.perf_counter() - began,
                 "batched_calls": calls, **extra}
        write(OUT / "fit_status.json", value)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def cap() -> None:
        assert time.perf_counter() - began < budget["fit_rollout_max_wall_seconds"], "Fit rollout wall cap"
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
        cfg = read(CONFIG)
        opt = r.make_options(cfg, "low_lr", r.BRANCHES["low_lr"])
        opt.mode = "test"
        dataset = r.p.BeatDataset(opt, "train", build_cache=False)
        assert len(dataset) == 38468
        status("DATASET_READY", fit_clips=len(fit))
        batches = [default_collate([dataset[item["window_indices"][k]] for item in fit])
                   for k in range(WINDOWS)]
        assert all(batch["aud_feat"].shape == (32, 34, 128) for batch in batches)
        assert all(batch["pretrain_aud_feat"].shape == (32, 34, 1024) for batch in batches)
        for k in range(1, WINDOWS):
            a, b = batches[k - 1], batches[k]
            for ci, item in enumerate(fit):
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
        assert target.shape == (32, 16, 34, 192)
        assert mel.shape == (32, 16, 34, 128) and hubert.shape == (32, 16, 34, 1024)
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
                context = torch.zeros((32, 34, 192), device=opt.device)
                mask = torch.zeros_like(context, dtype=torch.bool)
                if previous is not None:
                    context[:, :20] = previous[:, 10:30]
                    mask[:, :20] = True
                condition = {"gt": context, "outpainting_mask": mask}
                result = trainer.diffusion.sample_with_inpaint(
                    trainer.encoder, (32, 34, 192),
                    model_kwargs={"audio_emb": batch["aud_feat"].to(opt.device),
                                  "length": torch.full((32,), 34, dtype=torch.long, device=opt.device),
                                  "person_id": trainer.one_hot(batch["id"], opt.speaker_dim).to(opt.device),
                                  "add_cond": {"pretrain_aud_feat": batch["pretrain_aud_feat"].to(opt.device)},
                                  "y": condition, "pe_type": opt.PE},
                    inpaint_dict=condition, progress=False, device=opt.device)
                calls += 1
                assert result.shape == (32, 34, 192) and torch.isfinite(result).all()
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
        assert np.isfinite(generated).all() and np.isfinite(target).all()
        np.savez_compressed(OUT / "fit_rollouts.npz", generated=generated, target=target,
                            mel=mel, hubert=hubert, speaker=speaker,
                            face_mean=np.asarray(dataset.mean_facial),
                            face_std=np.asarray(dataset.std_facial))
        cap()
        contracts()
        write(OUT / "fit_run.json", {
            "status": "FIT_ROLLOUTS_COMPLETE_PENDING_SIDECAR",
            "fit_clips": len(fit), "batched_calls": calls, "window_outputs": len(fit) * WINDOWS,
            "main_model_updates": 0, "main_model_unchanged": True,
            "fit_rollouts_sha256": digest(OUT / "fit_rollouts.npz"),
            "wall_seconds": time.perf_counter() - began,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "runner_source_sha256": digest(Path(__file__)),
        })
        status("FIT_ROLLOUTS_COMPLETE_PENDING_SIDECAR")
    except Exception as exc:
        status("STOPPED", error=repr(exc))
        write(OUT / "fit_failure.json", {"error": repr(exc), "batched_calls": calls,
                                         "runner_source_sha256": digest(Path(__file__))})
        raise


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] == "generate_fit"
    generate_fit()
