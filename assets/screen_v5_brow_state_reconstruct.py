"""E120: fixed, inference-visible brow-history mean/shape estimator on fresh clips."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets"))
import screen_v5_causal_brow_state as e114

BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E100 = BASE / "brow_train_target_feasibility_v1/protocol.json"
E102 = BASE / "audio_brow_baseline_v1/protocol.json"
E114 = BASE / "causal_brow_state_screen_v1"
E119 = BASE / "brow_prefix_train_gap_v1"
OUT = BASE / "brow_state_reconstruct_v1"
CONFIG = BASE / "late_lr_pair_v1/config.json"
WINDOWS = 16
RIDGE_LAMBDA = .01
MAX_SECONDS = 420
MAX_ALLOCATED_MIB = 2500


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def choose() -> list[dict]:
    excluded = {item["clip"] for item in read(E114 / "protocol.json")["selected_clips"]}
    excluded |= {item["clip"] for item in read(E102)["selected_clips"]}
    excluded |= {item["clip"] for item in read(E100)["chains"]}
    mapping = e114.source_mapping()
    chosen = []
    for speaker in range(4):
        eligible = [item for item in mapping if item["speaker"] == speaker
                    and item["count"] >= 80 and item["clip"] not in excluded]
        eligible.sort(key=lambda item: hashlib.sha256(("E120-brow-state-v1|"+item["clip"]).encode()).hexdigest())
        assert eligible
        item = eligible[0]
        start = item["start"]+10
        assert start+WINDOWS <= item["start"]+item["count"]
        chosen.append({**item, "indices": list(range(start, start+WINDOWS))})
    assert len(chosen) == 4 and len({item["clip"] for item in chosen}) == 4
    return chosen


def frozen() -> dict:
    p = read(OUT / "protocol.json")
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, relative
    assert digest(Path(p["checkpoint"]["path"])) == p["checkpoint"]["sha256"]
    return p


def prepare() -> None:
    assert not OUT.exists(), "Preserve evidence; no overwrite"
    assert read(E119 / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    old = read(E114 / "protocol.json")
    assert old["experiment"] == "E114"
    inputs = [E114 / name for name in ("protocol.json", "run.json", "rollouts.npz")]
    inputs += [E119 / name for name in ("protocol.json", "summary.json", "completion.json")]
    inputs += [E100, E102, CONFIG, e114.LOG,
               e114.CACHE / "temporal_alignment_manifest.json"]
    sources = {**old["source_hashes"], "assets/screen_v5_brow_state_reconstruct.py": digest(Path(__file__))}
    selected = choose()
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E120",
        "question": "Can a fixed inference-visible estimator reconstruct both past brow baseline and temporal shape on unseen train-cache clips well enough to merit an FM-output screen?",
        "selected_check_clips": selected,
        "selection": "Metadata-only SHA256(E120-brow-state-v1|clip), one eligible clip per speaker, >=80 windows, use indices start+10..+25. Exclude E114's12, E102's56, E100's4. Freeze before reading their labels or model outputs.",
        "checkpoint": old["checkpoint"], "source_hashes": sources,
        "input_hashes": {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        "estimator": "Fit once on all E114 12 clips / 180 conditioned windows. In physical brow units, predict GT past20 mean from generated past20 mean + matching history20 mel128 mean using speaker-centered ridge lambda0.01, fit-only feature scales floor1e-6 divided by sqrt(133). Separately fit one nonnegative scalar shape gain per brow channel from generated centered past20 to GT centered past20, clipped to[0,2]. Estimate = clip(predicted_mean + gain*(generated_frame-generated_mean),0,1). Current-window history20 mel is known audio, no future commit audio or GT input. No hyperparameter search/refit on check clips.",
        "input_gate": "On four new check clips, before additional FM counterfactual sampling: pooled physical history mean-error RMS and centered-shape-error RMS each at least10% lower than raw generated history, pooled matched history third-difference error lower, at least3/4 clips total physical history RMSE lower, every clip history centered amplitude ratio no farther from1 than raw, and corrected out-of-range preclip fraction <=5%. If any fails, stop before correction FM sampling. Passing only merits later output screen, not training/production.",
        "sampling": "One original low-LR E14 model, FP32 deterministic RK4/50, no postprocessing. Four fresh train-cache clips in one batch, first window empty prefix; later prefix previous output frames10:30, seed114000+window. 16 calls, zero model updates. Only original rollouts for estimator check.",
        "budget": {"max_sampling_seconds": MAX_SECONDS, "new_batched_model_calls": WINDOWS,
                   "max_cuda_allocated_mib": MAX_ALLOCATED_MIB, "min_free_cuda_gib": 4,
                   "cpu_ridge_fits": 1, "main_model_updates": 0},
        "limits": "Check clips are disjoint from estimator fit and earlier E100/E102/E114 selections, but all belong to the original FM train split; within-clip windows overlap and speakers are shared. This is estimator-input screening, not model output, naturalness, lip sync, or independent validation.",
    })
    print("PREPARED E120", json.dumps([x["clip"] for x in selected]))


def fit() -> None:
    p = frozen()
    assert not (OUT / "estimator.npz").exists()
    with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
        generated, truth, mel = bank["generated"], bank["target"], bank["mel"]
        speaker = bank["speaker"][:, 0, 0].astype(int)
        mean, std = bank["face_mean"][:5].astype(np.float64), bank["face_std"][:5].astype(np.float64)
    assert generated.shape == truth.shape == (12, 16, 34, 192)
    assert mel.shape == (12, 16, 34, 128)
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], atol=1e-6, rtol=0)
    history = generated[:, :-1, 10:30, 141:146].astype(np.float64)*std+mean
    target = truth[:, 1:, :20, 141:146].astype(np.float64)*std+mean
    audio = mel[:, 1:, :20].astype(np.float64).mean(axis=2)
    xmean = history.mean(axis=2)
    ymean = target.mean(axis=2)
    x = np.concatenate((xmean, audio), axis=-1).reshape(-1, 133)
    y = ymean.reshape(-1, 5)
    sp = np.repeat(speaker, 15)
    assert set(sp) == set(range(4)) and len(x) == len(y) == 180
    mux = np.stack([x[sp == s].mean(axis=0) for s in range(4)])
    muy = np.stack([y[sp == s].mean(axis=0) for s in range(4)])
    xc = x-mux[sp]
    yc = y-muy[sp]
    scale = np.sqrt(np.mean(xc*xc, axis=0))
    scale[scale < 1e-6] = 1
    z = xc/scale/np.sqrt(x.shape[1])
    lhs = z@z.T+len(z)*RIDGE_LAMBDA*np.eye(len(z))
    dual = np.linalg.solve(lhs, yc)
    weight = z.T@dual
    np.testing.assert_allclose(lhs@dual, yc, atol=1e-8, rtol=0)
    gh = history-history.mean(axis=2, keepdims=True)
    th = target-target.mean(axis=2, keepdims=True)
    gain = np.clip(np.sum(gh*th, axis=(0, 1, 2))/np.sum(gh*gh, axis=(0, 1, 2)), 0, 2)
    assert np.isfinite(gain).all() and gain.shape == (5,)
    np.savez_compressed(OUT / "estimator.npz", mux=mux, muy=muy, scale=scale,
                        weight=weight, shape_gain=gain, face_mean=mean, face_std=std)
    write(OUT / "fit.json", {"status": "FITTED_FROZEN_BEFORE_CHECK_OUTPUT", "ridge_fits": 1,
                             "fit_clips": 12, "fit_windows": 180, "shape_gain": gain.tolist(),
                             "estimator_sha256": digest(OUT / "estimator.npz"),
                             "main_model_updates": 0})
    assert p["experiment"] == "E120"
    print("FITTED E120", gain.tolist())


def generate() -> None:
    import torch
    from torch.utils.data._utils.collate import default_collate
    from utils.window_stitching import audio_windows_are_consecutive
    import run_v5_late_lr_pair as r

    p = frozen()
    fit_record = read(OUT / "fit.json")
    assert fit_record["status"] == "FITTED_FROZEN_BEFORE_CHECK_OUTPUT"
    assert digest(OUT / "estimator.npz") == fit_record["estimator_sha256"]
    assert not (OUT / "check_rollouts.npz").exists()
    began = time.perf_counter()
    calls = 0

    def status(stage: str, **extra) -> None:
        value = {"stage": stage, "seconds": time.perf_counter()-began,
                 "new_batched_calls": calls, **extra}
        write(OUT / "status.json", value)
        print(json.dumps(value), flush=True)

    def cap() -> None:
        assert time.perf_counter()-began < MAX_SECONDS, "Sampling wall cap"
        assert torch.cuda.max_memory_allocated()/2**20 < MAX_ALLOCATED_MIB, "CUDA allocated cap"

    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4*2**30
        torch.cuda.reset_peak_memory_stats()
        cfg = read(CONFIG)
        opt = r.make_options(cfg, "low_lr", r.BRANCHES["low_lr"])
        opt.mode = "test"
        dataset = r.p.BeatDataset(opt, "train", build_cache=False)
        assert len(dataset) == 38468
        batches = [default_collate([dataset[item["indices"][k]] for item in p["selected_check_clips"]])
                   for k in range(WINDOWS)]
        for k in range(1, WINDOWS):
            for ci in range(4):
                a, b = batches[k-1], batches[k]
                assert torch.equal(a["id"][ci], b["id"][ci])
                assert torch.allclose(a["pose_axis_angle"][ci, 10:], b["pose_axis_angle"][ci, :24], atol=1e-5, rtol=0)
                assert torch.allclose(a["facial"][ci, 10:], b["facial"][ci, :24], atol=1e-5, rtol=0)
                assert audio_windows_are_consecutive(a["audio"][ci], b["audio"][ci],
                                                     pose_stride=10, pose_fps=15, audio_fps=16000)
        target = np.stack([torch.cat((b["pose_axis_angle"], b["facial"]), -1).numpy() for b in batches], axis=1)
        mel = np.stack([b["aud_feat"].numpy() for b in batches], axis=1)
        speaker = np.stack([b["id"].numpy() for b in batches], axis=1)
        trainer = r.p.construct(opt)
        assert not hasattr(trainer, "opt_encoder")
        state = torch.load(p["checkpoint"]["path"], map_location="cpu", mmap=True)
        trainer.encoder.load_state_dict(state["encoder"], strict=True)
        del state
        assert r.nested_hash(trainer.encoder.state_dict()) == p["checkpoint"]["model_sha256"]
        trainer.eval_mode()
        assert trainer.diffusion.sample_steps == 50 and trainer.diffusion.use_rk4
        status("RESTORED")
        outputs = []
        previous = None
        with torch.no_grad():
            for k, batch in enumerate(batches):
                cap()
                r.seed(114000+k)
                context = torch.zeros((4, 34, 192), device=opt.device)
                mask = torch.zeros_like(context, dtype=torch.bool)
                if previous is not None:
                    context[:, :20] = previous[:, 10:30]
                    mask[:, :20] = True
                condition = {"gt": context, "outpainting_mask": mask}
                result = trainer.diffusion.sample_with_inpaint(
                    trainer.encoder, (4, 34, 192),
                    model_kwargs={"audio_emb": batch["aud_feat"].to(opt.device),
                                  "length": torch.full((4,), 34, dtype=torch.long, device=opt.device),
                                  "person_id": trainer.one_hot(batch["id"], opt.speaker_dim).to(opt.device),
                                  "add_cond": {"pretrain_aud_feat": batch["pretrain_aud_feat"].to(opt.device)},
                                  "y": condition, "pe_type": opt.PE},
                    inpaint_dict=condition, progress=False, device=opt.device)
                calls += 1
                assert result.shape == (4, 34, 192) and torch.isfinite(result).all()
                if previous is not None:
                    assert torch.equal(result[:, :20], previous[:, 10:30])
                outputs.append(result.cpu().numpy())
                previous = result
                status("ROLLING", window=k)
        assert calls == WINDOWS and r.nested_hash(trainer.encoder.state_dict()) == p["checkpoint"]["model_sha256"]
        generated = np.stack(outputs, axis=1)
        assert generated.shape == target.shape == (4, WINDOWS, 34, 192)
        np.savez_compressed(OUT / "check_rollouts.npz", generated=generated, target=target,
                            mel=mel, speaker=speaker, face_mean=np.asarray(dataset.mean_facial),
                            face_std=np.asarray(dataset.std_facial))
        cap()
        frozen()
        write(OUT / "run.json", {"status": "COMPLETE_PENDING_ANALYSIS", "new_batched_calls": calls,
                                 "main_model_updates": 0, "model_unchanged": True,
                                 "check_rollouts_sha256": digest(OUT / "check_rollouts.npz"),
                                 "wall_seconds": time.perf_counter()-began,
                                 "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20})
        status("COMPLETE_PENDING_ANALYSIS")
    except Exception as exc:
        status("STOPPED", error=repr(exc))
        write(OUT / "failure.json", {"error": repr(exc), "new_batched_calls": calls})
        raise


if __name__ == "__main__":
    {"prepare": prepare, "fit": fit, "generate": generate}[sys.argv[1]]()
