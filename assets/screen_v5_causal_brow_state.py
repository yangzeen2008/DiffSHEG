"""E114: bounded fresh-train-clip generated-history state predictability screen."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets"))
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
OUT = BASE / "causal_brow_state_screen_v1"
E100 = BASE / "brow_train_target_feasibility_v1/protocol.json"
E102 = BASE / "audio_brow_baseline_v1/protocol.json"
E111 = BASE / "brow_mean_oracle_derivatives_v1/protocol.json"
CONFIG = BASE / "late_lr_pair_v1/config.json"
LOG = ROOT / "logs/build_beat_4english_15_141_sync_v3_principal_v4.log"
WINDOWS = 16
SEED_BASE = 114000
MAX_SECONDS = 420
MAX_ALLOCATED_MIB = 2500


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(value, dtype=np.float64)))))


def source_mapping() -> list[dict]:
    temporal = read(CACHE / "temporal_alignment_manifest.json")
    log = LOG.read_text(encoding="utf-8")
    log = log[:log.index("Prepared BEAT train motion cache")]
    names = re.findall(r"Building cache for Pose\s+(\S+)\s+----", log)
    counts = [int(n) for n in re.findall(r"(\d+) clips is expected with stride 10", log)]
    assert len(names) == len(counts) == len(temporal["clips"]) == 416
    assert names == [item["clip"] for item in temporal["clips"]]
    out, offset = [], 0
    for name, count, entry in zip(names, counts, temporal["clips"]):
        assert (entry["target_frames"] // 15 * 15 - 34) // 10 + 1 == count
        out.append({"clip": name, "speaker": int(name.split("_")[0]) - 1,
                    "start": offset, "count": count})
        offset += count
    assert offset == 38468
    return out


def select() -> list[dict]:
    excluded = {c["clip"] for c in read(E102)["selected_clips"]}
    excluded |= {c["clip"] for c in read(E100)["chains"]}
    mapping = source_mapping()
    selected = []
    for speaker in range(4):
        eligible = [m for m in mapping if m["speaker"] == speaker
                    and m["count"] >= 80 and m["clip"] not in excluded]
        eligible.sort(key=lambda m: hashlib.sha256(("E114-causal-brow-state-v1|" + m["clip"]).encode()).hexdigest())
        assert len(eligible) >= 3
        for i, item in enumerate(eligible[:3]):
            start = item["start"] + 10
            assert start + WINDOWS <= item["start"] + item["count"]
            selected.append({**item, "split": "check" if i == 0 else "fit",
                             "indices": list(range(start, start + WINDOWS))})
    assert len(selected) == 12 and len({x["clip"] for x in selected}) == 12
    return selected


def protocol() -> dict:
    p = read(OUT / "protocol.json")
    for field in ("source_hashes", "input_hashes"):
        for rel, expected in p[field].items():
            assert sha256(ROOT / rel) == expected, f"Drift: {rel}"
    assert sha256(Path(p["checkpoint"]["path"])) == p["checkpoint"]["sha256"]
    return p


def prepare() -> None:
    assert not OUT.exists(), "Preserve existing evidence; no overwrite"
    prior = read(E111)
    assert prior["experiment"] == "E111"
    assert read(BASE / "brow_mean_oracle_derivatives_v1/completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    assert read(BASE / "audio_brow_baseline_v1/completion.json")["status"] == "COMPLETE_VERIFIED_CANDIDATE_REJECTED"
    checkpoint = prior["checkpoint"]
    assert sha256(Path(checkpoint["path"])) == checkpoint["sha256"]
    selected = select()
    inputs = (E100, E102, E111, CONFIG, LOG,
              CACHE / "temporal_alignment_manifest.json",
              CACHE / "bvh_rot_cache_len34_stride10/motion_manifest.json",
              CACHE / "aud_feat_cache/hubert_large_ls960_ft/manifest.json",
              CACHE / "facial52/json_mean.npy", CACHE / "facial52/json_std.npy")
    source_hashes = {**prior["source_hashes"]}
    source_hashes["assets/screen_v5_causal_brow_state.py"] = sha256(Path(__file__))
    source_hashes["assets/run_v5_late_lr_pair.py"] = sha256(ROOT / "assets/run_v5_late_lr_pair.py")
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E114",
        "question": "Can a fixed ridge mapping of inference-visible generated brow history and current mel improve next-window brow mean over speaker constant and raw persistence on fresh clip-isolated train-cache development clips?",
        "selected_clips": selected,
        "selection": "Metadata-only SHA256(E114-causal-brow-state-v1|clip) within each speaker; exclude all E102 selected clips and E100 chains. Require >=80 windows; first eligible check, next two fit; use 16 contiguous windows starting at clip offset10. Freeze before loading labels or outputs.",
        "checkpoint": checkpoint,
        "source_hashes": source_hashes,
        "input_hashes": {x.relative_to(ROOT).as_posix(): sha256(x) for x in inputs},
        "sampling": "One original low-LR E14 model, FP32 deterministic RK4/50, no postprocessing. Twelve fresh train-cache clips in one batch; first window empty prefix, each later prefix exactly previous output frames10:30. Fixed seed 114000+window. 16 batched calls, 192 window outputs. No optimizer or checkpoint write.",
        "predictor": "Conditioned windows1..15 only. Label is GT commit20:30 physical brow5 mean. Features: prior generated20-frame physical brow5 mean; optional current commit20:30 mean of128 mel channels, which is known from input audio. Fit-only speaker means, fit-only pooled feature sd floor1e-6, divide by sqrt(feature count), ridge lambda0.01. One fit for history-only and one for history+mel; clip predictions to[0,1]. Baselines: fit-only speaker constant and raw generated-history persistence. No GT state used during inference or feature extraction.",
        "gates": "For history+mel to merit a full-motion experiment: check pooled MSE >=10% lower than both baselines, at least3/4 check clips improve on both, and each check clip predicted centered window-mean amplitude/GT in[0.8,1.2]. History-only also reported, no tuning after check. Even passing these is not jitter/fidelity validation or production promotion.",
        "budget": {"max_wall_seconds_for_sampling": MAX_SECONDS, "min_free_cuda_gib": 4,
                   "max_cuda_allocated_mib": MAX_ALLOCATED_MIB, "batch_calls": WINDOWS,
                   "main_model_updates": 0, "ridge_fits": 2},
        "limits": "Only train-cache development clips; the original FM has seen them in training. Check clips are separate from ridge fit and prior E102/E100 selections, not new speakers or sealed confirmation. Windows overlap within clips. First-window state initialization, jerk, full-motion quality and perceptual quality are not tested by scalar predictors.",
    })
    print(json.dumps({"stage": "PREPARED", "check": [x["clip"] for x in selected if x["split"] == "check"],
                      "fit_count": 8, "batched_calls": WINDOWS}, ensure_ascii=False), flush=True)


def generate() -> None:
    import torch
    from torch.utils.data._utils.collate import default_collate
    from utils.window_stitching import audio_windows_are_consecutive
    import run_v5_late_lr_pair as r

    p = protocol()
    assert not (OUT / "rollouts.npz").exists()
    start = time.perf_counter()
    calls = 0

    def status(stage: str, **kwargs) -> None:
        row = {"stage": stage, "seconds": time.perf_counter() - start, "batched_calls": calls, **kwargs}
        write(OUT / "status.json", row)
        print(json.dumps(row), flush=True)

    def cap() -> None:
        assert time.perf_counter() - start < MAX_SECONDS, "Sampling wall-time cap"
        assert torch.cuda.max_memory_allocated() / 2**20 < MAX_ALLOCATED_MIB, "CUDA allocated cap"

    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4 * 2**30
        torch.cuda.reset_peak_memory_stats()
        status("LOADING")
        cfg = read(CONFIG)
        opt = r.make_options(cfg, "low_lr", r.BRANCHES["low_lr"])
        opt.mode = "test"
        dataset = r.p.BeatDataset(opt, "train", build_cache=False)
        assert len(dataset) == 38468
        batches = [default_collate([dataset[item["indices"][k]] for item in p["selected_clips"]])
                   for k in range(WINDOWS)]
        for k in range(1, WINDOWS):
            for i in range(12):
                a, b = batches[k-1], batches[k]
                assert torch.equal(a["id"][i], b["id"][i])
                assert torch.allclose(a["pose_axis_angle"][i, 10:], b["pose_axis_angle"][i, :24], atol=1e-5, rtol=0)
                assert torch.allclose(a["facial"][i, 10:], b["facial"][i, :24], atol=1e-5, rtol=0)
                assert audio_windows_are_consecutive(a["audio"][i], b["audio"][i], pose_stride=10, pose_fps=15, audio_fps=16000)
        targets = np.stack([torch.cat((b["pose_axis_angle"], b["facial"]), -1).numpy() for b in batches], axis=1)
        mel = np.stack([b["aud_feat"].numpy() for b in batches], axis=1)
        ids = np.stack([b["id"].numpy() for b in batches], axis=1)
        trainer = r.p.construct(opt)
        assert not hasattr(trainer, "opt_encoder")
        state = torch.load(p["checkpoint"]["path"], map_location="cpu", mmap=True)
        trainer.encoder.load_state_dict(state["encoder"], strict=True)
        del state
        assert r.nested_hash(trainer.encoder.state_dict()) == p["checkpoint"]["model_sha256"]
        trainer.eval_mode()
        status("RESTORED")
        outputs = []
        previous = None
        with torch.no_grad():
            for k, batch in enumerate(batches):
                cap()
                r.seed(SEED_BASE + k)
                if previous is None:
                    context = torch.zeros((12, 34, 192), device=opt.device)
                    mask = torch.zeros_like(context, dtype=torch.bool)
                else:
                    context = torch.zeros_like(previous)
                    context[:, :20] = previous[:, 10:30]
                    mask = torch.zeros_like(context, dtype=torch.bool)
                    mask[:, :20] = True
                condition = {"gt": context, "outpainting_mask": mask}
                result = trainer.diffusion.sample_with_inpaint(
                    trainer.encoder, (12, 34, 192),
                    model_kwargs={"audio_emb": batch["aud_feat"].to(opt.device),
                                  "length": torch.full((12,), 34, dtype=torch.long, device=opt.device),
                                  "person_id": trainer.one_hot(batch["id"], opt.speaker_dim).to(opt.device),
                                  "add_cond": {"pretrain_aud_feat": batch["pretrain_aud_feat"].to(opt.device)},
                                  "y": condition, "pe_type": opt.PE},
                    inpaint_dict=condition, progress=False, device=opt.device)
                calls += 1
                assert result.shape == (12, 34, 192) and torch.isfinite(result).all()
                if previous is not None:
                    assert torch.equal(result[:, :20], previous[:, 10:30])
                outputs.append(result.cpu().numpy())
                previous = result
                status("ROLLING", window=k)
        assert calls == WINDOWS
        assert r.nested_hash(trainer.encoder.state_dict()) == p["checkpoint"]["model_sha256"]
        generated = np.stack(outputs, axis=1)
        assert generated.shape == targets.shape == (12, WINDOWS, 34, 192)
        np.savez_compressed(OUT / "rollouts.npz", generated=generated, target=targets, mel=mel,
                            speaker=ids, face_mean=np.asarray(dataset.mean_facial),
                            face_std=np.asarray(dataset.std_facial))
        cap()
        protocol()
        write(OUT / "run.json", {"status": "COMPLETE_PENDING_ANALYSIS", "batched_calls": calls,
                                 "window_outputs": 12 * WINDOWS, "parameter_updates": 0,
                                 "model_unchanged": True, "rollouts_sha256": sha256(OUT / "rollouts.npz"),
                                 "wall_seconds": time.perf_counter() - start,
                                 "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20})
        status("COMPLETE_PENDING_ANALYSIS")
    except Exception as exc:
        status("STOPPED", error=repr(exc))
        write(OUT / "failure.json", {"error": repr(exc), "batched_calls": calls})
        raise


if __name__ == "__main__":
    {"prepare": prepare, "generate": generate}[sys.argv[1]]()
