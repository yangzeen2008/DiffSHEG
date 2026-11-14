"""E115: paired RK4 step-count screen with fixed archived generated prefixes."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets"))
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E114 = BASE / "causal_brow_state_screen_v1"
OUT = BASE / "solver_steps_brow_v1"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
CONFIG = BASE / "late_lr_pair_v1/config.json"
OFFSETS = (1, 5, 10, 15)
STEPS = (50, 25, 100)
MAX_SECONDS = 350
MAX_MIB = 2500


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def frozen() -> dict:
    p = read(OUT / "protocol.json")
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert sha256(ROOT / relative) == expected, f"Drift: {relative}"
    assert sha256(Path(p["checkpoint"]["path"])) == p["checkpoint"]["sha256"]
    return p


def prepare() -> None:
    assert not OUT.exists(), "Preserve existing evidence; no overwrite"
    prior = read(E114 / "protocol.json")
    assert prior["experiment"] == "E114"
    completion = read(E114 / "completion.json")
    assert completion["status"] == "COMPLETE_VERIFIED_CANDIDATE_SCREEN"
    assert read(E114 / "verification.json")["status"] == "PASS"
    assert sha256(E114 / "rollouts.npz") == read(E114 / "run.json")["rollouts_sha256"]
    inputs = [E114 / name for name in ("protocol.json", "run.json", "rollouts.npz", "verification.json", "completion.json")]
    inputs += [CONFIG, CACHE / "axis_angle_mean.npy", CACHE / "axis_angle_std.npy",
               CACHE / "facial52/json_mean.npy", CACHE / "facial52/json_std.npy"]
    sources = {**prior["source_hashes"],
               "assets/screen_v5_solver_steps.py": sha256(Path(__file__))}
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E115",
        "question": "Does RK4 integration resolution, holding model/audio/generated prefix/RNG fixed, materially explain brow matched jerk error?",
        "source": "E114 fresh train-cache 12 clips; original FM trained on them. Four fixed offsets1,5,10,15 chosen before this intervention from sequence position, not observed jerk. Independent one-window conditions reuse archived previous-window generated20-frame prefix; altered output is never fed into the next sampled window.",
        "offsets": OFFSETS,
        "steps_order": STEPS,
        "checkpoint": prior["checkpoint"],
        "source_hashes": sources,
        "input_hashes": {x.relative_to(ROOT).as_posix(): sha256(x) for x in inputs},
        "pairing": "Batch all12 clips exactly as E114. Seed114000+offset before every sampler call. Steps50 must replay E114 archived output within1e-5 normalized value; abort before considering steps25/100 if replay fails. Every step count receives identical archived prefix, audio, person ID and initial RNG stream. No postprocessing.",
        "metrics": "For each condition, physical brow5 committed20:30 RMSE, mean bias, centered within-window amplitude/GT, entry endpoints20:22 and interior23:29 backward third-difference amplitude/GT and matched GT error RMS; other187 normalized RMSE; 47-joint SO(3) geodesic error to GT on new commit, plus SO(3) displacement from replay at steps50. Pool over 12 clips x4 offsets and retain per-clip rows. These local conditioned windows are not true altered closed-loop rollouts.",
        "decision": "Treat finer integration as a serious numerical remedy only if steps100 lowers BOTH entry and interior matched brow jerk error >=20% vs steps50, brow RMSE does not rise, centered amplitude ratio moves toward1 on every clip, SO(3) mean GT error rises <=5%, and steps25 moves jerk error in the opposite direction. This is a diagnostic gate, not production promotion.",
        "budget": {"batch_calls": len(OFFSETS) * len(STEPS), "max_sampling_seconds": MAX_SECONDS,
                   "max_cuda_allocated_mib": MAX_MIB, "min_free_cuda_gib": 4,
                   "main_model_updates": 0},
        "limits": "Selected train-cache clips and only 4 windows each; old FM saw these clips in training. Replay is exact-local, not altered closed-loop. Higher step count cannot establish naturalness, lip-sync or global stability, and no sealed holdout is read.",
    })
    print("PREPARED E115", OFFSETS, STEPS, flush=True)


def run() -> None:
    import torch
    from torch.utils.data._utils.collate import default_collate
    import run_v5_late_lr_pair as r

    p = frozen()
    assert not (OUT / "paired_outputs.npz").exists()
    started = time.perf_counter()
    calls = 0

    def status(stage: str, **extra) -> None:
        row = {"stage": stage, "seconds": time.perf_counter() - started, "batched_calls": calls, **extra}
        write(OUT / "status.json", row)
        print(json.dumps(row), flush=True)

    def cap() -> None:
        assert time.perf_counter() - started < MAX_SECONDS, "Sampling time cap"
        assert torch.cuda.max_memory_allocated() / 2**20 < MAX_MIB, "CUDA allocated cap"

    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4 * 2**30
        torch.cuda.reset_peak_memory_stats()
        cfg = read(CONFIG)
        opt = r.make_options(cfg, "low_lr", r.BRANCHES["low_lr"])
        opt.mode = "test"
        dataset = r.p.BeatDataset(opt, "train", build_cache=False)
        assert len(dataset) == 38468
        old = read(E114 / "protocol.json")
        selected = old["selected_clips"]
        with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
            archived = bank["generated"]
            target = bank["target"]
            mel = bank["mel"]
            speaker = bank["speaker"]
        assert archived.shape == target.shape == (12, 16, 34, 192)
        batches = {offset: default_collate([dataset[item["indices"][offset]] for item in selected])
                   for offset in OFFSETS}
        for offset, batch in batches.items():
            np.testing.assert_array_equal(target[:, offset],
                                          torch.cat((batch["pose_axis_angle"], batch["facial"]), -1).numpy())
            np.testing.assert_array_equal(mel[:, offset], batch["aud_feat"].numpy())
            np.testing.assert_array_equal(speaker[:, offset], batch["id"].numpy())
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
        with torch.no_grad():
            for offset in OFFSETS:
                batch = batches[offset]
                history = torch.from_numpy(archived[:, offset-1, 10:30].copy()).to(opt.device)
                context = torch.zeros((12, 34, 192), device=opt.device)
                context[:, :20] = history
                mask = torch.zeros_like(context, dtype=torch.bool)
                mask[:, :20] = True
                condition = {"gt": context, "outpainting_mask": mask}
                row = []
                for steps in STEPS:
                    cap()
                    trainer.diffusion.sample_steps = steps
                    r.seed(114000 + offset)
                    value = trainer.diffusion.sample_with_inpaint(
                        trainer.encoder, (12, 34, 192),
                        model_kwargs={"audio_emb": batch["aud_feat"].to(opt.device),
                                      "length": torch.full((12,), 34, dtype=torch.long, device=opt.device),
                                      "person_id": trainer.one_hot(batch["id"], opt.speaker_dim).to(opt.device),
                                      "add_cond": {"pretrain_aud_feat": batch["pretrain_aud_feat"].to(opt.device)},
                                      "y": condition, "pe_type": opt.PE},
                        inpaint_dict=condition, progress=False, device=opt.device)
                    calls += 1
                    assert value.shape == (12, 34, 192) and torch.isfinite(value).all()
                    assert torch.equal(value[:, :20], history)
                    output = value.cpu().numpy()
                    if steps == 50:
                        np.testing.assert_allclose(output, archived[:, offset], rtol=0, atol=1e-5)
                    row.append(output)
                    status("PAIRED", offset=offset, steps=steps)
                outputs.append(np.stack(row, axis=0))
        assert calls == 12 and r.nested_hash(trainer.encoder.state_dict()) == p["checkpoint"]["model_sha256"]
        paired = np.stack(outputs, axis=0)
        assert paired.shape == (4, 3, 12, 34, 192)
        np.savez_compressed(OUT / "paired_outputs.npz", output=paired,
                            offsets=np.array(OFFSETS), steps=np.array(STEPS))
        cap()
        frozen()
        write(OUT / "run.json", {"status": "COMPLETE_PENDING_ANALYSIS", "batched_calls": calls,
                                 "additional_batched_calls": calls-4,
                                 "parameter_updates": 0, "model_unchanged": True,
                                 "baseline_replay_atol": 1e-5,
                                 "paired_outputs_sha256": sha256(OUT / "paired_outputs.npz"),
                                 "wall_seconds": time.perf_counter()-started,
                                 "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20})
        status("COMPLETE_PENDING_ANALYSIS")
    except Exception as exc:
        status("STOPPED", error=repr(exc))
        write(OUT / "failure.json", {"error": repr(exc), "batched_calls": calls})
        raise


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
