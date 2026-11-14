"""E117: fixed intermediate facial-history oracle doses, with pose/RNG fixed."""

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
E115 = BASE / "solver_steps_brow_v1"
E116 = BASE / "prefix_oracle_groups_v1"
OUT = BASE / "face_prefix_dose_v1"
CONFIG = BASE / "late_lr_pair_v1/config.json"
OFFSETS = (1, 5, 10, 15)
DOSES = (.25, .50, .75)
MAX_SECONDS = 270
MAX_MIB = 2500


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def frozen() -> dict:
    p = read(OUT / "protocol.json")
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, f"Drift: {relative}"
    assert digest(Path(p["checkpoint"]["path"])) == p["checkpoint"]["sha256"]
    return p


def prepare() -> None:
    assert not OUT.exists(), "Preserve evidence; no overwrite"
    old = read(E116 / "protocol.json")
    assert old["experiment"] == "E116"
    assert read(E116 / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    assert read(E116 / "verification.json")["status"] == "PASS"
    inputs = [E114 / name for name in ("protocol.json", "run.json", "rollouts.npz")]
    inputs += [E115 / name for name in ("protocol.json", "paired_outputs.npz", "completion.json")]
    inputs += [E116 / name for name in ("protocol.json", "oracle_outputs.npz", "verification.json", "completion.json")]
    inputs += [CONFIG]
    sources = {**old["source_hashes"], "assets/screen_v5_face_prefix_dose.py": digest(Path(__file__))}
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E117",
        "question": "Does partially replacing only generated facial history by GT facial history produce a smooth, quality-compatible dose response in future brow bias and matched entry/interior jerk?",
        "source_hashes": sources,
        "input_hashes": {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        "checkpoint": old["checkpoint"],
        "offsets": OFFSETS,
        "new_doses": DOSES,
        "endpoints": "Reuse E115 baseline dose0 and E116 GT-face dose1, both same checkpoint/RK4-50/audio/seed and original archived previous output. New doses0.25/0.50/0.75 are frozen before sampling.",
        "interpolation": "For known frames0:20, channels141:192 only: generated_face + dose*(aligned_GT_face-generated_face) in normalized model space. Known pose0:141 stays archived generated history. Full known mask unchanged; unknown future condition zero. Each local window draws seed114000+offset. No intervention output feedback.",
        "metrics": "Same E116 physical brow5 commit RMSE, bias, centered amplitude, matched third-difference error at entry endpoints20:22 and interior23:29, 47-joint SO(3) fidelity. Report every dose pooled/by clip, individual paired counts, actual input brow-history RMS gap and whether pooled RMSE/entry/interior errors are monotone0->1. Inspect amplitude on every clip; no selection of a best dose after results.",
        "diagnostic_gate": "A partial dose merits a future deployable-estimator study only if it lowers pooled brow RMSE plus both matched jerk errors versus dose0, retains per-clip centered amplitude no farther from1, and does not worsen SO(3) mean GT error. It does not pass a production gate, since every positive dose uses unavailable GT history.",
        "budget": {"new_batched_calls": len(OFFSETS)*len(DOSES),
                   "max_sampling_seconds": MAX_SECONDS, "max_cuda_allocated_mib": MAX_MIB,
                   "min_free_cuda_gib": 4, "main_model_updates": 0},
        "limits": "Same train-cache 12 clips and four previously inspected local windows; GT interpolation is unavailable at inference and may be an unusual model condition. Windows are not independent clips; no full closed-loop or perceptual validation, no sealed holdout.",
    })
    print("PREPARED E117", OFFSETS, DOSES, flush=True)


def run() -> None:
    import torch
    from torch.utils.data._utils.collate import default_collate
    import run_v5_late_lr_pair as r

    p = frozen()
    assert not (OUT / "dose_outputs.npz").exists()
    began = time.perf_counter()
    calls = 0

    def status(stage: str, **extra) -> None:
        value = {"stage": stage, "seconds": time.perf_counter()-began,
                 "new_batched_calls": calls, **extra}
        write(OUT / "status.json", value)
        print(json.dumps(value), flush=True)

    def cap() -> None:
        assert time.perf_counter()-began < MAX_SECONDS, "Sampling time cap"
        assert torch.cuda.max_memory_allocated()/2**20 < MAX_MIB, "CUDA allocated cap"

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
        selected = read(E114 / "protocol.json")["selected_clips"]
        batches = {offset: default_collate([dataset[item["indices"][offset]] for item in selected])
                   for offset in OFFSETS}
        with np.load(E114 / "rollouts.npz", allow_pickle=False) as bank:
            archived, target = bank["generated"], bank["target"]
        with np.load(E115 / "paired_outputs.npz", allow_pickle=False) as bank:
            baseline = bank["output"][:, 0]
        with np.load(E116 / "oracle_outputs.npz", allow_pickle=False) as bank:
            full_face = bank["output"][:, 0]
        assert archived.shape == target.shape == (12, 16, 34, 192)
        assert baseline.shape == full_face.shape == (4, 12, 34, 192)
        for oi, offset in enumerate(OFFSETS):
            np.testing.assert_array_equal(target[:, offset],
                                          torch.cat((batches[offset]["pose_axis_angle"], batches[offset]["facial"]), -1).numpy())
            np.testing.assert_allclose(baseline[oi], archived[:, offset], rtol=0, atol=1e-5)
            np.testing.assert_array_equal(full_face[oi, :, :20, 141:], target[:, offset, :20, 141:])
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
                generated_history = torch.from_numpy(archived[:, offset-1, 10:30].copy()).to(opt.device)
                gt_history = torch.from_numpy(target[:, offset, :20].copy()).to(opt.device)
                mask = torch.zeros((12, 34, 192), dtype=torch.bool, device=opt.device)
                mask[:, :20] = True
                row = []
                for dose in DOSES:
                    cap()
                    r.seed(114000 + offset)
                    known = generated_history.clone()
                    known[..., 141:] = generated_history[..., 141:] + dose * (gt_history[..., 141:] - generated_history[..., 141:])
                    context = torch.zeros((12, 34, 192), device=opt.device)
                    context[:, :20] = known
                    condition = {"gt": context, "outpainting_mask": mask}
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
                    assert torch.equal(value[:, :20], known)
                    row.append(value.cpu().numpy())
                    status("DOSE", offset=offset, dose=dose)
                outputs.append(np.stack(row, axis=0))
        assert calls == 12 and r.nested_hash(trainer.encoder.state_dict()) == p["checkpoint"]["model_sha256"]
        result = np.stack(outputs, axis=0)
        assert result.shape == (4, 3, 12, 34, 192)
        np.savez_compressed(OUT / "dose_outputs.npz", output=result,
                            offsets=np.array(OFFSETS), doses=np.array(DOSES))
        cap()
        frozen()
        write(OUT / "run.json", {"status": "COMPLETE_PENDING_ANALYSIS", "new_batched_calls": calls,
                                 "model_unchanged": True, "parameter_updates": 0,
                                 "dose_outputs_sha256": digest(OUT / "dose_outputs.npz"),
                                 "wall_seconds": time.perf_counter()-began,
                                 "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20})
        status("COMPLETE_PENDING_ANALYSIS")
    except Exception as exc:
        status("STOPPED", error=repr(exc))
        write(OUT / "failure.json", {"error": repr(exc), "new_batched_calls": calls})
        raise


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
