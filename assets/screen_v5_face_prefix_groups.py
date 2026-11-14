"""E118: fixed GT brow5 versus other46 facial-history counterfactuals."""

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
E117 = BASE / "face_prefix_dose_v1"
OUT = BASE / "face_prefix_groups_v1"
CONFIG = BASE / "late_lr_pair_v1/config.json"
OFFSETS = (1, 5, 10, 15)
CONDITIONS = ("gt_brow5", "gt_other46")
MAX_SECONDS = 190
MAX_MIB = 2500


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def frozen() -> dict:
    p = read(OUT / "protocol.json")
    for field in ("source_hashes", "input_hashes"):
        for relative, expected in p[field].items():
            assert digest(ROOT / relative) == expected, f"Drift: {relative}"
    assert digest(Path(p["checkpoint"]["path"])) == p["checkpoint"]["sha256"]
    return p


def prepare() -> None:
    assert not OUT.exists(), "Preserve evidence; no overwrite"
    prior = read(E117 / "protocol.json")
    assert prior["experiment"] == "E117"
    assert read(E117 / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    assert read(E117 / "verification.json")["status"] == "PASS"
    inputs = [E114 / name for name in ("protocol.json", "run.json", "rollouts.npz")]
    inputs += [E115 / name for name in ("protocol.json", "paired_outputs.npz", "completion.json")]
    inputs += [E116 / name for name in ("protocol.json", "oracle_outputs.npz", "completion.json")]
    inputs += [E117 / name for name in ("protocol.json", "summary.json", "verification.json", "completion.json")]
    inputs += [CONFIG]
    sources = {**prior["source_hashes"], "assets/screen_v5_face_prefix_groups.py": digest(Path(__file__))}
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E118",
        "question": "On E117 fixed windows, does GT brow5 history or the remaining GT facial-history46 produce the matched brow gains and clip amplitude regressions?",
        "checkpoint": prior["checkpoint"], "source_hashes": sources,
        "input_hashes": {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        "offsets": OFFSETS, "new_conditions": CONDITIONS,
        "interventions": "Keep original generated known20 pose141 and entire face51 except: gt_brow5 replaces face channels141:146; gt_other46 replaces channels146:192. Full known mask, audio, speaker and RNG seed114000+offset are fixed. Each local window uses original archived previous output; no intervention feedback. Reuse E115 dose0 and E116 GT-face51 endpoints.",
        "metrics": "Reuse E117 physical brow5 commit RMSE, mean bias, centered amplitude, matched entry20:22 and interior23:29 third-difference errors, SO3 GT error, per clip/window; compare each intervention with baseline and full GT-face. Report non-additive future output residual; no causal-share percentages. Analyze amplitude regression clips separately.",
        "diagnostic_gate": "For a component to warrant future inference-visible estimator study, pooled brow RMSE and matched entry/interior jerk errors must all fall versus baseline; every clip amplitude ratio must be no farther from1; mean SO3 GT error cannot worsen. GT component histories themselves are never deployable.",
        "budget": {"new_batched_calls": 8, "max_sampling_seconds": MAX_SECONDS,
                   "max_cuda_allocated_mib": MAX_MIB, "min_free_cuda_gib": 4, "main_model_updates": 0},
        "limits": "Repeated use of the same 12 model-train-cache clips and four previously inspected local windows per clip; complements older E097 brow/blink intervention on other windows. Oracle GT histories are unavailable at inference, no full closed loop, sealed holdout, visual quality or training.",
    })
    print("PREPARED E118", OFFSETS, CONDITIONS, flush=True)


def run() -> None:
    import torch
    from torch.utils.data._utils.collate import default_collate
    import run_v5_late_lr_pair as r

    p = frozen()
    assert not (OUT / "component_outputs.npz").exists()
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
            np.testing.assert_array_equal(target[:, offset], torch.cat(
                (batches[offset]["pose_axis_angle"], batches[offset]["facial"]), -1).numpy())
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
                for name in CONDITIONS:
                    cap()
                    r.seed(114000+offset)
                    known = generated_history.clone()
                    selected_channels = slice(141, 146) if name == "gt_brow5" else slice(146, 192)
                    known[..., selected_channels] = gt_history[..., selected_channels]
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
                    status("COMPONENT", offset=offset, condition=name)
                outputs.append(np.stack(row, axis=0))
        assert calls == 8 and r.nested_hash(trainer.encoder.state_dict()) == p["checkpoint"]["model_sha256"]
        result = np.stack(outputs, axis=0)
        assert result.shape == (4, 2, 12, 34, 192)
        np.savez_compressed(OUT / "component_outputs.npz", output=result, offsets=np.array(OFFSETS),
                            conditions=np.array(CONDITIONS))
        cap()
        frozen()
        write(OUT / "run.json", {"status": "COMPLETE_PENDING_ANALYSIS", "new_batched_calls": calls,
                                 "model_unchanged": True, "parameter_updates": 0,
                                 "component_outputs_sha256": digest(OUT / "component_outputs.npz"),
                                 "wall_seconds": time.perf_counter()-began,
                                 "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20})
        status("COMPLETE_PENDING_ANALYSIS")
    except Exception as exc:
        status("STOPPED", error=repr(exc))
        write(OUT / "failure.json", {"error": repr(exc), "new_batched_calls": calls})
        raise


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
