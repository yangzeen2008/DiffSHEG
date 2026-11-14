"""E116: separate face and pose GT-prefix oracle interventions on fixed windows."""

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
OUT = BASE / "prefix_oracle_groups_v1"
CONFIG = BASE / "late_lr_pair_v1/config.json"
OFFSETS = (1, 5, 10, 15)
CONDITIONS = ("gt_face", "gt_pose", "gt_all")
MAX_SECONDS = 270
MAX_MIB = 2500


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def frozen() -> dict:
    p = read(OUT / "protocol.json")
    for field in ("source_hashes", "input_hashes"):
        for rel, expected in p[field].items():
            assert digest(ROOT / rel) == expected, f"Drift: {rel}"
    assert digest(Path(p["checkpoint"]["path"])) == p["checkpoint"]["sha256"]
    return p


def prepare() -> None:
    assert not OUT.exists(), "Preserve evidence; no overwrite"
    first = read(E114 / "protocol.json")
    second = read(E115 / "protocol.json")
    assert first["experiment"] == "E114" and second["experiment"] == "E115"
    assert read(E115 / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    assert read(E115 / "verification.json")["status"] == "PASS"
    assert tuple(second["offsets"]) == OFFSETS
    inputs = [E114 / name for name in ("protocol.json", "run.json", "rollouts.npz")]
    inputs += [E115 / name for name in ("protocol.json", "run.json", "paired_outputs.npz", "verification.json", "completion.json")]
    inputs += [CONFIG]
    sources = {**second["source_hashes"], "assets/screen_v5_prefix_oracle_groups.py": digest(Path(__file__))}
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E116",
        "question": "With the model/audio/RNG fixed, does replacing the generated known prefix by aligned GT face, GT pose, or both materially change future brow jerk/fidelity and full-body SO(3) fidelity?",
        "checkpoint": first["checkpoint"],
        "source_hashes": sources,
        "input_hashes": {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        "offsets": OFFSETS,
        "conditions": CONDITIONS,
        "baseline": "Reuse E115's four 50-step batch outputs, each verified to replay E114 within normalized atol1e-5, with identical seeds114000+offset and E114 archived previous-window generated prefix.",
        "interventions": "Known20 frame channels0:141 are pose,141:192 expression. gt_face replaces only known expression channels with current window GT frames0:20; gt_pose replaces only known pose channels; gt_all replaces all192. Unknown future stays zero in condition. Same full mask, audio, speaker and RNG. Every window uses original archived previous output, not any intervention output.",
        "metrics": "For each condition on 12 train-cache clips x4 windows: physical brow5 committed RMSE, mean bias, centered amplitude, matched entry20:22 and interior23:29 third-difference error and ratio, other187 normalized RMSE, 47-joint SO(3) GT angle. Entry includes the condition's own prefix and therefore is conditional boundary compatibility, not a deployed seam. Preserve per-clip/per-window data and paired improvement counts; report nonlinear response without assigning additive causal shares.",
        "diagnostic_gate": "A condition is only mechanism evidence if it improves both brow matched entry/interior jerk error and brow RMSE while preserving within-window amplitude and 47-joint SO(3) GT error. GT prefixes are unavailable at deployment: even passing cannot authorize production, training, or a postprocessor.",
        "budget": {"new_batched_calls": len(OFFSETS)*len(CONDITIONS),
                   "max_sampling_seconds": MAX_SECONDS, "max_allocated_mib": MAX_MIB,
                   "min_free_cuda_gib": 4, "main_model_updates": 0},
        "limits": "Same new train-cache clips the FM trained on; only four fixed local windows per clip, no intervention feedback. No sealed holdout. Different prefix conditions are oracle counterfactuals, not inference-available methods or full-trajectory repairs.",
    })
    print("PREPARED E116", OFFSETS, CONDITIONS, flush=True)


def run() -> None:
    import torch
    from torch.utils.data._utils.collate import default_collate
    import run_v5_late_lr_pair as r

    p = frozen()
    assert not (OUT / "oracle_outputs.npz").exists()
    began = time.perf_counter()
    calls = 0

    def status(stage: str, **extra) -> None:
        record = {"stage": stage, "seconds": time.perf_counter()-began,
                  "new_batched_calls": calls, **extra}
        write(OUT / "status.json", record)
        print(json.dumps(record), flush=True)

    def cap() -> None:
        assert time.perf_counter()-began < MAX_SECONDS, "Sampling wall cap"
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
            archived = bank["generated"]
            target = bank["target"]
        with np.load(E115 / "paired_outputs.npz", allow_pickle=False) as bank:
            baseline = bank["output"][:, 0]
            np.testing.assert_array_equal(bank["offsets"], OFFSETS)
            np.testing.assert_array_equal(bank["steps"], (50, 25, 100))
        assert archived.shape == target.shape == (12, 16, 34, 192)
        assert baseline.shape == (4, 12, 34, 192)
        for oi, offset in enumerate(OFFSETS):
            batch = batches[offset]
            np.testing.assert_array_equal(target[:, offset],
                                          torch.cat((batch["pose_axis_angle"], batch["facial"]), -1).numpy())
            np.testing.assert_allclose(baseline[oi], archived[:, offset], rtol=0, atol=1e-5)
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
                for condition_name in CONDITIONS:
                    cap()
                    r.seed(114000 + offset)
                    known = generated_history.clone()
                    if condition_name in ("gt_face", "gt_all"):
                        known[..., 141:192] = gt_history[..., 141:192]
                    if condition_name in ("gt_pose", "gt_all"):
                        known[..., :141] = gt_history[..., :141]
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
                    status("ORACLE", offset=offset, condition=condition_name)
                outputs.append(np.stack(row, axis=0))
        assert calls == 12 and r.nested_hash(trainer.encoder.state_dict()) == p["checkpoint"]["model_sha256"]
        result = np.stack(outputs, axis=0)
        assert result.shape == (4, 3, 12, 34, 192)
        np.savez_compressed(OUT / "oracle_outputs.npz", output=result, offsets=np.array(OFFSETS),
                            conditions=np.array(CONDITIONS))
        cap()
        frozen()
        write(OUT / "run.json", {"status": "COMPLETE_PENDING_ANALYSIS",
                                 "new_batched_calls": calls, "parameter_updates": 0,
                                 "model_unchanged": True,
                                 "oracle_outputs_sha256": digest(OUT / "oracle_outputs.npz"),
                                 "wall_seconds": time.perf_counter()-began,
                                 "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20})
        status("COMPLETE_PENDING_ANALYSIS")
    except Exception as exc:
        status("STOPPED", error=repr(exc))
        write(OUT / "failure.json", {"error": repr(exc), "new_batched_calls": calls})
        raise


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
