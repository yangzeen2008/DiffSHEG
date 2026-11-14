"""Bounded, zero-update RK4 sampler graph/memory probe on one train window."""

import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from probe_local_v5_gradients import FlowMatching, UniDiffuser, file_hash, state_hash
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


ROOT = pilot.ROOT
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "differentiable_sampler_microprobe_v2.json"
CHECKPOINT = ROOT / "checkpoints/beat" / pilot.PILOT / "model/ckpt_e004.tar"
TRAIN_INDEX = 1000
STEPS = (1, 2, 4)
MEMORY_FRACTION = 0.65


def timed_sample(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = call()
    torch.cuda.synchronize()
    return output, time.perf_counter() - start


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("A local CUDA device is required")
    device = torch.device("cuda:0")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if free_bytes < 8 * 1024**3:
        raise RuntimeError("Less than 8 GiB free; do not start the probe")
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device=device)
    bound = json.loads((BASE / "generated_history_screen/protocol.json").read_text(encoding="utf-8"))
    expected_hash = bound["checkpoint_sha256"]
    assert file_hash(CHECKPOINT) == expected_hash
    source = torch.load(CHECKPOINT, map_location="cpu")
    validate_training_logic_checkpoint(source["config"])
    opt = SimpleNamespace(**source["config"])
    assert (opt.n_poses, opt.stride, opt.fm_prefix_frames, opt.fm_future_lookahead_frames) == (34, 10, 20, 4)
    assert (opt.fm_solver, opt.fm_sample_steps) == ("rk4", 50)
    assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg,
            opt.fm_rotation_smoothing_strength) == (0, 0, 0)
    opt.device, opt.mode, opt.is_train, opt.resume = device, "test", False, False
    opt.mean_pose_path = str(ROOT / "data/BEAT/beat_cache" / pilot.CACHE / "train") + "/"
    opt.train_data_path = opt.mean_pose_path
    opt.new_cache = opt.rebuild_motion_cache = False
    train = BeatDataset(opt, "train", build_cache=False)
    assert len(train) == 38468
    assert validate_axis_angle_stats(opt.train_data_path) == opt.axis_angle_stats_id
    row = train[TRAIN_INDEX]
    assert row["aud_feat"].shape == (34, 128)
    assert row["pretrain_aud_feat"].shape == (34, 1024)
    motion = torch.cat((row["pose_axis_angle"], row["facial"]), dim=-1).unsqueeze(0).to(device)
    audio = row["aud_feat"].unsqueeze(0).to(device)
    hubert = row["pretrain_aud_feat"].unsqueeze(0).to(device)
    speaker = F.one_hot(row["id"].long().reshape(-1), num_classes=opt.speaker_dim).float().to(device)
    mask = torch.zeros_like(motion, dtype=torch.bool)
    mask[:, :20] = True
    known = torch.zeros_like(motion)
    known[:, :20] = motion[:, :20]
    known = known.detach().requires_grad_(True)
    prefix = {"gt": known, "outpainting_mask": mask}
    kwargs = {"audio_emb": audio, "person_id": speaker,
              "length": torch.tensor([34], device=device, dtype=torch.long),
              "add_cond": {"pretrain_aud_feat": hubert}, "pe_type": opt.PE, "y": prefix}
    torch.manual_seed(2468)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                        num_frames=opt.n_poses, num_layers=opt.num_layers,
                        latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                        no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source["encoder"], strict=True)
    model.to(device).eval()
    del source
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    active = dict(model.named_parameters())["encoder_ges.out.weight"]
    active.requires_grad_(True)
    initial_state = state_hash(model)
    sampler = FlowMatching(opt)
    assert hasattr(type(sampler).sample_with_inpaint, "__wrapped__")
    plain_sampler = sampler.sample_with_inpaint
    grad_sampler = type(sampler).sample_with_inpaint.__wrapped__
    baseline_allocated = torch.cuda.memory_allocated(device)
    cap_bytes = int(total_bytes * MEMORY_FRACTION)
    rows = []
    status = "PASS_BOUNDED_PROBE"
    for index, steps in enumerate(STEPS):
        sampler.sample_steps = steps
        torch.manual_seed(921744 + steps)
        random_state = torch.cuda.get_rng_state(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            plain, plain_seconds = timed_sample(lambda: plain_sampler(
                model, motion.shape, kwargs, prefix, progress=False, device=device))
        assert not plain.requires_grad
        assert torch.equal(plain[mask], known[mask])
        plain_cpu = plain.detach().cpu()
        del plain
        torch.cuda.set_rng_state(random_state, device)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            with torch.enable_grad():
                generated, grad_seconds = timed_sample(lambda: grad_sampler(
                    sampler, model, motion.shape, kwargs, prefix,
                    progress=False, device=device))
                assert generated.requires_grad
                assert torch.equal(generated[mask], known[mask])
                max_abs = float((generated.detach().cpu() - plain_cpu).abs().max())
                assert max_abs <= 1e-5, max_abs
                objective = generated[:, 20:30, :141].square().mean()
                torch.cuda.synchronize()
                backward_start = time.perf_counter()
                grads, prefix_grad = torch.autograd.grad(objective, (active, known))
            torch.cuda.synchronize()
            backward_seconds = time.perf_counter() - backward_start
            peak_allocated = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
            assert torch.isfinite(grads).all() and torch.isfinite(prefix_grad).all()
            parameter_norm = float(grads.norm().detach().cpu())
            prefix_norm = float(prefix_grad[:, :20].norm().detach().cpu())
            assert parameter_norm > 0 and prefix_norm > 0
            assert not prefix_grad[:, 20:].any()
            assert all(parameter.grad is None for parameter in model.parameters())
            rows.append({"rk4_steps": steps, "model_calls_per_sample": 4 * steps,
                         "output_max_abs_diff": max_abs,
                         "selected_parameter_gradient_norm": parameter_norm,
                         "known_prefix_gradient_norm": prefix_norm,
                         "plain_seconds": plain_seconds, "grad_forward_seconds": grad_seconds,
                         "autograd_seconds": backward_seconds,
                         "peak_allocated_mib": peak_allocated / 1024**2,
                         "peak_reserved_mib": peak_reserved / 1024**2})
            del generated, objective, grads, prefix_grad
            torch.cuda.empty_cache()
        except torch.OutOfMemoryError:
            status = f"STOPPED_ON_CUDA_OOM_AT_{steps}_STEPS"
            torch.cuda.empty_cache()
            break
        if index + 1 < len(STEPS):
            next_steps = STEPS[index + 1]
            estimated = baseline_allocated + (peak_allocated - baseline_allocated) * next_steps / steps
            if estimated + 1024**3 > cap_bytes:
                status = f"STOPPED_BEFORE_{next_steps}_STEPS_MEMORY_GATE"
                break
    assert rows, "No step completed"
    assert state_hash(model) == initial_state
    assert file_hash(CHECKPOINT) == expected_hash
    result = {"status": status, "checkpoint_sha256": expected_hash,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "model_state_sha256": initial_state, "train_index": TRAIN_INDEX,
              "gpu_name": torch.cuda.get_device_name(device),
              "initial_free_mib": free_bytes / 1024**2,
              "total_mib": total_bytes / 1024**2,
              "process_memory_fraction": MEMORY_FRACTION,
              "parameter_gradient_scope": "encoder_ges.out.weight only; all other parameters frozen",
              "objective": "probe-only mean squared normalized gesture output on committed frames 20:30",
              "rows": rows, "validation_rows_read": 0, "optimizer_instantiated": False,
              "optimizer_step_called": False, "weights_unchanged": True,
              "limitations": ["Conditioned train continuation, not a free first window or quality measurement.",
                              "One active output-layer weight understates full-parameter training memory.",
                              "One to four steps does not establish RK4/50 feasibility or four-window BPTT."]}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("status", "train_index", "gpu_name", "initial_free_mib", "rows")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
