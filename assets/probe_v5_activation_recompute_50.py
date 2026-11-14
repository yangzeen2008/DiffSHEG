"""One-window RK4/50 rematerialization resource gate; zero optimizer updates."""

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import probe_v5_activation_recompute as core


OUT = core.BASE / "activation_recompute_50_step_gate.json"
PREDECESSOR = core.BASE / "activation_recompute_equivalence_v3_16_32.json"
STEPS = 50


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
        raise RuntimeError("CUDA required")
    device = torch.device("cuda:0")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if free_bytes < 8 * 1024**3:
        raise RuntimeError("Less than 8 GiB free; defer probe")
    torch.cuda.set_per_process_memory_fraction(core.MEMORY_FRACTION, device=device)
    predecessor = json.loads(PREDECESSOR.read_text(encoding="utf-8"))
    assert predecessor["status"] == "PASS_BOUNDED_REMATERIALIZATION_EQUIVALENCE"
    low, high = predecessor["rows"]
    assert (low["rk4_steps"], high["rk4_steps"]) == (16, 32)
    projected_mib = high["rematerialized_peak_allocated_mib"] + (
        high["rematerialized_peak_allocated_mib"] - low["rematerialized_peak_allocated_mib"]
    ) * (STEPS - 32) / 16
    cap_mib = total_bytes * core.MEMORY_FRACTION / 1024**2
    if projected_mib + 1024 >= cap_mib:
        raise RuntimeError("Projected 50-step remat peak lacks 1024 MiB cap margin")

    expected_hash = json.loads((core.BASE / "generated_history_screen/protocol.json").read_text(
        encoding="utf-8"))["checkpoint_sha256"]
    assert core.file_hash(core.CHECKPOINT) == expected_hash == predecessor["checkpoint_sha256"]
    source = torch.load(core.CHECKPOINT, map_location="cpu")
    core.validate_training_logic_checkpoint(source["config"])
    opt = SimpleNamespace(**source["config"])
    assert (opt.n_poses, opt.stride, opt.fm_prefix_frames,
            opt.fm_future_lookahead_frames) == (34, 10, 20, 4)
    assert (opt.fm_solver, opt.fm_sample_steps) == ("rk4", 50)
    assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg,
            opt.fm_rotation_smoothing_strength) == (0, 0, 0)
    opt.device, opt.mode, opt.is_train, opt.resume = device, "test", False, False
    opt.mean_pose_path = str(core.ROOT / "data/BEAT/beat_cache" / core.CACHE / "train") + "/"
    opt.train_data_path = opt.mean_pose_path
    opt.new_cache = opt.rebuild_motion_cache = False
    train = core.BeatDataset(opt, "train", build_cache=False)
    assert len(train) == 38468
    assert core.validate_axis_angle_stats(opt.train_data_path) == opt.axis_angle_stats_id
    row = train[core.TRAIN_INDEX]
    motion = torch.cat((row["pose_axis_angle"], row["facial"]), dim=-1).unsqueeze(0).to(device)
    audio = row["aud_feat"].unsqueeze(0).to(device)
    hubert = row["pretrain_aud_feat"].unsqueeze(0).to(device)
    speaker = F.one_hot(row["id"].long().reshape(-1), num_classes=opt.speaker_dim).float().to(device)
    assert motion.shape == (1, 34, 192)
    assert audio.shape == (1, 34, 128) and hubert.shape == (1, 34, 1024)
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
    model = core.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                             aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                             num_frames=opt.n_poses, num_layers=opt.num_layers,
                             latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                             no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source["encoder"], strict=True)
    model.to(device).eval()
    del source
    parameters = tuple(model.parameters())
    assert len(parameters) == 552 and all(parameter.requires_grad for parameter in parameters)
    initial_state = core.state_hash(model)
    sampler = core.FlowMatching(opt)
    sampler.sample_steps = STEPS
    assert hasattr(type(sampler).sample_with_inpaint, "__wrapped__")
    mode_flags = ("expression_only", "expCondition_gesture_only", "gesture_only")
    baseline_flags = {name: getattr(opt, name) for name in mode_flags}
    assert baseline_flags == {"expression_only": False,
                              "expCondition_gesture_only": None,
                              "gesture_only": False}

    def restore_flags():
        for name, value in baseline_flags.items():
            setattr(opt, name, value)

    def rematerialized_model(x, timesteps, **model_kwargs):
        prefix_gt = model_kwargs["y"]["gt"]

        def velocity(state, explicit_gt):
            local_kwargs = dict(model_kwargs)
            local_y = dict(local_kwargs["y"])
            local_y["gt"] = explicit_gt
            local_kwargs["y"] = local_y
            restore_flags()
            try:
                return model(state, timesteps=timesteps, **local_kwargs)
            finally:
                restore_flags()

        return checkpoint(velocity, x, prefix_gt, use_reentrant=False,
                          preserve_rng_state=True)

    torch.manual_seed(921744 + STEPS)
    rng = torch.cuda.get_rng_state(device)
    torch.cuda.synchronize()
    started = time.perf_counter()
    original = sampler.sample_with_inpaint(model, motion.shape, kwargs, prefix,
                                           progress=False, device=device)
    torch.cuda.synchronize()
    original_forward_seconds = time.perf_counter() - started
    assert torch.equal(original[mask], known[mask])
    original_cpu = original.detach().cpu()
    del original
    assert {name: getattr(opt, name) for name in mode_flags} == baseline_flags
    torch.cuda.empty_cache()
    torch.cuda.set_rng_state(rng, device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.enable_grad():
        torch.cuda.synchronize()
        started = time.perf_counter()
        remat = type(sampler).sample_with_inpaint.__wrapped__(
            sampler, rematerialized_model, motion.shape, kwargs, prefix,
            progress=False, device=device)
        torch.cuda.synchronize()
        remat_forward_seconds = time.perf_counter() - started
        assert remat.requires_grad and torch.equal(remat[mask], known[mask])
        output_max_abs = float((remat.detach().cpu() - original_cpu).abs().max())
        assert output_max_abs <= 1e-5, output_max_abs
        objective = remat[:, 20:30, :].square().mean()
        torch.cuda.synchronize()
        started = time.perf_counter()
        gradients = torch.autograd.grad(objective, (*parameters, known), allow_unused=True)
    torch.cuda.synchronize()
    remat_autograd_seconds = time.perf_counter() - started
    gradient_stats = core.grad_stats(gradients[:-1], gradients[-1])
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    assert {name: getattr(opt, name) for name in mode_flags} == baseline_flags
    assert all(parameter.grad is None for parameter in parameters)
    assert core.state_hash(model) == initial_state
    assert core.file_hash(core.CHECKPOINT) == expected_hash
    result = {
        "status": "PASS_BOUNDED_50_STEP_REMATERIALIZED_GRAPH",
        "checkpoint_sha256": expected_hash,
        "predecessor_sha256": core.file_hash(PREDECESSOR),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "core_probe_sha256": core.file_hash(Path(core.__file__)),
        "model_state_sha256": initial_state,
        "train_index": core.TRAIN_INDEX,
        "gpu_name": torch.cuda.get_device_name(device),
        "initial_free_mib": free_bytes / 1024**2,
        "total_mib": total_bytes / 1024**2,
        "process_memory_fraction": core.MEMORY_FRACTION,
        "projected_remat_peak_mib_from_16_32": projected_mib,
        "rk4_steps": STEPS,
        "model_calls_per_sample": 4 * STEPS,
        "output_max_abs_diff_from_original_no_grad": output_max_abs,
        "rematerialized_gradient": gradient_stats,
        "rematerialized_peak_allocated_mib": peak_allocated / 1024**2,
        "rematerialized_peak_reserved_mib": peak_reserved / 1024**2,
        "original_no_grad_forward_seconds": original_forward_seconds,
        "rematerialized_forward_seconds": remat_forward_seconds,
        "rematerialized_autograd_seconds": remat_autograd_seconds,
        "validation_rows_read": 0,
        "optimizer_instantiated": False,
        "optimizer_step_called": False,
        "weights_unchanged": True,
        "dataset_import": "probe-only fail-closed librosa guard; build_cache=False existing train cache",
        "limitations": [
            "No ordinary 50-step differentiable graph or gradient equivalence comparison.",
            "One train continuation window and temporary squared-output objective only.",
            "No Adam moments, batch>1, four-window graph, or naturalness evaluation.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
