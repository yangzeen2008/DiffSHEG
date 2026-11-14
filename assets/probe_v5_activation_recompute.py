"""Zero-update model-call rematerialization equivalence/memory probe."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

print("import: torch", flush=True)
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
print("import: dataset", flush=True)
class _ForbiddenCacheBuildLibrosa(ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise RuntimeError(f"Offline probe unexpectedly requested librosa.{name}")


sys.modules["librosa"] = _ForbiddenCacheBuildLibrosa("librosa")
try:
    from datasets.beat import BeatDataset
finally:
    del sys.modules["librosa"]
print("import: flow matching", flush=True)
from models.flow_matching import FlowMatching
print("import: transformer", flush=True)
from models.transformer import UniDiffuser
print("import: rotation contract", flush=True)
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "activation_recompute_equivalence_v2.json"
PILOT = "beat_FM_aa_principal_v5_temporalA_local_pilot_v1"
CACHE = "beat_4english_15_141_sync_v3_principal_v4"
CHECKPOINT = ROOT / "checkpoints/beat" / PILOT / "model/ckpt_e004.tar"
TRAIN_INDEX = 1000
STEPS = (1, 4, 8)
MEMORY_FRACTION = 0.65


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def timed_sample(call):
    torch.cuda.synchronize()
    started = time.perf_counter()
    output = call()
    torch.cuda.synchronize()
    return output, time.perf_counter() - started


def grad_stats(grads, prefix_grad):
    used = [value for value in grads if value is not None]
    assert len(used) == len(grads)
    assert all(torch.isfinite(value).all() and torch.count_nonzero(value) for value in used)
    assert prefix_grad is not None and torch.isfinite(prefix_grad).all()
    assert float(prefix_grad[:, :20].norm()) > 0
    assert not prefix_grad[:, 20:].any()
    return {"parameter_gradient_tensors": len(used),
            "known_prefix_gradient_norm": float(prefix_grad[:, :20].norm().detach().cpu())}


def relative_gradient_difference(reference, compared):
    numerator = sum(float(torch.sum((left.double() - right.double()) ** 2))
                    for left, right in zip(reference, compared))
    denominator = sum(float(torch.sum(left.double() ** 2)) for left in reference)
    return (numerator / max(denominator, 1e-24)) ** 0.5


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    print("probe: startup", flush=True)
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
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device=device)
    expected_hash = json.loads((BASE / "generated_history_screen/protocol.json").read_text(encoding="utf-8"))[
        "checkpoint_sha256"]
    print("probe: hashing checkpoint", flush=True)
    assert file_hash(CHECKPOINT) == expected_hash
    print("probe: loading checkpoint and dataset", flush=True)
    source = torch.load(CHECKPOINT, map_location="cpu")
    validate_training_logic_checkpoint(source["config"])
    opt = SimpleNamespace(**source["config"])
    assert (opt.n_poses, opt.stride, opt.fm_prefix_frames, opt.fm_future_lookahead_frames) == (34, 10, 20, 4)
    assert (opt.fm_solver, opt.fm_sample_steps) == ("rk4", 50)
    assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg,
            opt.fm_rotation_smoothing_strength) == (0, 0, 0)
    opt.device, opt.mode, opt.is_train, opt.resume = device, "test", False, False
    opt.mean_pose_path = str(ROOT / "data/BEAT/beat_cache" / CACHE / "train") + "/"
    opt.train_data_path = opt.mean_pose_path
    opt.new_cache = opt.rebuild_motion_cache = False
    train = BeatDataset(opt, "train", build_cache=False)
    assert len(train) == 38468
    assert validate_axis_angle_stats(opt.train_data_path) == opt.axis_angle_stats_id
    row = train[TRAIN_INDEX]
    print("probe: dataset row ready", flush=True)
    motion = torch.cat((row["pose_axis_angle"], row["facial"]), dim=-1).unsqueeze(0).to(device)
    assert motion.shape == (1, 34, 192)
    audio = row["aud_feat"].unsqueeze(0).to(device)
    hubert = row["pretrain_aud_feat"].unsqueeze(0).to(device)
    assert audio.shape == (1, 34, 128) and hubert.shape == (1, 34, 1024)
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
    print("probe: model ready", flush=True)
    del source
    parameters = tuple(model.parameters())
    assert len(parameters) == 552 and all(parameter.requires_grad for parameter in parameters)
    initial_state = state_hash(model)
    sampler = FlowMatching(opt)
    assert hasattr(type(sampler).sample_with_inpaint, "__wrapped__")
    mode_flags = ("expression_only", "expCondition_gesture_only", "gesture_only")
    baseline_flags = {name: getattr(opt, name) for name in mode_flags}
    assert baseline_flags == {"expression_only": False,
                              "expCondition_gesture_only": None,
                              "gesture_only": False}, baseline_flags

    def restore_mode_flags():
        for name, value in baseline_flags.items():
            setattr(opt, name, value)

    def rematerialized_model(x, timesteps, **model_kwargs):
        prefix_gt = model_kwargs["y"]["gt"]

        def velocity(state, explicit_gt):
            local_kwargs = dict(model_kwargs)
            local_y = dict(local_kwargs["y"])
            local_y["gt"] = explicit_gt
            local_kwargs["y"] = local_y
            # Non-reentrant checkpoint may stop replay before UniDiffuser.forward
            # reaches its own mutable opt flag resets. Keep every call isolated.
            restore_mode_flags()
            try:
                return model(state, timesteps=timesteps, **local_kwargs)
            finally:
                restore_mode_flags()

        return checkpoint(velocity, x, prefix_gt, use_reentrant=False,
                          preserve_rng_state=True)

    baseline_allocated = torch.cuda.memory_allocated(device)
    cap_bytes = int(total_bytes * MEMORY_FRACTION)
    rows = []
    status = "PASS_BOUNDED_REMATERIALIZATION_EQUIVALENCE"
    for index, steps in enumerate(STEPS):
        print(f"probe: {steps} step ordinary forward/backward", flush=True)
        sampler.sample_steps = steps
        torch.manual_seed(921744 + steps)
        random_state = torch.cuda.get_rng_state(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.enable_grad():
            reference, ordinary_forward_seconds = timed_sample(lambda:
                type(sampler).sample_with_inpaint.__wrapped__(
                    sampler, model, motion.shape, kwargs, prefix,
                    progress=False, device=device))
            assert reference.requires_grad and torch.equal(reference[mask], known[mask])
            reference_cpu = reference.detach().cpu()
            ordinary_objective = reference[:, 20:30, :].square().mean()
            torch.cuda.synchronize()
            backward_started = time.perf_counter()
            ordinary_all_grads = torch.autograd.grad(
                ordinary_objective, (*parameters, known), allow_unused=True)
        torch.cuda.synchronize()
        ordinary_autograd_seconds = time.perf_counter() - backward_started
        ordinary_grad_stats = grad_stats(ordinary_all_grads[:-1], ordinary_all_grads[-1])
        print(f"probe: {steps} step ordinary gradient ready", flush=True)
        assert {name: getattr(opt, name) for name in mode_flags} == baseline_flags
        ordinary_peak = torch.cuda.max_memory_allocated(device)
        ordinary_reserved = torch.cuda.max_memory_reserved(device)
        reference_grads_cpu = [value.detach().cpu() for value in ordinary_all_grads[:-1]]
        reference_prefix_cpu = ordinary_all_grads[-1].detach().cpu()
        del reference, ordinary_objective, ordinary_all_grads
        torch.cuda.empty_cache()
        torch.cuda.set_rng_state(random_state, device)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            print(f"probe: {steps} step checkpointed forward/backward", flush=True)
            with torch.enable_grad():
                rematerialized, remat_forward_seconds = timed_sample(lambda:
                    type(sampler).sample_with_inpaint.__wrapped__(
                        sampler, rematerialized_model, motion.shape, kwargs, prefix,
                        progress=False, device=device))
                assert rematerialized.requires_grad and torch.equal(rematerialized[mask], known[mask])
                output_max_abs = float((rematerialized.detach().cpu() - reference_cpu).abs().max())
                assert output_max_abs <= 1e-5, output_max_abs
                remat_objective = rematerialized[:, 20:30, :].square().mean()
                torch.cuda.synchronize()
                backward_started = time.perf_counter()
                remat_all_grads = torch.autograd.grad(
                    remat_objective, (*parameters, known), allow_unused=True)
            torch.cuda.synchronize()
            remat_autograd_seconds = time.perf_counter() - backward_started
            remat_grad_stats = grad_stats(remat_all_grads[:-1], remat_all_grads[-1])
            print(f"probe: {steps} step checkpointed gradient ready", flush=True)
            assert {name: getattr(opt, name) for name in mode_flags} == baseline_flags
            remat_peak = torch.cuda.max_memory_allocated(device)
            remat_reserved = torch.cuda.max_memory_reserved(device)
            remat_grads_cpu = [value.detach().cpu() for value in remat_all_grads[:-1]]
            remat_prefix_cpu = remat_all_grads[-1].detach().cpu()
            parameter_gradient_relative_l2 = relative_gradient_difference(
                reference_grads_cpu, remat_grads_cpu)
            prefix_gradient_relative_l2 = relative_gradient_difference(
                [reference_prefix_cpu], [remat_prefix_cpu])
            assert parameter_gradient_relative_l2 <= 1e-4
            assert prefix_gradient_relative_l2 <= 1e-4
            assert all(parameter.grad is None for parameter in parameters)
            reduction = (ordinary_peak - remat_peak) / ordinary_peak
            rows.append({"rk4_steps": steps, "model_calls_per_sample": 4 * steps,
                         "output_max_abs_diff": output_max_abs,
                         "parameter_gradient_relative_l2": parameter_gradient_relative_l2,
                         "prefix_gradient_relative_l2": prefix_gradient_relative_l2,
                         "ordinary_gradient": ordinary_grad_stats,
                         "rematerialized_gradient": remat_grad_stats,
                         "ordinary_peak_allocated_mib": ordinary_peak / 1024**2,
                         "rematerialized_peak_allocated_mib": remat_peak / 1024**2,
                         "ordinary_peak_reserved_mib": ordinary_reserved / 1024**2,
                         "rematerialized_peak_reserved_mib": remat_reserved / 1024**2,
                         "allocated_reduction_fraction": reduction,
                         "ordinary_forward_seconds": ordinary_forward_seconds,
                         "ordinary_autograd_seconds": ordinary_autograd_seconds,
                         "rematerialized_forward_seconds": remat_forward_seconds,
                         "rematerialized_autograd_seconds": remat_autograd_seconds})
            del rematerialized, remat_objective, remat_all_grads, remat_grads_cpu, remat_prefix_cpu
            del reference_grads_cpu, reference_prefix_cpu
            torch.cuda.empty_cache()
        except torch.OutOfMemoryError:
            status = f"STOPPED_ON_CUDA_OOM_AT_{steps}_STEPS"
            torch.cuda.empty_cache()
            break
        if steps == 4 and reduction < 0.10:
            status = "STOPPED_NO_TEN_PERCENT_MEMORY_REDUCTION_AT_4_STEPS"
            break
        if index + 1 < len(STEPS):
            next_steps = STEPS[index + 1]
            projected = baseline_allocated + (max(ordinary_peak, remat_peak) - baseline_allocated) * next_steps / steps
            if projected + 1024**3 > cap_bytes:
                status = f"STOPPED_BEFORE_{next_steps}_STEPS_MEMORY_GATE"
                break
    assert rows
    assert state_hash(model) == initial_state
    assert file_hash(CHECKPOINT) == expected_hash
    result = {"status": status, "checkpoint_sha256": expected_hash,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "model_state_sha256": initial_state, "train_index": TRAIN_INDEX,
              "gpu_name": torch.cuda.get_device_name(device),
              "initial_free_mib": free_bytes / 1024**2,
              "total_mib": total_bytes / 1024**2,
              "process_memory_fraction": MEMORY_FRACTION,
              "rematerialization": "torch.utils.checkpoint, use_reentrant=False, preserve_rng_state=True, per velocity model call; exception-safe mutable mode flag restoration",
              "dataset_import": "probe-only fail-closed librosa guard; build_cache=False existing train cache",
              "objective": "probe-only squared 192-D output on committed frames 20:30",
              "rows": rows, "validation_rows_read": 0,
              "optimizer_instantiated": False, "optimizer_step_called": False,
              "weights_unchanged": True,
              "limitations": ["One train continuation window and one temporary squared-output objective.",
                              "Activation rematerialization equality at up to eight steps is not RK4/50 or four-window proof.",
                              "No Adam moments or batch>1 memory included."]}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "rows")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
