"""Before/after zero-update UniDiffuser mode-state contract probe."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import probe_v5_activation_recompute as core


BASELINE = core.BASE / "mode_flag_contract_before.json"
AFTER = core.BASE / "mode_flag_contract_after.json"
FLAGS = ("expression_only", "expCondition_gesture_only", "gesture_only")


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def gradient_hash(parameters, gradients):
    digest = hashlib.sha256()
    for parameter, value in zip(parameters, gradients):
        assert value is not None and torch.isfinite(value).all()
        assert torch.count_nonzero(value)
        digest.update(tuple(parameter.shape).__repr__().encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def flags(opt):
    return {name: getattr(opt, name) for name in FLAGS}


def main(phase):
    destination = BASELINE if phase == "before" else AFTER
    if destination.exists():
        raise FileExistsError(f"Preserve existing evidence: {destination}")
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
    torch.cuda.set_per_process_memory_fraction(0.65, device=device)
    expected_hash = json.loads((core.BASE / "generated_history_screen/protocol.json").read_text(
        encoding="utf-8"))["checkpoint_sha256"]
    assert core.file_hash(core.CHECKPOINT) == expected_hash
    source = torch.load(core.CHECKPOINT, map_location="cpu")
    core.validate_training_logic_checkpoint(source["config"])
    opt = SimpleNamespace(**source["config"])
    assert (opt.n_poses, opt.fm_prefix_frames, opt.fm_future_lookahead_frames) == (34, 20, 4)
    opt.device, opt.mode, opt.is_train, opt.resume = device, "test", False, False
    torch.manual_seed(2468)
    model = core.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose,
                             audio_dim=opt.audio_dim, aud_latent_dim=opt.audio_latent_dim,
                             style_dim=opt.style_dim, num_frames=opt.n_poses,
                             num_layers=opt.num_layers, latent_dim=opt.latent_dim,
                             no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source["encoder"], strict=True)
    model.to(device).eval()
    del source
    state_before = core.state_hash(model)
    parameters = tuple(model.parameters())
    assert len(parameters) == 552
    expected_flags = {"expression_only": False,
                      "expCondition_gesture_only": None,
                      "gesture_only": False}
    assert flags(opt) == expected_flags
    torch.manual_seed(777)
    x = torch.randn(1, 34, 192, device=device) * 0.4
    audio = torch.randn(1, 34, 128, device=device) * 0.1
    hubert = torch.randn(1, 34, 1024, device=device) * 0.1
    speaker = F.one_hot(torch.tensor([2], device=device), num_classes=opt.speaker_dim).float()
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, :20] = True
    known = torch.zeros_like(x)
    known[:, :20] = x[:, :20]
    known = known.detach().requires_grad_(True)
    timesteps = torch.tensor([500.0], device=device)
    kwargs = {"audio_emb": audio, "length": torch.tensor([34], device=device),
              "person_id": speaker, "add_cond": {"pretrain_aud_feat": hubert},
              "pe_type": opt.PE, "y": {"gt": known, "outpainting_mask": mask}}
    with torch.enable_grad():
        ordinary = model(x, timesteps=timesteps, **kwargs)
        objective = ordinary[:, 20:30, :].square().mean()
        ordinary_grads = torch.autograd.grad(objective, (*parameters, known), allow_unused=True)
    ordinary_grad_hash = gradient_hash((*parameters, known), ordinary_grads)
    ordinary_output_hash = tensor_hash(ordinary)
    prefix_norm = float(ordinary_grads[-1][:, :20].norm().detach().cpu())
    assert prefix_norm > 0 and not ordinary_grads[-1][:, 20:].any()
    assert flags(opt) == expected_flags
    record = {
        "phase": phase, "checkpoint_sha256": expected_hash,
        "probe_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_state_sha256": state_before,
        "ordinary_output_sha256": ordinary_output_hash,
        "ordinary_all_gradient_sha256": ordinary_grad_hash,
        "ordinary_prefix_gradient_norm": prefix_norm,
        "parameter_tensors": len(parameters), "initial_free_mib": free_bytes / 1024**2,
        "total_mib": total_bytes / 1024**2,
        "input": "deterministic synthetic one-window 34x192, 20 known frames, fixed audio/HuBERT/person/time",
        "optimizer_instantiated": False, "optimizer_step_called": False,
        "validation_rows_read": 0,
    }
    if phase == "after":
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        for key in ("checkpoint_sha256", "ordinary_output_sha256",
                    "ordinary_all_gradient_sha256", "model_state_sha256"):
            assert record[key] == baseline[key], (key, record[key], baseline[key])

    def direct_velocity(state, explicit_gt):
        local_kwargs = dict(kwargs)
        local_kwargs["y"] = {"gt": explicit_gt, "outpainting_mask": mask}
        return model(state, timesteps=timesteps, **local_kwargs)

    try:
        with torch.enable_grad():
            replay = checkpoint(direct_velocity, x, known, use_reentrant=False,
                                preserve_rng_state=True)
            replay_objective = replay[:, 20:30, :].square().mean()
            replay_grads = torch.autograd.grad(replay_objective, (*parameters, known),
                                               allow_unused=True)
        replay_difference = float((replay.detach() - ordinary.detach()).abs().max().cpu())
        parameter_difference = core.relative_gradient_difference(
            ordinary_grads[:-1], replay_grads[:-1])
        prefix_difference = core.relative_gradient_difference(
            [ordinary_grads[-1]], [replay_grads[-1]])
        record["direct_checkpoint"] = {
            "status": "PASS", "output_max_abs_diff": replay_difference,
            "parameter_gradient_relative_l2": parameter_difference,
            "prefix_gradient_relative_l2": prefix_difference,
            "flags_after": flags(opt),
        }
        if phase == "after":
            assert replay_difference <= 1e-5
            assert parameter_difference <= 1e-4 and prefix_difference <= 1e-4
            assert flags(opt) == expected_flags
    except RuntimeError as exc:
        record["direct_checkpoint"] = {
            "status": "FAILED", "error_type": type(exc).__name__,
            "error": str(exc)[:500], "flags_after": flags(opt),
        }
        if phase == "after":
            raise
    assert core.state_hash(model) == state_before
    assert core.file_hash(core.CHECKPOINT) == expected_hash
    record["weights_unchanged"] = True
    destination.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("before", "after"))
    main(parser.parse_args().phase)
