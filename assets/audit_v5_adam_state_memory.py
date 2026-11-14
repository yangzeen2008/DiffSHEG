"""Read-only real E4 Adam-state binding and GPU memory audit."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

import probe_v5_activation_recompute as core


OUT = core.BASE / "adam_state_memory_gate.json"


def mib(value):
    return value / 1024**2


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda:0")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if free_bytes < 8 * 1024**3:
        raise RuntimeError("Less than 8 GiB free; defer audit")
    torch.cuda.set_per_process_memory_fraction(core.MEMORY_FRACTION, device=device)
    cap_bytes = int(total_bytes * core.MEMORY_FRACTION)
    expected_hash = json.loads((core.BASE / "generated_history_screen/protocol.json").read_text(
        encoding="utf-8"))["checkpoint_sha256"]
    assert core.file_hash(core.CHECKPOINT) == expected_hash
    source = torch.load(core.CHECKPOINT, map_location="cpu")
    core.validate_training_logic_checkpoint(source["config"])
    opt = SimpleNamespace(**source["config"])
    opt.device = device
    saved_opt = source["opt_encoder"]
    torch.manual_seed(2468)
    before_model_allocated = torch.cuda.memory_allocated(device)
    model = core.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose,
                             audio_dim=opt.audio_dim, aud_latent_dim=opt.audio_latent_dim,
                             style_dim=opt.style_dim, num_frames=opt.n_poses,
                             num_layers=opt.num_layers, latent_dim=opt.latent_dim,
                             no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source["encoder"], strict=True)
    model.to(device).eval()
    model_hash = core.state_hash(model)
    after_model_allocated = torch.cuda.memory_allocated(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    parameters = tuple(model.parameters())
    assert len(parameters) == len(saved_opt["state"]) == 552
    assert len(saved_opt["param_groups"]) == len(optimizer.param_groups) == 1
    group = saved_opt["param_groups"][0]
    assert (group["lr"], tuple(group["betas"]), group["eps"],
            group["weight_decay"], group["amsgrad"]) == (0.0002, (0.9, 0.999), 1e-8, 0, False)
    assert {int(value["step"]) for value in saved_opt["state"].values()} == {755}
    for parameter, identifier in zip(parameters, group["params"]):
        state = saved_opt["state"][identifier]
        assert state["exp_avg"].shape == parameter.shape
        assert state["exp_avg_sq"].shape == parameter.shape
    torch.cuda.reset_peak_memory_stats(device)
    optimizer.load_state_dict(saved_opt)
    after_adam_allocated = torch.cuda.memory_allocated(device)
    after_adam_reserved = torch.cuda.memory_reserved(device)
    load_peak_allocated = torch.cuda.max_memory_allocated(device)
    load_peak_reserved = torch.cuda.max_memory_reserved(device)
    assert {int(value["step"]) for value in optimizer.state.values()} == {755}
    cpu_bytes = cuda_bytes = 0
    for parameter in parameters:
        state = optimizer.state[parameter]
        for key in ("step", "exp_avg", "exp_avg_sq"):
            value = state[key]
            assert torch.isfinite(value).all()
            size = value.numel() * value.element_size()
            if value.device.type == "cuda":
                cuda_bytes += size
            else:
                cpu_bytes += size
        assert state["exp_avg"].shape == parameter.shape
        assert state["exp_avg_sq"].shape == parameter.shape
    assert all(parameter.grad is None for parameter in parameters)
    assert core.state_hash(model) == model_hash
    assert core.file_hash(core.CHECKPOINT) == expected_hash
    remaining_bytes = cap_bytes - load_peak_allocated
    assert remaining_bytes >= 1024**3, f"Adam-only load lacks 1 GiB margin: {mib(remaining_bytes)} MiB"
    result = {
        "status": "PASS_ZERO_UPDATE_ADAM_STATE_MEMORY_GATE",
        "checkpoint_sha256": expected_hash,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_state_sha256": model_hash,
        "optimizer_state_step": 755,
        "optimizer_parameter_tensors": len(parameters),
        "optimizer_state_cuda_mib": mib(cuda_bytes),
        "optimizer_state_cpu_mib": mib(cpu_bytes),
        "before_model_allocated_mib": mib(before_model_allocated),
        "after_model_allocated_mib": mib(after_model_allocated),
        "after_adam_allocated_mib": mib(after_adam_allocated),
        "after_adam_reserved_mib": mib(after_adam_reserved),
        "adam_load_peak_allocated_mib": mib(load_peak_allocated),
        "adam_load_peak_reserved_mib": mib(load_peak_reserved),
        "process_cap_mib": mib(cap_bytes),
        "remaining_after_load_peak_mib": mib(remaining_bytes),
        "initial_free_mib": mib(free_bytes),
        "gpu_name": torch.cuda.get_device_name(device),
        "validation_rows_read": 0,
        "optimizer_instantiated": True,
        "optimizer_state_loaded": True,
        "optimizer_step_called": False,
        "model_forward_called": False,
        "weights_unchanged": True,
        "limitations": ["Adam-only load is not a graph or training-step memory measurement.",
                        "No batch>1, four-window objective, or checkpointed backward included."],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
