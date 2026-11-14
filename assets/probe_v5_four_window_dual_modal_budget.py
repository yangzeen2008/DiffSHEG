"""Zero-update four-window RK4/24 or /32 joint diagnostic cost gate."""

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import probe_v5_activation_recompute as core
from datasets import rotation_converter as rot_cvt
from utils.window_stitching import make_prefix_inpaint


STEPS = int(sys.argv[1]) if len(sys.argv) == 2 else -1
if STEPS not in (24, 32):
    raise SystemExit("Usage: probe_v5_four_window_dual_modal_budget.py 24|32")
OUT = core.BASE / f"four_window_dual_modal_{STEPS}_step_gate.json"
DIAG_OUT = core.BASE / f"four_window_dual_modal_{STEPS}_step_failure.json"
ADAM_GATE = core.BASE / "adam_state_memory_gate.json"
ONE_WINDOW_GATE = core.BASE / "activation_recompute_equivalence_v3_16_32.json"
TRAIN_INDICES = (1000, 1001, 1002, 1003)


def mib(value):
    return value / 1024**2


def mode_flags(opt):
    return (opt.expression_only, opt.expCondition_gesture_only, opt.gesture_only)


def physical_velocity(sequence, mean, std):
    gesture = sequence[..., :141]
    axis_angle = (gesture * std + mean).reshape(1, 60, 47, 3)
    matrices = rot_cvt.axis_angle_to_matrix(axis_angle)
    relative = matrices[:, :-1].transpose(-1, -2) @ matrices[:, 1:]
    angular_velocity = rot_cvt.matrix_to_axis_angle(relative)
    return angular_velocity[:, 19:59]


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
    cap_bytes = int(total_bytes * core.MEMORY_FRACTION)
    prior_adam = json.loads(ADAM_GATE.read_text(encoding="utf-8"))
    prior_one = json.loads(ONE_WINDOW_GATE.read_text(encoding="utf-8"))
    assert prior_adam["status"] == "PASS_ZERO_UPDATE_ADAM_STATE_MEMORY_GATE"
    assert prior_one["status"] == "PASS_BOUNDED_REMATERIALIZATION_EQUIVALENCE"
    one = next(row for row in prior_one["rows"] if row["rk4_steps"] == 32)
    prior_sixteen = json.loads((core.BASE / "four_window_dual_modal_16_step_gate.json").read_text(
        encoding="utf-8"))
    assert prior_sixteen["status"] == "PASS_BOUNDED_FOUR_WINDOW_RK4_LONGER_DUAL_MODAL_GRAPH"
    assert prior_sixteen["rk4_steps_per_window"] == 16
    assert prior_sixteen["parameter_and_prefix_gradient"]["parameter_gradient_tensors"] == 552
    assert prior_sixteen["remaining_to_cap_after_peak_mib"] >= 1024
    if STEPS == 32:
        prior_twenty_four = json.loads((core.BASE / "four_window_dual_modal_24_step_gate.json").read_text(
            encoding="utf-8"))
        assert prior_twenty_four["status"] == "PASS_BOUNDED_FOUR_WINDOW_RK4_BUDGET_DUAL_MODAL_GRAPH"
        assert prior_twenty_four["rk4_steps_per_window"] == 24
        assert prior_twenty_four["parameter_and_prefix_gradient"]["parameter_gradient_tensors"] == 552
        assert prior_twenty_four["remaining_to_cap_after_peak_mib"] >= 1024
        assert prior_twenty_four["runtime_gate_passed"]
    projected_mib = prior_adam["after_adam_allocated_mib"] + 4 * (
        one["rematerialized_peak_allocated_mib"] - prior_adam["after_model_allocated_mib"])
    if projected_mib + 1024 >= mib(cap_bytes):
        raise RuntimeError(f"Projected four-window RK4/{STEPS} lacks 1024 MiB cap margin")
    expected_hash = json.loads((core.BASE / "generated_history_screen/protocol.json").read_text(
        encoding="utf-8"))["checkpoint_sha256"]
    assert core.file_hash(core.CHECKPOINT) == expected_hash == prior_adam["checkpoint_sha256"]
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
    rows = [train[index] for index in TRAIN_INDICES]
    motions = [torch.cat((row["pose_axis_angle"], row["facial"]), dim=-1).unsqueeze(0).to(device)
               for row in rows]
    assert all(item.shape == (1, 34, 192) for item in motions)
    gt_overlap_errors = [float((motions[i][:, 10:34] - motions[i + 1][:, :24]).abs().max())
                         for i in range(3)]
    assert max(gt_overlap_errors) <= 1e-6
    assert all(torch.equal(rows[0]["id"], row["id"]) for row in rows[1:])
    features = []
    for row in rows:
        audio = row["aud_feat"].unsqueeze(0).to(device)
        hubert = row["pretrain_aud_feat"].unsqueeze(0).to(device)
        person = F.one_hot(row["id"].long().reshape(-1), num_classes=opt.speaker_dim).float().to(device)
        assert audio.shape == (1, 34, 128) and hubert.shape == (1, 34, 1024)
        features.append({"audio_emb": audio, "person_id": person,
                         "length": torch.tensor([34], device=device, dtype=torch.long),
                         "add_cond": {"pretrain_aud_feat": hubert}, "pe_type": opt.PE})
    mask = torch.zeros_like(motions[0], dtype=torch.bool)
    mask[:, :20] = True
    known = torch.zeros_like(motions[0])
    known[:, :20] = motions[0][:, :20]
    known = known.detach().requires_grad_(True)
    first_prefix = {"gt": known, "outpainting_mask": mask}
    gt_sequence = torch.cat([motions[0][:, :20]] + [motion[:, 20:30] for motion in motions], dim=1)
    assert gt_sequence.shape == (1, 60, 192)
    mean = torch.as_tensor(train.mean_pose_axis_angle, device=device, dtype=torch.float32)
    std = torch.as_tensor(train.axis_angle_std_for_cache, device=device, dtype=torch.float32)
    assert mean.shape == std.shape == (141,)
    torch.manual_seed(2468)
    model = core.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose,
                             audio_dim=opt.audio_dim, aud_latent_dim=opt.audio_latent_dim,
                             style_dim=opt.style_dim, num_frames=opt.n_poses,
                             num_layers=opt.num_layers, latent_dim=opt.latent_dim,
                             no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source["encoder"], strict=True)
    model.to(device).eval()
    parameters = tuple(model.parameters())
    assert len(parameters) == 552
    model_hash = core.state_hash(model)
    optimizer = torch.optim.Adam(parameters, lr=opt.lr)
    optimizer.load_state_dict(source["opt_encoder"])
    assert {int(item["step"]) for item in optimizer.state.values()} == {755}
    del source
    gc.collect()
    assert mode_flags(opt) == (False, None, False)
    adam_allocated = torch.cuda.memory_allocated(device)
    assert cap_bytes - adam_allocated >= 1024**3
    sampler = core.FlowMatching(opt)
    sampler.sample_steps = STEPS

    def rollout(velocity_model, differentiable):
        outputs = []
        prefix = first_prefix
        prefix_source_errors = []
        for index, row_kwargs in enumerate(features):
            kwargs = dict(row_kwargs)
            kwargs["y"] = prefix
            if differentiable:
                output = type(sampler).sample_with_inpaint.__wrapped__(
                    sampler, velocity_model, motions[index].shape, kwargs, prefix,
                    progress=False, device=device)
            else:
                output = sampler.sample_with_inpaint(
                    velocity_model, motions[index].shape, kwargs, prefix,
                    progress=False, device=device)
            assert output.shape == (1, 34, 192)
            assert torch.equal(output[:, :20], prefix["gt"][:, :20])
            outputs.append(output)
            if index < 3:
                prefix = make_prefix_inpaint(
                    torch.zeros_like(motions[index + 1]), output, 20,
                    lookahead_frames=4)
                error = float((prefix["gt"][:, :20] - output[:, 10:30]).abs().max().detach().cpu())
                prefix_source_errors.append(error)
                assert error == 0.0
                assert not prefix["gt"][:, 20:].any()
                assert not prefix["outpainting_mask"][:, 20:].any()
        return outputs, prefix_source_errors

    def rematerialized_model(x, timesteps, **model_kwargs):
        explicit_gt = model_kwargs["y"]["gt"]

        def velocity(state, prefix_gt):
            local_kwargs = dict(model_kwargs)
            local_kwargs["y"] = {"gt": prefix_gt,
                                 "outpainting_mask": model_kwargs["y"]["outpainting_mask"]}
            return model(state, timesteps=timesteps, **local_kwargs)

        return checkpoint(velocity, x, explicit_gt, use_reentrant=False,
                          preserve_rng_state=True)

    torch.manual_seed(921745)
    rng = torch.cuda.get_rng_state(device)
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        ordinary_outputs, ordinary_prefix_errors = rollout(model, False)
    torch.cuda.synchronize()
    ordinary_seconds = time.perf_counter() - started
    ordinary_cpu = [output.detach().cpu() for output in ordinary_outputs]
    del ordinary_outputs
    torch.cuda.empty_cache()
    torch.cuda.set_rng_state(rng, device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.enable_grad():
        outputs, graph_prefix_errors = rollout(rematerialized_model, True)
    torch.cuda.synchronize()
    graph_forward_seconds = time.perf_counter() - started
    output_diffs = [float((output.detach().cpu() - plain).abs().max())
                    for output, plain in zip(outputs, ordinary_cpu)]
    assert max(output_diffs) <= 1e-5
    assert ordinary_prefix_errors == graph_prefix_errors == [0.0] * 3
    assert mode_flags(opt) == (False, None, False)
    prediction = torch.cat([known[:, :20]] + [output[:, 20:30] for output in outputs], dim=1)
    assert prediction.shape == gt_sequence.shape == (1, 60, 192)
    gesture_velocity_error = (
        physical_velocity(prediction, mean, std)
        - physical_velocity(gt_sequence, mean, std)
    )
    assert gesture_velocity_error.shape == (1, 40, 47, 3)
    gesture_frequency = torch.fft.rfft(gesture_velocity_error, dim=1, norm="ortho")
    gesture_objective = gesture_frequency[:, 1:3].abs().square().mean()
    facial_std = torch.as_tensor(train.std_facial, device=device, dtype=torch.float32)
    assert facial_std.shape == (51,) and torch.isfinite(facial_std).all()
    assert (facial_std > 0).all()
    predicted_facial = prediction[..., 141:] * facial_std
    target_facial = gt_sequence[..., 141:] * facial_std
    expression_velocity_error = (
        (predicted_facial[:, 1:] - predicted_facial[:, :-1])
        - (target_facial[:, 1:] - target_facial[:, :-1])
    )[:, 19:59]
    assert expression_velocity_error.shape == (1, 40, 51)
    expression_frequency = torch.fft.rfft(expression_velocity_error, dim=1, norm="ortho")
    expression_objective = expression_frequency[:, 1:3].abs().square().mean()
    objective = gesture_objective + expression_objective
    assert torch.isfinite(gesture_objective) and gesture_objective > 0
    assert torch.isfinite(expression_objective) and expression_objective > 0
    assert torch.isfinite(objective) and objective > 0
    last_only = outputs[-1][:, 20:30, :].square().mean()
    torch.cuda.synchronize()
    started = time.perf_counter()
    cross_grads = torch.autograd.grad(last_only, outputs[:3], retain_graph=True,
                                      allow_unused=True)
    cross_norms = [float(grad[:, 20:30].norm().detach().cpu()) if grad is not None else 0.0
                   for grad in cross_grads]
    assert all(value > 0 for value in cross_norms), cross_norms
    output_grads = torch.autograd.grad(objective, outputs, retain_graph=True,
                                      allow_unused=True)
    commit_norms = []
    lookahead_norms = []
    for grad in output_grads:
        assert grad is not None and torch.isfinite(grad).all()
        commit_norms.append(float(grad[:, 20:30].norm().detach().cpu()))
        lookahead_norms.append(float(grad[:, 30:34].norm().detach().cpu()))
    assert all(value > 0 for value in commit_norms), commit_norms
    assert all(value == 0 for value in lookahead_norms), lookahead_norms
    gradients = torch.autograd.grad(objective, (*parameters, known), allow_unused=True)
    named = tuple(model.named_parameters())
    assert len(named) == len(parameters)
    groups = {"encoder_aud": {"total": 0, "none": 0, "zero": 0, "nonfinite": 0},
              "encoder_exp": {"total": 0, "none": 0, "zero": 0, "nonfinite": 0},
              "encoder_ges": {"total": 0, "none": 0, "zero": 0, "nonfinite": 0},
              "other": {"total": 0, "none": 0, "zero": 0, "nonfinite": 0}}
    group_norm_squared = {key: 0.0 for key in groups}
    examples = {"none": [], "zero": [], "nonfinite": []}
    for (name, _), grad in zip(named, gradients[:-1]):
        group = next((key for key in groups if key != "other" and name.startswith(key + ".")), "other")
        groups[group]["total"] += 1
        if grad is None:
            issue = "none"
        elif not bool(torch.isfinite(grad).all()):
            issue = "nonfinite"
        elif not bool(torch.count_nonzero(grad)):
            issue = "zero"
        else:
            issue = None
        if grad is not None and issue != "nonfinite":
            group_norm_squared[group] += float(grad.detach().double().square().sum())
        if issue:
            groups[group][issue] += 1
            if len(examples[issue]) < 12:
                examples[issue].append(name)
    bad = {key: sum(value[key] for value in groups.values())
           for key in ("none", "zero", "nonfinite")}
    group_norms = {key: value ** 0.5 for key, value in group_norm_squared.items()}
    if any(bad.values()):
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(device)
        assert all(parameter.grad is None for parameter in parameters)
        assert {int(item["step"]) for item in optimizer.state.values()} == {755}
        assert core.state_hash(model) == model_hash
        assert core.file_hash(core.CHECKPOINT) == expected_hash
        diagnostic = {
            "status": "STOPPED_GRADIENT_GATE",
            "checkpoint_sha256": expected_hash,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "train_indices": TRAIN_INDICES,
            "rk4_steps_per_window": STEPS,
            "model_calls_total": 4 * STEPS * 4,
            "full_window_output_max_abs_diff": output_diffs,
            "four_commit_output_gradient_norms": commit_norms,
            "four_lookahead_output_gradient_norms": lookahead_norms,
            "fourth_only_to_previous_commit_gradient_norms": cross_norms,
            "parameter_gradient_issues": bad,
            "parameter_gradient_by_group": groups,
            "parameter_gradient_group_l2": group_norms,
            "parameter_gradient_issue_examples": examples,
            "prefix_gradient_present": gradients[-1] is not None,
            "prefix_gradient_finite": bool(torch.isfinite(gradients[-1]).all()) if gradients[-1] is not None else False,
            "probe_gesture_low_bin_objective": float(gesture_objective.detach().cpu()),
            "probe_expression_low_bin_objective": float(expression_objective.detach().cpu()),
            "probe_joint_low_bin_objective": float(objective.detach().cpu()),
            "peak_allocated_mib": mib(peak),
            "remaining_to_cap_after_peak_mib": mib(cap_bytes - peak),
            "optimizer_step_called": False,
            "weights_unchanged": True,
            "validation_rows_read": 0,
        }
        if DIAG_OUT.exists():
            raise FileExistsError(f"Preserve existing evidence: {DIAG_OUT}")
        DIAG_OUT.write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
        print(json.dumps(diagnostic, indent=2), flush=True)
        return
    gradient_stats = core.grad_stats(gradients[:-1], gradients[-1])
    torch.cuda.synchronize()
    backward_seconds = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    assert cap_bytes - peak_allocated >= 1024**3
    assert mode_flags(opt) == (False, None, False)
    assert all(parameter.grad is None for parameter in parameters)
    assert {int(item["step"]) for item in optimizer.state.values()} == {755}
    assert core.state_hash(model) == model_hash
    assert core.file_hash(core.CHECKPOINT) == expected_hash
    result = {
        "status": ("PASS_BOUNDED_FOUR_WINDOW_RK4_BUDGET_DUAL_MODAL_GRAPH"
                   if graph_forward_seconds + backward_seconds <= (180 if STEPS == 24 else 240)
                   else "STOPPED_RUNTIME_GATE"),
        "checkpoint_sha256": expected_hash,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "adam_gate_sha256": core.file_hash(ADAM_GATE),
        "model_state_sha256": model_hash,
        "train_indices": TRAIN_INDICES,
        "axis_angle_stats_id": opt.axis_angle_stats_id,
        "gpu_name": torch.cuda.get_device_name(device),
        "initial_free_mib": mib(free_bytes),
        "process_cap_mib": mib(cap_bytes),
        "projected_peak_mib_before_run": projected_mib,
        "adam_loaded_allocated_mib": mib(adam_allocated),
        "rk4_steps_per_window": STEPS,
        "model_calls_total": 4 * STEPS * 4,
        "gt_overlap_max_abs": gt_overlap_errors,
        "prefix_source_max_abs": graph_prefix_errors,
        "full_window_output_max_abs_diff": output_diffs,
        "probe_physical_low_bins_hz": [0.375, 0.75],
        "probe_gesture_low_bin_objective": float(gesture_objective.detach().cpu()),
        "probe_expression_low_bin_objective": float(expression_objective.detach().cpu()),
        "probe_joint_low_bin_objective": float(objective.detach().cpu()),
        "four_commit_output_gradient_norms": commit_norms,
        "four_lookahead_output_gradient_norms": lookahead_norms,
        "fourth_only_to_previous_commit_gradient_norms": cross_norms,
        "parameter_and_prefix_gradient": gradient_stats,
        "parameter_gradient_by_group": groups,
        "parameter_gradient_group_l2": group_norms,
        "ordinary_rollout_seconds": ordinary_seconds,
        "graph_forward_seconds": graph_forward_seconds,
        "graph_gradient_seconds": backward_seconds,
        "runtime_gate_seconds": 180 if STEPS == 24 else 240,
        "runtime_gate_passed": graph_forward_seconds + backward_seconds <= (180 if STEPS == 24 else 240),
        "peak_allocated_mib": mib(peak_allocated),
        "peak_reserved_mib": mib(peak_reserved),
        "remaining_to_cap_after_peak_mib": mib(cap_bytes - peak_allocated),
        "optimizer_state_step_before_after": [755, 755],
        "optimizer_step_called": False,
        "weights_unchanged": True,
        "validation_rows_read": 0,
        "limitations": ["GT-prefix conditional continuation, not free first-window rollout.",
                        f"{STEPS} RK4 steps per window, not deployment RK4/50.",
                        "Equal-weight gesture SO(3) and raw-expression low-bin residuals are diagnostic only; no loss balance was validated.",
                        "Adam loaded but no optimizer step, batch>1, or quality validation."],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()



