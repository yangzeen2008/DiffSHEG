"""E-073: zero-update same-forward gradient audit of current and candidate losses."""

import gc
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from replicate_v5_one_pass_four_window_lowband import (
    CHAINS, SEEDS, TIMES, SOURCE as E071_SOURCE, core, digest,
    gradient_comparison,
)
from datasets import rotation_converter as rot_cvt
from utils.prefix_conditioning import (
    anchor_known_prefix, future_derivative_mask, known_frame_mask,
    make_training_prefix_condition,
)
from utils.temporal_training import (
    ARM_CHAIN_NAMES, expression_temporal_errors, gesture_joint_names,
    temporal_frame_weights, temporal_joint_weights, topk_temporal_tail_loss,
    weighted_vector_mse,
)
from utils.training_safety import weighted_prediction_mse


OUT = core.BASE / "lowband_vs_formal_temporal_same_forward.json"
REFERENCE = core.BASE / "one_pass_four_window_lowband_replication.json"
GESTURE_TERMS = ("loss_vel_rec", "loss_temporal_tail", "loss_acc_rec", "loss_jerk_rec")
EXPRESSION_TERMS = ("loss_expression_vel", "loss_expression_acc", "loss_expression_jerk")


def rms_groups(gradient, arm, fingers, torso):
    committed = gradient[:, 20:30]
    gesture = committed[..., :141].reshape(4, 10, 47, 3)
    return {
        "arm8": float(gesture[:, :, arm].square().mean().sqrt()),
        "fingers36": float(gesture[:, :, fingers].square().mean().sqrt()),
        "torso3": float(gesture[:, :, torso].square().mean().sqrt()),
        "expression51": float(committed[..., 141:].square().mean().sqrt()),
        "free_lookahead4_rms": float(gradient[:, 30:34].square().mean().sqrt()),
    }


def masked_batch_mean(values, weights):
    weights = weights.to(device=values.device, dtype=values.dtype)
    denominators = weights.sum(dim=1)
    per_sample = (values * weights).sum(dim=1) / denominators.clamp_min(1.0)
    valid = (denominators > 0).to(values.dtype)
    return (per_sample * valid).sum() / valid.sum().clamp_min(1.0)


def formal_temporal_terms(opt, x0, predicted_x0, condition, mean, std, face_std):
    """Mirror ddpm_beat_trainer.backward_G temporal branch at E4, not its Huber/main."""
    anchored = anchor_known_prefix(predicted_x0, x0, condition)
    real_axis = (x0[..., :141] * std + mean).reshape(4, 34, 47, 3)
    fake_axis = (anchored[..., :141] * std + mean).reshape(4, 34, 47, 3)
    real_rotation = rot_cvt.axis_angle_to_matrix(real_axis)
    fake_rotation = rot_cvt.axis_angle_to_matrix(fake_axis)
    real_vel = rot_cvt.matrix_to_axis_angle(
        real_rotation[:, :-1].transpose(-1, -2) @ real_rotation[:, 1:])
    fake_vel = rot_cvt.matrix_to_axis_angle(
        fake_rotation[:, :-1].transpose(-1, -2) @ fake_rotation[:, 1:])
    real_acc, fake_acc = real_vel[:, 1:] - real_vel[:, :-1], fake_vel[:, 1:] - fake_vel[:, :-1]
    real_jerk, fake_jerk = real_acc[:, 1:] - real_acc[:, :-1], fake_acc[:, 1:] - fake_acc[:, :-1]
    joint_weights = temporal_joint_weights(
        opt.beat_cache_name, 47,
        arm_weight=float(getattr(opt, "temporal_arm_weight", 1.0)),
        forearm_weight=float(getattr(opt, "temporal_forearm_weight", 1.0)),
        device=x0.device, dtype=x0.dtype)
    valid = torch.ones((4, 34), device=x0.device, dtype=x0.dtype)

    def reduce(values, order, weighted_frames):
        weights = future_derivative_mask(valid, condition, order=order).to(values.dtype)
        if weighted_frames:
            frame_weights = temporal_frame_weights(
                values.shape[1],
                free_tail_frames=int(getattr(opt, "temporal_free_tail_frames", 0)),
                free_tail_weight=float(getattr(opt, "temporal_free_tail_weight", 1.0)),
                boundary_prefix_frames=int(getattr(opt, "temporal_boundary_prefix_frames", 0)),
                boundary_radius=int(getattr(opt, "temporal_boundary_radius", 2)),
                boundary_weight=float(getattr(opt, "temporal_boundary_weight", 1.0)),
                derivative_order=order, device=x0.device, dtype=values.dtype)
            has_prefix = known_frame_mask(condition).any(dim=1, keepdim=True)
            row_weights = torch.where(has_prefix, frame_weights.unsqueeze(0),
                                      torch.ones_like(frame_weights).unsqueeze(0))
            weights = weights * row_weights
        return masked_batch_mean(values, weights)

    terms = {}
    for name, weight, fake, real, order in (
        ("loss_vel_rec", float(getattr(opt, "vel_loss_weight", 100.0)), fake_vel, real_vel, 1),
        ("loss_acc_rec", float(getattr(opt, "acc_loss_weight", 50.0)), fake_acc, real_acc, 2),
        ("loss_jerk_rec", float(getattr(opt, "jerk_loss_weight", 0.0)), fake_jerk, real_jerk, 3),
    ):
        assert weight > 0
        terms[name] = weight * reduce(weighted_vector_mse(fake, real, joint_weights),
                                      order, True)
    arm_indices = tuple(i for i, name in enumerate(gesture_joint_names(opt.beat_cache_name, 47))
                        if name in ARM_CHAIN_NAMES)
    tail_weight = float(getattr(opt, "temporal_tail_loss_weight", 0.0))
    assert tail_weight > 0
    terms["loss_temporal_tail"] = tail_weight * topk_temporal_tail_loss(
        fake_vel, real_vel, arm_indices,
        fraction=float(getattr(opt, "temporal_tail_fraction", 0.1)),
        frame_mask=future_derivative_mask(valid, condition, order=1))
    face_errors = expression_temporal_errors(anchored, x0, opt.split_pos, face_std)
    for order, (name, values) in enumerate(zip(EXPRESSION_TERMS, face_errors), 1):
        weight = float(getattr(opt, "expression_" + ("vel", "acc", "jerk")[order - 1]
                               + "_loss_weight", 0.0))
        assert weight > 0
        terms[name] = weight * reduce(values, order, False)
    return terms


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
        raise RuntimeError("Less than 8 GiB GPU free; defer audit")
    torch.cuda.set_per_process_memory_fraction(core.MEMORY_FRACTION, device=device)
    cap_mib = total_bytes * core.MEMORY_FRACTION / 1024**2

    prior = json.loads(REFERENCE.read_text(encoding="utf-8"))
    assert prior["status"] == "REPLICATED_LOW_T_WEAKNESS_ONLY"
    assert prior["chains"] == list(CHAINS) and prior["seeds"] == list(SEEDS)
    assert prior["times"] == list(TIMES)
    assert digest(core.CHECKPOINT) == prior["checkpoint_sha256"]
    source = torch.load(core.CHECKPOINT, map_location="cpu")
    core.validate_training_logic_checkpoint(source["config"])
    opt = SimpleNamespace(**source["config"])
    assert (opt.n_poses, opt.stride, opt.fm_prefix_frames,
            opt.fm_future_lookahead_frames) == (34, 10, 20, 4)
    assert (opt.fm_prefix_condition, opt.fm_prefix_loss_free_only,
            opt.fm_prefix_unconditional_prob, opt.fm_prefix_context_noise_std) == (
                True, True, 0.2, 0.02)
    assert (opt.flow_matching, opt.fm_joint_expression_temporal,
            opt.fm_solver, opt.fm_sample_steps) == (True, True, "rk4", 50)
    assert (opt.expr_weight, opt.split_pos, opt.net_dim_pose) == (1.0, 141, 192)
    opt.device, opt.mode, opt.is_train, opt.resume = device, "test", False, False
    opt.mean_pose_path = str(core.ROOT / "data/BEAT/beat_cache" / core.CACHE / "train") + "/"
    opt.train_data_path = opt.mean_pose_path
    opt.new_cache = opt.rebuild_motion_cache = False
    train = core.BeatDataset(opt, "train", build_cache=False)
    assert len(train) == 38468
    assert core.validate_axis_angle_stats(opt.train_data_path) == opt.axis_angle_stats_id
    mean = torch.as_tensor(train.mean_pose_axis_angle, device=device, dtype=torch.float32)
    std = torch.as_tensor(train.axis_angle_std_for_cache, device=device, dtype=torch.float32)
    face_std = torch.as_tensor(train.std_facial, device=device, dtype=torch.float32)
    assert mean.shape == std.shape == (141,) and face_std.shape == (51,)
    names = gesture_joint_names(opt.beat_cache_name, 47)
    arm = [i for i, name in enumerate(names) if name in ARM_CHAIN_NAMES]
    fingers = [i for i, name in enumerate(names)
               if "Hand" in name and name not in ("LHand", "RHand")]
    torso = [i for i in range(47) if i not in set(arm + fingers)]
    assert (len(arm), len(fingers), len(torso)) == (8, 36, 3)

    torch.manual_seed(2468)
    model = core.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose,
                             audio_dim=opt.audio_dim, aud_latent_dim=opt.audio_latent_dim,
                             style_dim=opt.style_dim, num_frames=opt.n_poses,
                             num_layers=opt.num_layers, latent_dim=opt.latent_dim,
                             no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source["encoder"], strict=True)
    model.to(device).train()
    named = tuple(model.named_parameters())
    parameters = tuple(parameter for _, parameter in named)
    assert len(parameters) == 552
    model_hash = core.state_hash(model)
    assert model_hash == prior["model_state_sha256"]
    optimizer = torch.optim.Adam(parameters, lr=opt.lr)
    optimizer.load_state_dict(source["opt_encoder"])
    assert {int(item["step"]) for item in optimizer.state.values()} == {755}
    del source
    gc.collect()
    buffer_snapshot = {name: value.detach().clone() for name, value in model.named_buffers()}

    def physical_velocity(sequence):
        axis_angle = (sequence[..., :141] * std + mean).reshape(1, 60, 47, 3)
        matrices = rot_cvt.axis_angle_to_matrix(axis_angle)
        return rot_cvt.matrix_to_axis_angle(
            matrices[:, :-1].transpose(-1, -2) @ matrices[:, 1:])[:, 19:59]

    def prepare_chain(start):
        rows = [train[index] for index in range(start, start + 4)]
        motions = torch.stack([
            torch.cat((row["pose_axis_angle"], row["facial"]), dim=-1)
            for row in rows]).to(device)
        assert motions.shape == (4, 34, 192)
        assert all(float((motions[i, 10:34] - motions[i + 1, :24]).abs().max()) == 0
                   for i in range(3))
        assert all(torch.equal(rows[0]["id"], row["id"]) for row in rows[1:])
        audio = torch.stack([row["aud_feat"] for row in rows]).to(device)
        hubert = torch.stack([row["pretrain_aud_feat"] for row in rows]).to(device)
        person = torch.cat([F.one_hot(row["id"].long().reshape(-1),
                                      num_classes=opt.speaker_dim).float()
                            for row in rows], dim=0).to(device)
        assert audio.shape == (4, 34, 128) and hubert.shape == (4, 34, 1024)
        assert person.shape == (4, opt.speaker_dim)
        kwargs = {"audio_emb": audio, "person_id": person,
                  "length": torch.full((4,), 34, device=device, dtype=torch.long),
                  "add_cond": {"pretrain_aud_feat": hubert}, "pe_type": opt.PE}
        return motions, kwargs

    result = {"status": "RUNNING", "script_sha256": digest(__file__),
              "checkpoint_sha256": prior["checkpoint_sha256"],
              "model_state_sha256": model_hash, "reference_sha256": digest(REFERENCE),
              "chains": CHAINS, "seeds": SEEDS, "times": TIMES,
              "axis_angle_stats_id": opt.axis_angle_stats_id,
              "initial_free_mib": free_bytes / 1024**2,
              "process_cap_mib": cap_mib, "cases": [],
              "optimizer_step_called": False, "validation_rows_read": 0,
              "graph_seconds": 0.0, "graph_time_gate_seconds": 180.0}
    try:
        for chain_index, start in enumerate(CHAINS):
            motions, kwargs = prepare_chain(start)
            for seed_index, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                condition = make_training_prefix_condition(
                    motions, prefix_frames=20, unconditional_probability=0.0,
                    context_noise_std=opt.fm_prefix_context_noise_std)
                mask = condition["outpainting_mask"]
                assert mask[:, :20].all() and not mask[:, 20:].any()
                x0 = torch.where(mask, condition["gt"].detach(), motions)
                x1 = torch.randn_like(x0)
                target_v = x1 - x0
                known_first = x0[0:1, :20]
                truth = torch.cat([known_first] +
                    [motions[i:i + 1, 20:30] for i in range(4)], dim=1)
                truth_velocity = physical_velocity(truth).detach()
                truth_face = truth[..., 141:] * face_std
                model_kwargs = dict(kwargs, y=condition)
                case = {"train_indices": list(range(start, start + 4)),
                        "seed": seed, "rows": []}
                reference_rows = prior["cases"][chain_index * len(SEEDS) + seed_index]["rows"]
                for time_index, t in enumerate(TIMES):
                    with torch.no_grad():
                        for name, buffer in model.named_buffers():
                            buffer.copy_(buffer_snapshot[name])
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    xt = (1.0 - t) * x0 + t * x1
                    predicted_v = model(xt, timesteps=torch.full((4,), t * 1000,
                                          device=device), **model_kwargs)
                    predicted_x0 = xt - t * predicted_v

                    terms = formal_temporal_terms(
                        opt, x0, predicted_x0, condition, mean, std, face_std)
                    formal_gesture = sum(terms[key] for key in GESTURE_TERMS)
                    formal_expression = sum(terms[key] for key in EXPRESSION_TERMS)
                    main_frames = weighted_prediction_mse(
                        predicted_v, target_v, opt.split_pos, opt.expr_weight, False)
                    main_loss = 1000.0 * masked_batch_mean(
                        main_frames, torch.cat((
                            torch.zeros((4, 20), device=device),
                            torch.ones((4, 14), device=device)), dim=1))
                    reference_main = reference_rows[time_index]["main_fm_loss"]
                    assert math.isclose(float(main_loss.detach()), reference_main,
                                        rel_tol=1e-6, abs_tol=1e-4), (
                                            start, seed, t, float(main_loss.detach()), reference_main)

                    prediction = torch.cat([known_first] +
                        [predicted_x0[i:i + 1, 20:30] for i in range(4)], dim=1)
                    gesture_error = physical_velocity(prediction) - truth_velocity
                    low_gesture = torch.fft.rfft(
                        gesture_error, dim=1, norm="ortho")[:, 1:3].abs().square().mean()
                    pred_face = prediction[..., 141:] * face_std
                    expression_error = ((pred_face[:, 1:] - pred_face[:, :-1])
                        - (truth_face[:, 1:] - truth_face[:, :-1]))[:, 19:59]
                    low_expression = torch.fft.rfft(
                        expression_error, dim=1, norm="ortho")[:, 1:3].abs().square().mean()
                    assert math.isclose(float((low_gesture + low_expression).detach()),
                        reference_rows[time_index]["aux_total_unweighted"],
                        rel_tol=1e-5, abs_tol=1e-6)
                    losses = {"main_fm": main_loss,
                              "formal_gesture_temporal": formal_gesture,
                              "formal_expression_temporal": formal_expression,
                              "candidate_gesture_lowband_unweighted": low_gesture,
                              "candidate_expression_lowband_unweighted": low_expression}
                    output_rms = {}
                    for name in tuple(losses)[1:]:
                        grad = torch.autograd.grad(losses[name], predicted_x0,
                                                   retain_graph=True)[0].detach()
                        assert bool(torch.isfinite(grad).all())
                        output_rms[name] = rms_groups(grad, arm, fingers, torso)
                    param_grads = {}
                    for index, (name, loss) in enumerate(losses.items()):
                        gradients = torch.autograd.grad(
                            loss, parameters, retain_graph=index < len(losses) - 1,
                            allow_unused=True)
                        param_grads[name] = tuple(
                            grad.detach().cpu() if grad is not None else None
                            for grad in gradients)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    result["graph_seconds"] += elapsed
                    assert all(bool(torch.isfinite(loss)) and bool(loss > 0)
                               for loss in losses.values())
                    assert all(parameter.grad is None for parameter in parameters)
                    peak_mib = torch.cuda.max_memory_allocated(device) / 1024**2
                    assert cap_mib - peak_mib >= 1024
                    comparisons = {
                        name: gradient_comparison(named, param_grads["main_fm"], gradients)
                        for name, gradients in param_grads.items() if name != "main_fm"}
                    comparisons["candidate_vs_formal_gesture"] = gradient_comparison(
                        named, param_grads["formal_gesture_temporal"],
                        param_grads["candidate_gesture_lowband_unweighted"])
                    comparisons["candidate_vs_formal_expression"] = gradient_comparison(
                        named, param_grads["formal_expression_temporal"],
                        param_grads["candidate_expression_lowband_unweighted"])
                    assert all(report["all"]["main_nonzero_parameter_tensors"] > 0
                               and report["all"]["aux_nonzero_parameter_tensors"] > 0
                               for report in comparisons.values())
                    case["rows"].append({
                        "t": t, "losses": {name: float(value.detach())
                                           for name, value in losses.items()},
                        "formal_loss_terms": {name: float(terms[name].detach()) for name in
                                              (*GESTURE_TERMS, *EXPRESSION_TERMS)},
                        "gradient_comparisons": comparisons,
                        "output_commit_gradient_rms": output_rms,
                        "graph_seconds": elapsed, "peak_allocated_mib": peak_mib})
                    del terms, param_grads, losses, comparisons
                    torch.cuda.empty_cache()
                    if result["graph_seconds"] > 180:
                        break
                result["cases"].append(case)
                print(f"completed chain {start} seed {seed}; "
                      f"graph_seconds={result['graph_seconds']:.2f}", flush=True)
                if result["graph_seconds"] > 180:
                    break
            if result["graph_seconds"] > 180:
                break
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    with torch.no_grad():
        for name, buffer in model.named_buffers():
            buffer.copy_(buffer_snapshot[name])
    result["weights_and_buffers_unchanged"] = core.state_hash(model) == model_hash
    result["checkpoint_unchanged"] = digest(core.CHECKPOINT) == prior["checkpoint_sha256"]
    result["optimizer_state_step_before_after"] = [755,
        sorted({int(item["step"]) for item in optimizer.state.values()})]
    result["completed_four_cases"] = len(result["cases"]) == 4 and all(
        len(case["rows"]) == 3 for case in result["cases"])
    if ("error" not in result and result["completed_four_cases"]
            and result["graph_seconds"] <= 180
            and result["weights_and_buffers_unchanged"]
            and result["checkpoint_unchanged"]
            and result["optimizer_state_step_before_after"] == [755, [755]]):
        result["status"] = "SAME_FORWARD_FORMAL_REFERENCE_ONLY"
    else:
        result["status"] = "STOP_SAME_FORWARD_FORMAL_REFERENCE"
    result["limitations"] = [
        "Formal 34-frame per-window terms and candidate 40-frame stitched low bins have different support.",
        "GT-derived prefix, not generated-history closed-loop output.",
        "Batch-four training BN; only two train chains/two noise draws.",
        "No coefficient selection, optimizer step, validation or training release."]
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "completed_cases": len(result["cases"]),
                      "graph_seconds": result["graph_seconds"],
                      "error": result.get("error")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
