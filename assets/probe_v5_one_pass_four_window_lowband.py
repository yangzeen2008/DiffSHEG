"""Zero-update, one-FM-field-per-window low-band objective feasibility probe."""

import gc
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import probe_v5_activation_recompute as core
from datasets import rotation_converter as rot_cvt
from utils.prefix_conditioning import make_training_prefix_condition
from utils.training_safety import weighted_prediction_mse


OUT = core.BASE / "one_pass_four_window_lowband_probe_v2.json"
SOURCE_GATE = core.BASE / "four_window_step_surrogate_replication.json"
INDICES = (1000, 1001, 1002, 1003)
TIMES = (0.02, 0.22, 0.80)
GROUPS = ("encoder_aud", "encoder_exp", "encoder_ges", "other")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gradient_comparison(named, primary, auxiliary):
    totals = {key: [0.0, 0.0, 0.0, 0, 0] for key in (*GROUPS, "all")}
    for (name, _), main_grad, aux_grad in zip(named, primary, auxiliary):
        key = next((group for group in GROUPS[:-1] if name.startswith(group + ".")),
                   "other")
        for group in (key, "all"):
            totals[group][3] += main_grad is not None and bool(torch.count_nonzero(main_grad))
            totals[group][4] += aux_grad is not None and bool(torch.count_nonzero(aux_grad))
        if main_grad is None or aux_grad is None:
            continue
        left = main_grad.double().reshape(-1)
        right = aux_grad.double().reshape(-1)
        values = (float(torch.dot(left, right)), float(torch.dot(left, left)),
                  float(torch.dot(right, right)))
        for group in (key, "all"):
            for index, value in enumerate(values):
                totals[group][index] += value
    report = {}
    for group, (dot, main_sq, aux_sq, main_nonzero, aux_nonzero) in totals.items():
        main_norm = math.sqrt(main_sq)
        aux_norm = math.sqrt(aux_sq)
        report[group] = {
            "main_nonzero_parameter_tensors": main_nonzero,
            "aux_nonzero_parameter_tensors": aux_nonzero,
            "main_norm": main_norm, "aux_norm_unweighted": aux_norm,
            "aux_to_main_norm_ratio_unweighted": aux_norm / main_norm if main_norm else None,
            "cosine_main_vs_aux": dot / (main_norm * aux_norm)
            if main_norm and aux_norm else None,
        }
    return report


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
        raise RuntimeError("Less than 8 GiB GPU free; defer probe")
    torch.cuda.set_per_process_memory_fraction(core.MEMORY_FRACTION, device=device)
    cap_mib = total_bytes * core.MEMORY_FRACTION / 1024**2
    gate = json.loads(SOURCE_GATE.read_text(encoding="utf-8"))
    assert gate["status"] == "STOP_LOW_STEP_CROSS_CHAIN_SEED_GATE"
    checkpoint_hash = gate["checkpoint_sha256"]
    assert digest(core.CHECKPOINT) == checkpoint_hash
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
    rows = [train[index] for index in INDICES]
    motions = torch.cat([
        torch.cat((row["pose_axis_angle"], row["facial"]), dim=-1).unsqueeze(0)
        for row in rows], dim=0).to(device)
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
    mean = torch.as_tensor(train.mean_pose_axis_angle, device=device, dtype=torch.float32)
    std = torch.as_tensor(train.axis_angle_std_for_cache, device=device, dtype=torch.float32)
    face_std = torch.as_tensor(train.std_facial, device=device, dtype=torch.float32)
    assert mean.shape == std.shape == (141,) and face_std.shape == (51,)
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
    assert model_hash == gate["model_state_sha256"]
    optimizer = torch.optim.Adam(parameters, lr=opt.lr)
    optimizer.load_state_dict(source["opt_encoder"])
    assert {int(item["step"]) for item in optimizer.state.values()} == {755}
    del source
    gc.collect()
    buffer_snapshot = {name: value.detach().clone() for name, value in model.named_buffers()}

    torch.manual_seed(70117)
    condition = make_training_prefix_condition(
        motions, prefix_frames=20, unconditional_probability=0.0,
        context_noise_std=opt.fm_prefix_context_noise_std)
    mask = condition["outpainting_mask"]
    assert mask[:, :20].all() and not mask[:, 20:].any()
    x0 = torch.where(mask, condition["gt"].detach(), motions)
    x1 = torch.randn_like(x0)
    target_v = x1 - x0
    known_first = x0[0:1, :20]
    truth = torch.cat([known_first] + [motions[i:i + 1, 20:30] for i in range(4)], dim=1)
    assert truth.shape == (1, 60, 192)

    def physical_velocity(sequence):
        axis_angle = (sequence[..., :141] * std + mean).reshape(1, 60, 47, 3)
        matrices = rot_cvt.axis_angle_to_matrix(axis_angle)
        relative = matrices[:, :-1].transpose(-1, -2) @ matrices[:, 1:]
        return rot_cvt.matrix_to_axis_angle(relative)[:, 19:59]

    truth_velocity = physical_velocity(truth).detach()
    truth_face = truth[..., 141:] * face_std
    model_kwargs = {
        "audio_emb": audio, "person_id": person,
        "length": torch.full((4,), 34, device=device, dtype=torch.long),
        "add_cond": {"pretrain_aud_feat": hubert}, "y": condition, "pe_type": opt.PE,
    }
    result = {"status": "RUNNING", "script_sha256": digest(__file__),
              "checkpoint_sha256": checkpoint_hash, "model_state_sha256": model_hash,
              "train_indices": INDICES, "times": TIMES,
              "axis_angle_stats_id": opt.axis_angle_stats_id,
              "gpu_name": torch.cuda.get_device_name(device),
              "initial_free_mib": free_bytes / 1024**2,
              "process_cap_mib": cap_mib,
              "conditioned_rows": 4, "production_unconditional_probability": 0.2,
              "model_calls_per_time": 1, "optimizer_step_called": False,
              "validation_rows_read": 0, "rows": [],
              "cumulative_graph_seconds": 0.0, "graph_time_gate_seconds": 180.0}
    try:
        for t in TIMES:
            with torch.no_grad():
                for name, buffer in model.named_buffers():
                    buffer.copy_(buffer_snapshot[name])
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
            started = time.perf_counter()
            t_vector = torch.full((4,), t, device=device)
            xt = (1.0 - t) * x0 + t * x1
            prediction_v = model(xt, timesteps=t_vector * 1000.0, **model_kwargs)
            assert prediction_v.shape == x0.shape
            predicted_x0 = xt - t * prediction_v
            main_frame_loss = weighted_prediction_mse(
                prediction_v, target_v, opt.split_pos, opt.expr_weight, False)
            main_loss = 1000.0 * main_frame_loss[:, 20:34].mean()
            prediction = torch.cat([known_first] +
                                   [predicted_x0[i:i + 1, 20:30] for i in range(4)], dim=1)
            gesture_error = physical_velocity(prediction) - truth_velocity
            gesture_loss = torch.fft.rfft(
                gesture_error, dim=1, norm="ortho")[:, 1:3].abs().square().mean()
            pred_face = prediction[..., 141:] * face_std
            expression_error = ((pred_face[:, 1:] - pred_face[:, :-1])
                                - (truth_face[:, 1:] - truth_face[:, :-1]))[:, 19:59]
            expression_loss = torch.fft.rfft(
                expression_error, dim=1, norm="ortho")[:, 1:3].abs().square().mean()
            auxiliary_loss = gesture_loss + expression_loss
            torch.cuda.synchronize()
            forward_seconds = time.perf_counter() - started
            assert all(bool(torch.isfinite(value)) and bool(value > 0) for value in
                       (main_loss, gesture_loss, expression_loss, auxiliary_loss))
            started = time.perf_counter()
            main_gpu = torch.autograd.grad(main_loss, parameters, retain_graph=True,
                                           allow_unused=True)
            main_cpu = tuple(grad.detach().cpu().clone() if grad is not None else None
                             for grad in main_gpu)
            del main_gpu
            aux_gpu = torch.autograd.grad(auxiliary_loss, parameters, allow_unused=True)
            aux_cpu = tuple(grad.detach().cpu() if grad is not None else None
                            for grad in aux_gpu)
            del aux_gpu
            torch.cuda.synchronize()
            gradient_seconds = time.perf_counter() - started
            assert all(grad is None or bool(torch.isfinite(grad).all())
                       for grad in (*main_cpu, *aux_cpu))
            assert all(parameter.grad is None for parameter in parameters)
            peak_mib = torch.cuda.max_memory_allocated(device) / 1024**2
            assert cap_mib - peak_mib >= 1024
            report = gradient_comparison(named, main_cpu, aux_cpu)
            assert report["all"]["main_nonzero_parameter_tensors"] > 0
            assert report["all"]["aux_nonzero_parameter_tensors"] > 0
            row = {"t": t, "main_fm_loss": float(main_loss.detach()),
                   "aux_gesture_low_bin_unweighted": float(gesture_loss.detach()),
                   "aux_expression_low_bin_unweighted": float(expression_loss.detach()),
                   "aux_total_unweighted": float(auxiliary_loss.detach()),
                   "gradient_comparison": report,
                   "forward_seconds": forward_seconds,
                   "two_gradient_seconds": gradient_seconds,
                   "peak_allocated_mib": peak_mib}
            result["rows"].append(row)
            result["cumulative_graph_seconds"] += forward_seconds + gradient_seconds
            print(f"completed t={t}: graph_seconds={result['cumulative_graph_seconds']:.2f}",
                  flush=True)
            del main_cpu, aux_cpu
            torch.cuda.empty_cache()
            if result["cumulative_graph_seconds"] > 180:
                break
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    with torch.no_grad():
        for name, buffer in model.named_buffers():
            buffer.copy_(buffer_snapshot[name])
    result["weights_and_buffers_unchanged"] = core.state_hash(model) == model_hash
    result["checkpoint_unchanged"] = digest(core.CHECKPOINT) == checkpoint_hash
    result["optimizer_state_step_before_after"] = [755,
        sorted({int(item["step"]) for item in optimizer.state.values()})]
    if ("error" not in result and len(result["rows"]) == 3
            and result["cumulative_graph_seconds"] <= 180
            and result["weights_and_buffers_unchanged"]
            and result["checkpoint_unchanged"]
            and result["optimizer_state_step_before_after"] == [755, [755]]):
        result["status"] = "COMPUTABLE_ZERO_UPDATE_ONLY"
    else:
        result["status"] = "STOP_ONE_PASS_LOWBAND_PROBE"
    result["limitations"] = [
        "All four windows use GT-derived prefix rather than generated history.",
        "Batch four train-mode BN differs from production batch 128 and eval-mode ODE.",
        "One fixed train chain, x1 and context-noise draw; no loss weight is selected.",
        "No optimizer step, rollout-quality test, validation or training admission."]
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "completed_times": len(result["rows"]),
                      "cumulative_graph_seconds": result["cumulative_graph_seconds"],
                      "error": result.get("error")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
