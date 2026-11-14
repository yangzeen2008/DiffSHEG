"""Zero-update all-parameter gradient-direction screen for RK4/4,8 vs RK4/50."""

import gc
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import probe_v5_activation_recompute as core
from datasets import rotation_converter as rot_cvt
from utils.window_stitching import make_prefix_inpaint


OUT = core.BASE / "four_window_step_surrogate_gradient_gate.json"
TRAJECTORY = core.BASE / "four_window_step_surrogate_trajectory_gate.json"
ADAM_GATE = core.BASE / "adam_state_memory_gate.json"
PRIOR = {
    4: core.BASE / "four_window_dual_modal_4_step_gate.json",
    8: core.BASE / "four_window_dual_modal_8_step_gate.json",
    50: core.BASE / "four_window_dual_modal_50_step_gate.json",
}
TRAIN_INDICES = (1000, 1001, 1002, 1003)
GROUPS = ("encoder_aud", "encoder_exp", "encoder_ges", "other")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cosine_and_ratio(dot, reference_sq, candidate_sq):
    if min(reference_sq, candidate_sq) <= 0:
        raise ValueError("Zero gradient group norm")
    cosine = dot / math.sqrt(reference_sq * candidate_sq)
    ratio = math.sqrt(candidate_sq / reference_sq)
    if not math.isfinite(cosine) or not math.isfinite(ratio):
        raise ValueError("Nonfinite gradient comparison")
    return {"cosine": cosine, "norm_ratio": ratio,
            "reference_norm": math.sqrt(reference_sq), "candidate_norm": math.sqrt(candidate_sq)}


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
    trajectory = json.loads(TRAJECTORY.read_text(encoding="utf-8"))
    assert trajectory["status"] == "PASS_TO_GRADIENT_DIRECTION_AUDIT_ONLY"
    assert {4, 8}.issubset(set(trajectory["passing_candidate_steps"]))
    adam_gate = json.loads(ADAM_GATE.read_text(encoding="utf-8"))
    assert adam_gate["status"] == "PASS_ZERO_UPDATE_ADAM_STATE_MEMORY_GATE"
    priors = {steps: json.loads(path.read_text(encoding="utf-8")) for steps, path in PRIOR.items()}
    assert priors[4]["status"] == "PASS_BOUNDED_FOUR_WINDOW_RK4_EXTENDED_DUAL_MODAL_GRAPH"
    assert priors[8]["status"] == "PASS_BOUNDED_FOUR_WINDOW_RK4_LONGER_DUAL_MODAL_GRAPH"
    assert priors[50]["status"] == "PASS_BOUNDED_FOUR_WINDOW_RK4_50_DUAL_MODAL_GRAPH"
    expected_hash = priors[50]["checkpoint_sha256"]
    assert all(row["checkpoint_sha256"] == expected_hash for row in priors.values())
    assert trajectory["checkpoint_sha256"] == adam_gate["checkpoint_sha256"] == expected_hash
    assert core.file_hash(core.CHECKPOINT) == expected_hash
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
    assert all(float((motions[i][:, 10:34] - motions[i + 1][:, :24]).abs().max()) == 0
               for i in range(3))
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
    face_std = torch.as_tensor(train.std_facial, device=device, dtype=torch.float32)
    assert mean.shape == std.shape == (141,)
    assert face_std.shape == (51,) and torch.isfinite(face_std).all() and (face_std > 0).all()
    torch.manual_seed(2468)
    model = core.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose,
                             audio_dim=opt.audio_dim, aud_latent_dim=opt.audio_latent_dim,
                             style_dim=opt.style_dim, num_frames=opt.n_poses,
                             num_layers=opt.num_layers, latent_dim=opt.latent_dim,
                             no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source["encoder"], strict=True)
    model.to(device).eval()
    named = tuple(model.named_parameters())
    parameters = tuple(parameter for _, parameter in named)
    assert len(parameters) == 552
    model_hash = core.state_hash(model)
    assert model_hash == priors[50]["model_state_sha256"]
    optimizer = torch.optim.Adam(parameters, lr=opt.lr)
    optimizer.load_state_dict(source["opt_encoder"])
    assert {int(item["step"]) for item in optimizer.state.values()} == {755}
    del source
    gc.collect()
    sampler = core.FlowMatching(opt)

    def physical_velocity(sequence):
        gesture = sequence[..., :141]
        axis_angle = (gesture * std + mean).reshape(1, 60, 47, 3)
        matrices = rot_cvt.axis_angle_to_matrix(axis_angle)
        relative = matrices[:, :-1].transpose(-1, -2) @ matrices[:, 1:]
        return rot_cvt.matrix_to_axis_angle(relative)[:, 19:59]

    gt_velocity = physical_velocity(gt_sequence).detach()

    def rematerialized_model(x, timesteps, **model_kwargs):
        explicit_gt = model_kwargs["y"]["gt"]

        def velocity(state, prefix_gt):
            local_kwargs = dict(model_kwargs)
            local_kwargs["y"] = {"gt": prefix_gt,
                                 "outpainting_mask": model_kwargs["y"]["outpainting_mask"]}
            return model(state, timesteps=timesteps, **local_kwargs)

        return checkpoint(velocity, x, explicit_gt, use_reentrant=False, preserve_rng_state=True)

    def run_step(steps):
        sampler.sample_steps = steps
        prefix = first_prefix
        outputs = []
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.enable_grad():
            for index, row_kwargs in enumerate(features):
                kwargs = dict(row_kwargs)
                kwargs["y"] = prefix
                output = type(sampler).sample_with_inpaint.__wrapped__(
                    sampler, rematerialized_model, motions[index].shape, kwargs, prefix,
                    progress=False, device=device)
                assert output.shape == (1, 34, 192)
                assert torch.equal(output[:, :20], prefix["gt"][:, :20])
                outputs.append(output)
                if index < 3:
                    prefix = make_prefix_inpaint(
                        torch.zeros_like(motions[index + 1]), output, 20, lookahead_frames=4)
                    assert float((prefix["gt"][:, :20] - output[:, 10:30]).abs().max()) == 0.0
                    assert not prefix["gt"][:, 20:].any()
                    assert not prefix["outpainting_mask"][:, 20:].any()
            prediction = torch.cat([known[:, :20]] + [item[:, 20:30] for item in outputs], dim=1)
            assert prediction.shape == gt_sequence.shape
            gesture_error = physical_velocity(prediction) - gt_velocity
            gesture_objective = torch.fft.rfft(gesture_error, dim=1, norm="ortho")[:, 1:3].abs().square().mean()
            pred_face = prediction[..., 141:] * face_std
            truth_face = gt_sequence[..., 141:] * face_std
            face_error = ((pred_face[:, 1:] - pred_face[:, :-1])
                          - (truth_face[:, 1:] - truth_face[:, :-1]))[:, 19:59]
            expression_objective = torch.fft.rfft(face_error, dim=1, norm="ortho")[:, 1:3].abs().square().mean()
            objective = gesture_objective + expression_objective
        torch.cuda.synchronize()
        forward_seconds = time.perf_counter() - started
        assert all(torch.isfinite(value) and value > 0 for value in
                   (gesture_objective, expression_objective, objective))
        expected = priors[steps]
        assert abs(float(gesture_objective) - expected["probe_gesture_low_bin_objective"]) <= 1e-6
        assert abs(float(expression_objective) - expected["probe_expression_low_bin_objective"]) <= 1e-6
        torch.cuda.synchronize()
        started = time.perf_counter()
        gradients = torch.autograd.grad(objective, (*parameters, known), allow_unused=True)
        torch.cuda.synchronize()
        gradient_seconds = time.perf_counter() - started
        assert len(gradients) == 553
        for grad in gradients:
            assert grad is not None and bool(torch.isfinite(grad).all()) and bool(torch.count_nonzero(grad))
        assert all(parameter.grad is None for parameter in parameters)
        assert {int(item["step"]) for item in optimizer.state.values()} == {755}
        assert (opt.expression_only, opt.expCondition_gesture_only, opt.gesture_only) == (False, None, False)
        peak_mib = torch.cuda.max_memory_allocated(device) / 1024**2
        assert cap_bytes / 1024**2 - peak_mib >= 1024
        values = {"gesture": float(gesture_objective.detach()),
                  "expression": float(expression_objective.detach()),
                  "joint": float(objective.detach())}
        return gradients, {"rk4_steps_per_window": steps,
                           "model_calls_total": 16 * steps,
                           "objective": values,
                           "graph_forward_seconds": forward_seconds,
                           "graph_gradient_seconds": gradient_seconds,
                           "peak_allocated_mib": peak_mib}

    torch.manual_seed(921745)
    rng = torch.cuda.get_rng_state(device)
    torch.cuda.set_rng_state(rng, device)
    reference_gpu, reference_info = run_step(50)
    reference = tuple(grad.detach().cpu().clone() for grad in reference_gpu)
    del reference_gpu
    torch.cuda.empty_cache()
    rows = []
    cumulative_graph_seconds = (reference_info["graph_forward_seconds"]
                                + reference_info["graph_gradient_seconds"])
    assert cumulative_graph_seconds <= 360
    for steps in (4, 8):
        torch.cuda.set_rng_state(rng, device)
        candidate_gpu, info = run_step(steps)
        candidate = tuple(grad.detach().cpu() for grad in candidate_gpu)
        del candidate_gpu
        accum = {group: {"dot": 0.0, "reference_sq": 0.0, "candidate_sq": 0.0}
                 for group in (*GROUPS, "all")}
        for (name, _), ref_grad, candidate_grad in zip(named, reference[:-1], candidate[:-1]):
            group = next((key for key in GROUPS[:-1] if name.startswith(key + ".")), "other")
            ref64, candidate64 = ref_grad.double().reshape(-1), candidate_grad.double().reshape(-1)
            dot = float(torch.dot(ref64, candidate64))
            ref_sq = float(torch.dot(ref64, ref64))
            candidate_sq = float(torch.dot(candidate64, candidate64))
            for key in (group, "all"):
                accum[key]["dot"] += dot
                accum[key]["reference_sq"] += ref_sq
                accum[key]["candidate_sq"] += candidate_sq
        group_results = {key: cosine_and_ratio(**values) for key, values in accum.items()}
        prefix_ref = reference[-1].double().reshape(-1)
        prefix_candidate = candidate[-1].double().reshape(-1)
        prefix = cosine_and_ratio(float(torch.dot(prefix_ref, prefix_candidate)),
                                  float(torch.dot(prefix_ref, prefix_ref)),
                                  float(torch.dot(prefix_candidate, prefix_candidate)))
        checks = {
            "all_cosine_ge_0_95": group_results["all"]["cosine"] >= 0.95,
            "three_groups_cosine_ge_0_90": all(group_results[key]["cosine"] >= 0.90
                                              for key in GROUPS[:-1]),
            "three_groups_norm_ratio_0_80_to_1_25": all(
                0.80 <= group_results[key]["norm_ratio"] <= 1.25 for key in GROUPS[:-1]),
            "prefix_cosine_ge_0_90": prefix["cosine"] >= 0.90,
            "prefix_norm_ratio_0_80_to_1_25": 0.80 <= prefix["norm_ratio"] <= 1.25,
        }
        info.update({"group_gradient_comparison_to_50": group_results,
                     "known_prefix_gradient_comparison_to_50": prefix,
                     "checks": checks,
                     "pass_to_cross_chain_seed_audit": all(checks.values())})
        rows.append(info)
        del candidate
        torch.cuda.empty_cache()
        cumulative_graph_seconds += info["graph_forward_seconds"] + info["graph_gradient_seconds"]
        if cumulative_graph_seconds > 360:
            break
    assert core.state_hash(model) == model_hash
    assert core.file_hash(core.CHECKPOINT) == expected_hash
    assert {int(item["step"]) for item in optimizer.state.values()} == {755}
    passing = [row["rk4_steps_per_window"] for row in rows if row["pass_to_cross_chain_seed_audit"]]
    runtime_pass = cumulative_graph_seconds <= 360 and len(rows) == 2
    status = ("PASS_TO_CROSS_CHAIN_SEED_AUDIT_ONLY" if passing and runtime_pass
              else "STOP_LOW_STEP_GRADIENT_PROXY_GATE")
    result = {
        "status": status,
        "script_sha256": file_hash(__file__),
        "checkpoint_sha256": expected_hash,
        "model_state_sha256": model_hash,
        "train_indices": TRAIN_INDICES,
        "axis_angle_stats_id": opt.axis_angle_stats_id,
        "gpu_name": torch.cuda.get_device_name(device),
        "initial_free_mib": free_bytes / 1024**2,
        "process_cap_mib": cap_bytes / 1024**2,
        "adam_loaded": True,
        "reference_50": reference_info,
        "candidate_rows": rows,
        "passing_steps": passing,
        "cumulative_graph_seconds": cumulative_graph_seconds,
        "cumulative_graph_time_gate_seconds": 360,
        "cumulative_graph_time_gate_passed": runtime_pass,
        "optimizer_state_step_before_after": [755, 755],
        "optimizer_step_called": False,
        "weights_unchanged": True,
        "validation_rows_read": 0,
        "limitations": ["One GT-prefix train chain and one stochastic seed only.",
                        "Temporary equal-weight dual-modal diagnostic target, not formal training loss.",
                        "No optimizer step, cross-chain/seed confirmation or output-quality validation."],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
