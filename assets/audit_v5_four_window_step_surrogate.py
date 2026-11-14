"""No-gradient four-window RK4 step-count trajectory screen against RK4/50."""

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
from utils.temporal_training import ARM_CHAIN_NAMES, gesture_joint_names
from utils.window_stitching import make_prefix_inpaint


OUT = core.BASE / "four_window_step_surrogate_trajectory_gate.json"
PRIOR = core.BASE / "four_window_dual_modal_50_step_gate.json"
TRAIN_INDICES = (1000, 1001, 1002, 1003)
CANDIDATES = (4, 8, 16, 32)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rms(value):
    return value.square().mean().sqrt()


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
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    assert prior["status"] == "PASS_BOUNDED_FOUR_WINDOW_RK4_50_DUAL_MODAL_GRAPH"
    expected_hash = prior["checkpoint_sha256"]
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
    assert all(motion.shape == (1, 34, 192) for motion in motions)
    gt_overlap = [float((motions[i][:, 10:34] - motions[i + 1][:, :24]).abs().max())
                  for i in range(3)]
    assert max(gt_overlap) == 0.0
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
    initial = {"gt": known, "outpainting_mask": mask}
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
    model_hash = core.state_hash(model)
    assert model_hash == prior["model_state_sha256"]
    del source
    gc.collect()
    sampler = core.FlowMatching(opt)
    names = gesture_joint_names(opt.beat_cache_name, 47)
    arm_indices = tuple(i for i, name in enumerate(names) if name in ARM_CHAIN_NAMES)
    assert len(arm_indices) == 8

    def rollout(steps):
        sampler.sample_steps = steps
        prefix = initial
        outputs, source_errors = [], []
        for index, row_kwargs in enumerate(features):
            kwargs = dict(row_kwargs)
            kwargs["y"] = prefix
            output = sampler.sample_with_inpaint(
                model, motions[index].shape, kwargs, prefix, progress=False, device=device)
            assert output.shape == (1, 34, 192)
            assert torch.equal(output[:, :20], prefix["gt"][:, :20])
            outputs.append(output)
            if index < 3:
                prefix = make_prefix_inpaint(
                    torch.zeros_like(motions[index + 1]), output, 20, lookahead_frames=4)
                error = float((prefix["gt"][:, :20] - output[:, 10:30]).abs().max())
                assert error == 0.0
                assert not prefix["gt"][:, 20:].any()
                assert not prefix["outpainting_mask"][:, 20:].any()
                source_errors.append(error)
        trajectory = torch.cat([known[:, :20]] + [item[:, 20:30] for item in outputs], dim=1)
        return outputs, trajectory, source_errors

    def rotation_matrices(sequence):
        axis_angle = (sequence[..., :141] * std + mean).reshape(1, 60, 47, 3)
        return rot_cvt.axis_angle_to_matrix(axis_angle)

    def physical_velocity(matrices):
        relative = matrices[:, :-1].transpose(-1, -2) @ matrices[:, 1:]
        return rot_cvt.matrix_to_axis_angle(relative)[:, 19:59]

    def spectral_amplitudes(velocity):
        spectrum = torch.fft.rfft(velocity[:, :, arm_indices], dim=1, norm="ortho")
        return {
            "low_0_1_hz": float(rms(spectrum[:, 1:3].abs())),
            "mid_1_3_hz": float(rms(spectrum[:, 3:8].abs())),
            "high_3_7_5_hz": float(rms(spectrum[:, 8:21].abs())),
        }

    def diagnostic_components(sequence, velocity):
        truth_velocity = physical_velocity(rotation_matrices(gt_sequence))
        gesture = float(torch.fft.rfft(velocity - truth_velocity, dim=1, norm="ortho")
                        [:, 1:3].abs().square().mean())
        pred_face = sequence[..., 141:] * face_std
        truth_face = gt_sequence[..., 141:] * face_std
        face_velocity_error = ((pred_face[:, 1:] - pred_face[:, :-1])
                               - (truth_face[:, 1:] - truth_face[:, :-1]))[:, 19:59]
        expression = float(torch.fft.rfft(face_velocity_error, dim=1, norm="ortho")
                           [:, 1:3].abs().square().mean())
        return {"gesture": gesture, "expression": expression}

    torch.manual_seed(921745)
    rng = torch.cuda.get_rng_state(device)
    trajectories, outputs_by_step, step_times, source_errors = {}, {}, {}, {}
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for steps in (50, *CANDIDATES):
            torch.cuda.set_rng_state(rng, device)
            torch.cuda.synchronize()
            started = time.perf_counter()
            outputs, trajectory, errors = rollout(steps)
            torch.cuda.synchronize()
            step_times[str(steps)] = time.perf_counter() - started
            trajectories[steps], outputs_by_step[steps], source_errors[str(steps)] = trajectory, outputs, errors
    assert all(errors == [0.0] * 3 for errors in source_errors.values())
    reference = trajectories[50]
    ref_matrices = rotation_matrices(reference)
    gt_matrices = rotation_matrices(gt_sequence)
    ref_to_gt_rotation = rot_cvt.matrix_to_axis_angle(
        ref_matrices[:, 20:].transpose(-1, -2) @ gt_matrices[:, 20:])
    ref_gt_mean_deg = float(torch.linalg.vector_norm(ref_to_gt_rotation, dim=-1).mean() * 180 / math.pi)
    ref_face_gt_rms = float(rms((reference[:, 20:, 141:] - gt_sequence[:, 20:, 141:]) * face_std))
    assert ref_gt_mean_deg > 0 and ref_face_gt_rms > 0
    ref_velocity = physical_velocity(ref_matrices)
    ref_bands = spectral_amplitudes(ref_velocity)
    ref_objective = diagnostic_components(reference, ref_velocity)
    assert all(value > 0 and math.isfinite(value) for value in (*ref_bands.values(), *ref_objective.values()))
    results = []
    for steps in CANDIDATES:
        trajectory = trajectories[steps]
        matrices = rotation_matrices(trajectory)
        relative = ref_matrices[:, 20:].transpose(-1, -2) @ matrices[:, 20:]
        angle_deg = torch.linalg.vector_norm(rot_cvt.matrix_to_axis_angle(relative), dim=-1) * 180 / math.pi
        mean_deg = float(angle_deg.mean())
        p95_deg = float(torch.quantile(angle_deg.flatten(), 0.95))
        face_diff_rms = float(rms((trajectory[:, 20:, 141:] - reference[:, 20:, 141:]) * face_std))
        velocity = physical_velocity(matrices)
        bands = spectral_amplitudes(velocity)
        objectives = diagnostic_components(trajectory, velocity)
        band_relative = {key: abs(value / ref_bands[key] - 1) for key, value in bands.items()}
        objective_relative = {key: abs(value / ref_objective[key] - 1)
                              for key, value in objectives.items()}
        four_output_max_abs = [float((left - right).abs().max()) for left, right in
                               zip(outputs_by_step[steps], outputs_by_step[50])]
        checks = {
            "rotation_mean_relative_to_50_gt_le_0_10": mean_deg / ref_gt_mean_deg <= 0.10,
            "rotation_p95_deg_le_5": p95_deg <= 5.0,
            "expression_rms_relative_to_50_gt_le_0_10": face_diff_rms / ref_face_gt_rms <= 0.10,
            "all_three_arm_bands_relative_le_0_10": all(value <= 0.10 for value in band_relative.values()),
            "both_diagnostic_components_relative_le_0_10": all(value <= 0.10 for value in objective_relative.values()),
        }
        numeric = [mean_deg, p95_deg, face_diff_rms, *band_relative.values(),
                   *objective_relative.values(), *four_output_max_abs]
        assert all(math.isfinite(value) for value in numeric)
        results.append({
            "rk4_steps_per_window": steps,
            "four_window_full_output_max_abs_normalized": four_output_max_abs,
            "rotation_mean_degrees_to_50": mean_deg,
            "rotation_p95_degrees_to_50": p95_deg,
            "rotation_mean_ratio_to_50_gt_mean": mean_deg / ref_gt_mean_deg,
            "expression_raw_rms_to_50": face_diff_rms,
            "expression_rms_ratio_to_50_gt_rms": face_diff_rms / ref_face_gt_rms,
            "arm_band_amplitude": bands,
            "arm_band_relative_to_50": band_relative,
            "diagnostic_components": objectives,
            "diagnostic_relative_to_50": objective_relative,
            "checks": checks,
            "pass_to_gradient_audit": all(checks.values()),
        })
    peak = torch.cuda.max_memory_allocated(device)
    assert cap_bytes - peak >= 1024**3
    assert core.state_hash(model) == model_hash
    assert core.file_hash(core.CHECKPOINT) == expected_hash
    assert (opt.expression_only, opt.expCondition_gesture_only, opt.gesture_only) == (False, None, False)
    passed = [row["rk4_steps_per_window"] for row in results if row["pass_to_gradient_audit"]]
    report = {
        "status": "PASS_TO_GRADIENT_DIRECTION_AUDIT_ONLY" if passed else "STOP_LOW_STEP_TRAJECTORY_PROXY_GATE",
        "script_sha256": file_hash(__file__),
        "checkpoint_sha256": expected_hash,
        "model_state_sha256": model_hash,
        "train_indices": TRAIN_INDICES,
        "axis_angle_stats_id": opt.axis_angle_stats_id,
        "gpu_name": torch.cuda.get_device_name(device),
        "initial_free_mib": free_bytes / 1024**2,
        "process_cap_mib": cap_bytes / 1024**2,
        "peak_allocated_mib": peak / 1024**2,
        "remaining_to_cap_mib": (cap_bytes - peak) / 1024**2,
        "gt_overlap_max_abs": gt_overlap,
        "prefix_source_max_abs_by_step": source_errors,
        "step_rollout_seconds": step_times,
        "reference_50_to_gt_rotation_mean_degrees": ref_gt_mean_deg,
        "reference_50_to_gt_expression_raw_rms": ref_face_gt_rms,
        "reference_50_arm_band_amplitude": ref_bands,
        "reference_50_diagnostic_components": ref_objective,
        "candidate_rows": results,
        "passing_candidate_steps": passed,
        "optimizer_instantiated": False,
        "optimizer_step_called": False,
        "weights_unchanged": True,
        "validation_rows_read": 0,
        "limitations": ["One GT-prefix train chain and one stochastic seed only.",
                        "No gradient-direction comparison or training loss has been validated.",
                        "Trajectory similarity to RK4/50 is not motion naturalness or GT fidelity."],
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
