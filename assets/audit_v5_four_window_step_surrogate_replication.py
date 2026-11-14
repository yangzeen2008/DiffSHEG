"""Bounded 2x2 zero-update gradient replication of low-step RK4 against 50."""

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


OUT = core.BASE / "four_window_step_surrogate_replication.json"
PREVIOUS = core.BASE / "four_window_step_surrogate_gradient_gate.json"
CHAINS = (5000, 15000)
SEEDS = (1207, 3059)
STEPS = (50, 4, 8)
GROUPS = ("encoder_aud", "encoder_exp", "encoder_ges", "other")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(reference, candidate):
    if min(reference[1], candidate[1]) <= 0:
        raise ValueError("zero gradient norm")
    cosine = reference[0] / math.sqrt(reference[1] * candidate[1])
    ratio = math.sqrt(candidate[1] / reference[1])
    if not math.isfinite(cosine) or not math.isfinite(ratio):
        raise ValueError("nonfinite gradient comparison")
    return {"cosine": cosine, "norm_ratio": ratio}


def group_comparisons(named, reference, candidate):
    buckets = {group: [0.0, 0.0, 0.0] for group in (*GROUPS, "all")}
    for (name, _), ref_grad, cand_grad in zip(named, reference[:-1], candidate[:-1]):
        group = next((key for key in GROUPS[:-1] if name.startswith(key + ".")), "other")
        left = ref_grad.double().reshape(-1)
        right = cand_grad.double().reshape(-1)
        terms = (float(torch.dot(left, right)), float(torch.dot(left, left)),
                 float(torch.dot(right, right)))
        for key in (group, "all"):
            for index, term in enumerate(terms):
                buckets[key][index] += term
    result = {}
    for key, (dot, ref_sq, cand_sq) in buckets.items():
        result[key] = compare((dot, ref_sq), (dot, cand_sq))
        result[key]["reference_norm"] = math.sqrt(ref_sq)
        result[key]["candidate_norm"] = math.sqrt(cand_sq)
    left = reference[-1].double().reshape(-1)
    right = candidate[-1].double().reshape(-1)
    terms = (float(torch.dot(left, right)), float(torch.dot(left, left)),
             float(torch.dot(right, right)))
    prefix = compare((terms[0], terms[1]), (terms[0], terms[2]))
    prefix["reference_norm"] = math.sqrt(terms[1])
    prefix["candidate_norm"] = math.sqrt(terms[2])
    checks = {
        "all_cosine_ge_0_95": result["all"]["cosine"] >= 0.95,
        "three_groups_cosine_ge_0_90": all(result[key]["cosine"] >= 0.90
                                            for key in GROUPS[:-1]),
        "three_groups_norm_ratio_0_80_to_1_25": all(
            0.80 <= result[key]["norm_ratio"] <= 1.25 for key in GROUPS[:-1]),
        "prefix_cosine_ge_0_90": prefix["cosine"] >= 0.90,
        "prefix_norm_ratio_0_80_to_1_25": 0.80 <= prefix["norm_ratio"] <= 1.25,
    }
    return {"groups": result, "known_prefix": prefix, "checks": checks,
            "passed": all(checks.values())}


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
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    assert previous["status"] == "PASS_TO_CROSS_CHAIN_SEED_AUDIT_ONLY"
    assert previous["passing_steps"] == [4, 8]
    checkpoint_hash = previous["checkpoint_sha256"]
    assert digest(core.CHECKPOINT) == checkpoint_hash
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
    assert model_hash == previous["model_state_sha256"]
    optimizer = torch.optim.Adam(parameters, lr=opt.lr)
    optimizer.load_state_dict(source["opt_encoder"])
    assert {int(item["step"]) for item in optimizer.state.values()} == {755}
    del source
    gc.collect()
    sampler = core.FlowMatching(opt)

    def physical_velocity(sequence):
        axis_angle = (sequence[..., :141] * std + mean).reshape(1, 60, 47, 3)
        matrices = rot_cvt.axis_angle_to_matrix(axis_angle)
        relative = matrices[:, :-1].transpose(-1, -2) @ matrices[:, 1:]
        return rot_cvt.matrix_to_axis_angle(relative)[:, 19:59]

    def rematerialized_model(x, timesteps, **model_kwargs):
        explicit_gt = model_kwargs["y"]["gt"]

        def velocity(state, prefix_gt):
            local_kwargs = dict(model_kwargs)
            local_kwargs["y"] = {"gt": prefix_gt,
                                 "outpainting_mask": model_kwargs["y"]["outpainting_mask"]}
            return model(state, timesteps=timesteps, **local_kwargs)

        return checkpoint(velocity, x, explicit_gt, use_reentrant=False,
                          preserve_rng_state=True)

    def prepare_chain(start):
        rows = [train[index] for index in range(start, start + 4)]
        motions = [torch.cat((row["pose_axis_angle"], row["facial"]), dim=-1)
                   .unsqueeze(0).to(device) for row in rows]
        assert all(item.shape == (1, 34, 192) for item in motions)
        assert all(float((motions[i][:, 10:34] - motions[i + 1][:, :24]).abs().max()) == 0
                   for i in range(3))
        assert all(torch.equal(rows[0]["id"], row["id"]) for row in rows[1:])
        features = []
        for row in rows:
            audio = row["aud_feat"].unsqueeze(0).to(device)
            hubert = row["pretrain_aud_feat"].unsqueeze(0).to(device)
            person = F.one_hot(row["id"].long().reshape(-1),
                               num_classes=opt.speaker_dim).float().to(device)
            assert audio.shape == (1, 34, 128) and hubert.shape == (1, 34, 1024)
            features.append({"audio_emb": audio, "person_id": person,
                             "length": torch.tensor([34], device=device, dtype=torch.long),
                             "add_cond": {"pretrain_aud_feat": hubert}, "pe_type": opt.PE})
        gt_sequence = torch.cat([motions[0][:, :20]] +
                                [motion[:, 20:30] for motion in motions], dim=1)
        assert gt_sequence.shape == (1, 60, 192)
        return motions, features, gt_sequence

    result = {"status": "RUNNING", "script_sha256": digest(__file__),
              "checkpoint_sha256": checkpoint_hash, "model_state_sha256": model_hash,
              "chains": CHAINS, "seeds": SEEDS, "steps": STEPS,
              "axis_angle_stats_id": opt.axis_angle_stats_id,
              "gpu_name": torch.cuda.get_device_name(device),
              "initial_free_mib": free_bytes / 1024**2, "process_cap_mib": cap_mib,
              "cases": [], "cumulative_graph_seconds": 0.0,
              "cumulative_graph_time_gate_seconds": 900,
              "optimizer_step_called": False, "validation_rows_read": 0}
    active_steps = {4, 8}

    def run_step(steps, motions, features, gt_sequence, known, mask, gt_velocity):
        sampler.sample_steps = steps
        prefix = {"gt": known, "outpainting_mask": mask}
        outputs = []
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.enable_grad():
            for index, row_kwargs in enumerate(features):
                kwargs = dict(row_kwargs)
                kwargs["y"] = prefix
                output = type(sampler).sample_with_inpaint.__wrapped__(
                    sampler, rematerialized_model, motions[index].shape, kwargs,
                    prefix, progress=False, device=device)
                assert output.shape == (1, 34, 192)
                assert torch.equal(output[:, :20], prefix["gt"][:, :20])
                outputs.append(output)
                if index < 3:
                    prefix = make_prefix_inpaint(
                        torch.zeros_like(motions[index + 1]), output, 20, lookahead_frames=4)
                    assert float((prefix["gt"][:, :20] - output[:, 10:30]).abs().max()) == 0
                    assert not prefix["gt"][:, 20:].any()
                    assert not prefix["outpainting_mask"][:, 20:].any()
            prediction = torch.cat([known[:, :20]] +
                                   [item[:, 20:30] for item in outputs], dim=1)
            assert prediction.shape == gt_sequence.shape
            gesture_error = physical_velocity(prediction) - gt_velocity
            gesture_loss = torch.fft.rfft(gesture_error, dim=1,
                                          norm="ortho")[:, 1:3].abs().square().mean()
            pred_face = prediction[..., 141:] * face_std
            truth_face = gt_sequence[..., 141:] * face_std
            face_error = ((pred_face[:, 1:] - pred_face[:, :-1])
                          - (truth_face[:, 1:] - truth_face[:, :-1]))[:, 19:59]
            expression_loss = torch.fft.rfft(face_error, dim=1,
                                             norm="ortho")[:, 1:3].abs().square().mean()
            objective = gesture_loss + expression_loss
        torch.cuda.synchronize()
        forward_seconds = time.perf_counter() - started
        assert all(bool(torch.isfinite(value)) and bool(value > 0) for value in
                   (gesture_loss, expression_loss, objective))
        started = time.perf_counter()
        gradients = torch.autograd.grad(objective, (*parameters, known), allow_unused=True)
        torch.cuda.synchronize()
        gradient_seconds = time.perf_counter() - started
        assert len(gradients) == 553
        assert all(grad is not None and bool(torch.isfinite(grad).all())
                   and bool(torch.count_nonzero(grad)) for grad in gradients)
        assert all(parameter.grad is None for parameter in parameters)
        peak_mib = torch.cuda.max_memory_allocated(device) / 1024**2
        assert cap_mib - peak_mib >= 1024
        values = {"gesture": float(gesture_loss.detach()),
                  "expression": float(expression_loss.detach()),
                  "joint": float(objective.detach())}
        return gradients, {"rk4_steps_per_window": steps, "objective": values,
                           "model_calls_total": 16 * steps,
                           "graph_forward_seconds": forward_seconds,
                           "graph_gradient_seconds": gradient_seconds,
                           "peak_allocated_mib": peak_mib}

    try:
        for start in CHAINS:
            motions, features, gt_sequence = prepare_chain(start)
            gt_velocity = physical_velocity(gt_sequence).detach()
            for seed in SEEDS:
                torch.manual_seed(seed)
                rng = torch.cuda.get_rng_state(device)
                known = torch.zeros_like(motions[0])
                known[:, :20] = motions[0][:, :20]
                known = known.detach().requires_grad_(True)
                mask = torch.zeros_like(known, dtype=torch.bool)
                mask[:, :20] = True
                case = {"train_indices": list(range(start, start + 4)), "seed": seed}
                torch.cuda.set_rng_state(rng, device)
                reference_gpu, reference_info = run_step(
                    50, motions, features, gt_sequence, known, mask, gt_velocity)
                reference = tuple(grad.detach().cpu().clone() for grad in reference_gpu)
                del reference_gpu
                torch.cuda.empty_cache()
                case["reference_50"] = reference_info
                result["cumulative_graph_seconds"] += (
                    reference_info["graph_forward_seconds"] +
                    reference_info["graph_gradient_seconds"])
                case["candidates"] = []
                for steps in (4, 8):
                    if steps not in active_steps:
                        continue
                    if result["cumulative_graph_seconds"] > 900:
                        break
                    torch.cuda.set_rng_state(rng, device)
                    candidate_gpu, info = run_step(
                        steps, motions, features, gt_sequence, known, mask, gt_velocity)
                    candidate = tuple(grad.detach().cpu() for grad in candidate_gpu)
                    del candidate_gpu
                    info.update(group_comparisons(named, reference, candidate))
                    case["candidates"].append(info)
                    if not info["passed"]:
                        active_steps.remove(steps)
                    result["cumulative_graph_seconds"] += (
                        info["graph_forward_seconds"] + info["graph_gradient_seconds"])
                    del candidate
                    torch.cuda.empty_cache()
                del reference
                result["cases"].append(case)
                print(f"completed chain {start} seed {seed}; "
                      f"graph_seconds={result['cumulative_graph_seconds']:.2f}", flush=True)
                if result["cumulative_graph_seconds"] > 900 or not active_steps:
                    break
            if result["cumulative_graph_seconds"] > 900 or not active_steps:
                break
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["status"] = "STOP_REPLICATION_ERROR"

    result["completed_four_cases"] = len(result["cases"]) == 4
    result["cumulative_graph_time_gate_passed"] = result["cumulative_graph_seconds"] <= 900
    result["passing_steps"] = [steps for steps in (4, 8) if steps in active_steps
                               and result["completed_four_cases"]
                               and all(any(row["rk4_steps_per_window"] == steps and row["passed"]
                                           for row in case["candidates"])
                                       for case in result["cases"])]
    result["weights_unchanged"] = core.state_hash(model) == model_hash
    result["checkpoint_unchanged"] = digest(core.CHECKPOINT) == checkpoint_hash
    result["optimizer_state_step_before_after"] = [755,
        sorted({int(item["step"]) for item in optimizer.state.values()})]
    if ("error" not in result and result["completed_four_cases"]
            and result["cumulative_graph_time_gate_passed"]
            and result["weights_unchanged"] and result["checkpoint_unchanged"]
            and result["optimizer_state_step_before_after"] == [755, [755]]
            and result["passing_steps"]):
        result["status"] = "PASS_TO_FORMAL_LOSS_AUDIT_ONLY"
    elif "error" not in result:
        result["status"] = "STOP_LOW_STEP_CROSS_CHAIN_SEED_GATE"
    result["limitations"] = [
        "Four train cases only, GT first-prefix and a diagnostic objective.",
        "No formal FM+temporal loss, optimizer update, validation or output-quality ranking.",
        "No training or inference default change."]
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "passing_steps": result["passing_steps"],
                      "completed_cases": len(result["cases"]),
                      "cumulative_graph_seconds": result["cumulative_graph_seconds"],
                      "error": result.get("error")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
