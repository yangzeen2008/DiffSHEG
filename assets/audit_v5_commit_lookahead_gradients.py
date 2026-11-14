"""Bounded no-update gradient split on two real train windows at v5 E4.

The existing model and trainer are used unmodified. This reports only selected
shared gesture-layer gradients, not a full-optimizer or output-quality result.
"""

import hashlib
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import local_v5_pilot as pilot
from probe_local_v5_gradients import DDPMTrainer_beat, FlowMatching, UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import ROOT, BASE, batch
from datasets.beat import BeatDataset
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
from utils.prefix_conditioning import anchor_known_prefix, future_derivative_mask, make_training_prefix_condition
from utils.temporal_training import temporal_frame_weights, temporal_joint_weights


OUT = BASE / "commit_lookahead_gradient_audit_v2.json"
INDICES = (27000, 27001)
TERMS = ((1, "velocity", "loss_vel_rec", "vel_loss_weight"),
         (2, "acceleration", "loss_acc_rec", "acc_loss_weight"),
         (3, "jerk", "loss_jerk_rec", "jerk_loss_weight"))
NAMES = tuple(CANONICAL_SPINE_NECK_141_JOINTS)
ARM_NAMES = {"RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand"}
GROUPS = {
    "arm8": tuple(i for i, name in enumerate(NAMES) if name in ARM_NAMES),
    "fingers36": tuple(i for i, name in enumerate(NAMES) if "Hand" in name and name not in ("LHand", "RHand")),
    "torso3": tuple(i for i, name in enumerate(NAMES) if name not in ARM_NAMES and "Hand" not in name),
}
assert tuple(map(len, GROUPS.values())) == (8, 36, 3)


def vector(grads, parameters):
    return torch.cat([(grad.detach().float().cpu().reshape(-1) if grad is not None else
                       torch.zeros_like(parameter, device="cpu", dtype=torch.float32).reshape(-1))
                      for grad, parameter in zip(grads, parameters)])


def cosine(first, second):
    norm = float(torch.linalg.vector_norm(first) * torch.linalg.vector_norm(second))
    return max(-1.0, min(1.0, float(torch.dot(first, second) / norm))) if norm else None


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    started = time.perf_counter()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    checkpoint = ROOT / "checkpoints/beat" / pilot.PILOT / "model/ckpt_e004.tar"
    binding = json.loads((BASE / "generated_history_screen/protocol.json").read_text(encoding="utf-8"))
    assert file_hash(checkpoint) == binding["checkpoint_sha256"]
    assert pilot.code_fingerprint() == binding["source_code_sha256"]
    print("checkpoint and code bound", round(time.perf_counter() - started, 1), flush=True)
    source = torch.load(checkpoint, map_location="cpu")
    opt = SimpleNamespace(**source["config"])
    opt.device, opt.mode, opt.is_train, opt.resume = torch.device("cuda:0"), "test", False, False
    opt.mean_pose_path = str(ROOT / "data/BEAT/beat_cache" / pilot.CACHE / "train") + "/"
    opt.train_data_path = opt.mean_pose_path
    opt.new_cache = opt.rebuild_motion_cache = False
    opt.gradient_diagnostics_every = 0
    opt.batch_size, opt.grad_accum_steps = len(INDICES), 1
    assert (opt.n_poses, opt.fm_prefix_frames, opt.fm_future_lookahead_frames) == (34, 20, 4)
    assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength) == (0, 0, 0)
    assert (opt.temporal_arm_weight, opt.temporal_forearm_weight) == (4.0, 6.0)
    assert (opt.temporal_free_tail_frames, opt.temporal_free_tail_weight) == (14, 2.0)
    assert (opt.temporal_boundary_prefix_frames, opt.temporal_boundary_radius,
            opt.temporal_boundary_weight) == (20, 2, 4.0)
    dataset = BeatDataset(opt, "train", build_cache=False)
    assert len(dataset) == 38468
    data, cond, sem = batch([dataset[i] for i in INDICES], opt.device)
    print("real train batch bound", round(time.perf_counter() - started, 1), flush=True)
    torch.manual_seed(2468)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
        num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
        no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source["encoder"], strict=True)
    model.to(opt.device).train()
    initial_state = state_hash(model)
    trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt, trainer.device, trainer.epoch = opt, opt.device, 4
    trainer.encoder, trainer.diffusion = model, FlowMatching(opt)
    trainer.mse_criterion = torch.nn.MSELoss(reduction="none")
    trainer.axis_angle_mean = torch.from_numpy(dataset.mean_pose_axis_angle).float()
    trainer.axis_angle_std = torch.from_numpy(dataset.std_pose_axis_angle).float().clamp_min(.01)
    trainer.face_std, trainer.in_sem = dataset.std_facial, sem
    torch.manual_seed(100000)
    prefix = make_training_prefix_condition(data[1], prefix_frames=20,
        unconditional_probability=0.0, context_noise_std=.02)
    assert prefix["outpainting_mask"][:, :20].all() and not prefix["outpainting_mask"][:, 20:].any()
    trainer.forward(data, add_cond=cond, inpaint_dict=prefix)
    losses = trainer.backward_G()
    print("forward and losses complete", round(time.perf_counter() - started, 1), flush=True)
    anchored = anchor_known_prefix(trainer.fake_x0, trainer.real_x0, trainer.fm_prefix_condition)
    fake = trainer._gesture_angular_kinematics(anchored)
    real = trainer._gesture_angular_kinematics(trainer.real_x0)
    joint_weights = temporal_joint_weights(opt.beat_cache_name, 47,
        arm_weight=opt.temporal_arm_weight, forearm_weight=opt.temporal_forearm_weight,
        device=opt.device, dtype=trainer.real_x0.dtype)
    split = {f"{region}_{group}": torch.zeros((), device=opt.device)
             for region in ("commit", "lookahead") for group in GROUPS}
    per_order = {}
    for (order, name, term, weight_name), pred, target in zip(TERMS, fake, real):
        mask = future_derivative_mask(trainer.src_mask, trainer.fm_prefix_condition, order=order)
        endpoints = torch.arange(order, 34, device=opt.device)
        assert mask.shape[1] == len(endpoints)
        assert bool((mask[:, endpoints < 20] == 0).all())
        frame_weights = temporal_frame_weights(mask.shape[1],
            free_tail_frames=opt.temporal_free_tail_frames,
            free_tail_weight=opt.temporal_free_tail_weight,
            boundary_prefix_frames=opt.temporal_boundary_prefix_frames,
            boundary_radius=opt.temporal_boundary_radius,
            boundary_weight=opt.temporal_boundary_weight,
            derivative_order=order, device=opt.device, dtype=trainer.real_x0.dtype)
        weighted_mask = mask * frame_weights.unsqueeze(0)
        full_denominator = weighted_mask.sum(dim=1).clamp_min(1)
        assert torch.equal(full_denominator, torch.full_like(full_denominator, 46))
        error = (pred - target).square().mean(dim=-1)
        per_order[name] = {}
        for region, end_mask in (("commit", (endpoints >= 20) & (endpoints < 30)),
                                 ("lookahead", endpoints >= 30)):
            region_mask = weighted_mask * end_mask.unsqueeze(0)
            for group, indices in GROUPS.items():
                selected = list(indices)
                values = (error[:, :, selected] * joint_weights[selected]).sum(dim=-1) / joint_weights.sum()
                piece = float(getattr(opt, weight_name)) * (
                    (values * region_mask).sum(dim=1) / full_denominator).mean()
                split[f"{region}_{group}"] = split[f"{region}_{group}"] + piece
                per_order[name][f"{region}_{group}"] = float(piece.detach())
        assert abs(sum(per_order[name].values()) - float(trainer.loss_terms[term].detach())) < 1e-3
    expected = sum(float(trainer.loss_terms[term].detach()) for _, _, term, _ in TERMS)
    assert abs(sum(float(value.detach()) for value in split.values()) - expected) < 2e-3
    print("loss decomposition exact", round(time.perf_counter() - started, 1), flush=True)
    shared = {
        "input_embedding": model.encoder_ges.joint_embed.weight,
        "early_self_attention": model.encoder_ges.temporal_decoder_blocks[0].sa_block.query.weight,
        "late_self_attention": model.encoder_ges.temporal_decoder_blocks[-1].sa_block.query.weight,
    }
    parameters = list(shared.values())
    objectives = {**split,
        "gesture_temporal": sum(split.values()),
        "main_fm": trainer.loss_terms["loss_model_pred"],
        "x0_reconstruction": trainer.loss_terms["loss_x0_rec"],
        "arm_topk": trainer.loss_terms["loss_temporal_tail"]}
    gradients = {}
    for label, objective in objectives.items():
        values = torch.autograd.grad(objective, parameters, retain_graph=True, allow_unused=True)
        gradients[label] = {name: vector((grad,), (parameter,))
                            for (name, parameter), grad in zip(shared.items(), values)}
        print("gradient", label, round(time.perf_counter() - started, 1), flush=True)
    metrics = {}
    for label, by_layer in gradients.items():
        metrics[label] = {
            name: {"l2": float(torch.linalg.vector_norm(value)),
                   "cosine_to_temporal_total": cosine(value, gradients["gesture_temporal"][name]),
                   "l2_ratio_to_main_fm": float(torch.linalg.vector_norm(value)) /
                       max(float(torch.linalg.vector_norm(gradients["main_fm"][name])), 1e-12)}
            for name, value in by_layer.items()}
    comparisons = {}
    for group in GROUPS:
        comparisons[group] = {name: {
            "cosine_commit_vs_lookahead": cosine(gradients[f"commit_{group}"][name],
                                                   gradients[f"lookahead_{group}"][name]),
            "lookahead_to_commit_l2": (
                float(torch.linalg.vector_norm(gradients[f"lookahead_{group}"][name])) /
                max(float(torch.linalg.vector_norm(gradients[f"commit_{group}"][name])), 1e-12))}
            for name in shared}
    assert all(parameter.grad is None for parameter in model.parameters())
    with torch.no_grad():
        for name, buffer in model.named_buffers():
            buffer.copy_(source["encoder"][name].to(buffer.device))
    assert state_hash(model) == initial_state
    assert file_hash(checkpoint) == binding["checkpoint_sha256"]
    result = {
        "status": "REAL_BATCH_NO_UPDATE_COMMIT_LOOKAHEAD_GRADIENT_AUDIT",
        "supersedes": str((BASE / "commit_lookahead_gradient_audit.json").relative_to(ROOT)),
        "checkpoint_sha256": binding["checkpoint_sha256"],
        "source_code_sha256": binding["source_code_sha256"],
        "audit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cache": pilot.CACHE, "split": "train", "indices": INDICES,
        "batch_size": len(INDICES), "prefix_mode": "force conditional; same .02 known-context noise",
        "rng_seed_before_prefix_and_forward": 100000,
        "flow_matching_times": trainer.fm_training_times.detach().cpu().tolist(),
        "temporal_weights": {name: float(getattr(opt, name)) for *_, name in TERMS},
        "losses": losses, "per_order_split": per_order,
        "split_weighted_totals": {name: float(value.detach()) for name, value in split.items()},
        "shared_parameter_layers": list(shared), "gradient_metrics": metrics,
        "commit_lookahead_comparisons": comparisons,
        "model_state_restored_exactly": True, "checkpoint_unchanged": True,
        "optimizer_instantiated": False, "optimizer_step_called": False,
        "seconds": time.perf_counter() - started,
        "limitations": [
            "Only two conditional train windows and three selected shared gesture matrices; not a distributional gradient estimate or full-optimizer direction.",
            "Separate first-window unconditional mode is not audited here.",
            "Gradient conflicts in this one batch would require replication and do not prove generated jitter causation.",
            "No candidate was trained or evaluated, and R-016 one-shot holdout was not read.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "comparisons": comparisons,
                      "seconds": result["seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
