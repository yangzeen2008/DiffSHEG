"""R-022 fixed, no-update finite-difference temporal coupling probe."""

import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
from probe_local_v5_gradients import FlowMatching, UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import BASE, ROOT, batch
from utils.prefix_conditioning import make_training_prefix_condition
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


OUT = BASE / "bridge_free_temporal_coupling"
INDICES = (12000, 32000)
FRAMES = (24, 27)
JOINTS = ("LArm1", "RArm1")
TIME = 0.22
DELTAS = (0.05, 0.10)
NAMES = tuple(CANONICAL_SPINE_NECK_141_JOINTS)
ARMS = ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand")
ARM_CHANNELS = [3 * NAMES.index(name) + axis for name in ARMS for axis in range(3)]


def finite_response(model, state, kwargs, sample_index, frame, joint, delta):
    perturbation = torch.zeros_like(state)
    channels = slice(3 * NAMES.index(joint), 3 * NAMES.index(joint) + 3)
    perturbation[sample_index, frame, channels] = delta / np.sqrt(3.0)
    times = torch.full((state.shape[0],), TIME * 1000, device=state.device)
    plus = model(state + perturbation, timesteps=times, **kwargs)
    minus = model(state - perturbation, timesteps=times, **kwargs)
    return ((plus - minus) / (2 * delta))[sample_index, 20:30, ARM_CHANNELS].detach().cpu()


def response_metrics(value, source_frame):
    norms = torch.linalg.vector_norm(value.float(), dim=-1)
    local = source_frame - 20
    near = sum(float(norms[i]) for i in range(10) if 0 < abs(i - local) <= 2)
    own = float(norms[local])
    return {"per_commit_frame_norm": [float(x) for x in norms],
            "self_norm": own, "near_norm_sum": near,
            "near_to_self": near / own if own > 1e-6 else None}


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
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for matched archived pink-model sampling")
    screen = BASE / "gesture_only_low_lr_screen"
    protocol = json.loads((screen / "protocol.json").read_text(encoding="utf-8"))
    prior = json.loads((screen / "report.json").read_text(encoding="utf-8"))
    source_path = ROOT / "checkpoints/beat" / pilot.PILOT / "model/ckpt_e004.tar"
    candidate_path = screen / "screen_candidate_weights.pt"
    assert file_hash(source_path) == protocol["checkpoint_sha256"]
    assert pilot.code_fingerprint() == protocol["source_code_sha256"]
    candidate_hash = file_hash(candidate_path)
    source = torch.load(source_path, map_location="cpu")
    candidate = torch.load(candidate_path, map_location="cpu")
    assert candidate["status"] == "SCREEN_CANDIDATE_NOT_PRODUCTION"
    assert candidate["source_checkpoint_sha256"] == protocol["checkpoint_sha256"]
    assert candidate["config"] == source["config"]
    validate_training_logic_checkpoint(candidate["config"])
    opt = SimpleNamespace(**candidate["config"])
    opt.device, opt.mode, opt.is_train, opt.resume = torch.device("cuda:0"), "test", False, False
    opt.mean_pose_path = str(ROOT / "data/BEAT/beat_cache" / pilot.CACHE / "train") + "/"
    opt.train_data_path = opt.mean_pose_path
    opt.new_cache = opt.rebuild_motion_cache = False
    assert (opt.fm_solver, opt.fm_sample_steps, opt.n_poses) == ("rk4", 50, 34)
    assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg,
            opt.fm_rotation_smoothing_strength) == (0, 0, 0)
    train = BeatDataset(opt, "train", build_cache=False)
    assert validate_axis_angle_stats(opt.train_data_path) == opt.axis_angle_stats_id
    assert len(train) == 38468
    data, cond, _ = batch([train[i] for i in INDICES], opt.device)
    torch.manual_seed(2468)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                        num_frames=opt.n_poses, num_layers=opt.num_layers,
                        latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                        no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(candidate["encoder"], strict=True)
    model.to(opt.device).eval()
    initial_hash = state_hash(model)
    assert initial_hash == prior["adapted_state_sha256"]
    del source, candidate
    torch.manual_seed(77123)
    prefix = make_training_prefix_condition(data[1], prefix_frames=20,
        unconditional_probability=0.0, context_noise_std=0.02)
    assert prefix["outpainting_mask"][:, :20].all()
    assert not prefix["outpainting_mask"][:, 20:].any()
    kwargs = {"audio_emb": data[0], "person_id": data[2],
              "length": torch.full((len(INDICES),), 34, device=opt.device, dtype=torch.long),
              "add_cond": cond, "pe_type": opt.PE, "y": prefix}
    states = {}
    calls = 0

    def observed(x, timesteps, **model_kwargs):
        nonlocal calls
        t = float(timesteps[0].item() / 1000)
        if calls % 4 == 0 and (abs(t - 1.0) < 1e-6 or abs(t - TIME) < 1e-6):
            states[round(t, 2)] = x.detach().clone()
        calls += 1
        return model(x, timesteps=timesteps, **model_kwargs)

    torch.manual_seed(1234)
    with torch.inference_mode():
        final = FlowMatching(opt).sample_with_inpaint(
            observed, data[1].shape, kwargs, prefix, progress=False, device=opt.device)
        assert calls == 200 and set(states) == {1.0, TIME}
        assert torch.isfinite(final).all()
        clean = torch.where(prefix["outpainting_mask"], prefix["gt"], data[1])
        bridge = (1.0 - TIME) * clean + TIME * states[1.0]
        free = states[TIME]
        prefix_max_abs = float((bridge[:, :20] - free[:, :20]).abs().max())
        assert prefix_max_abs < 2e-6
        rows = []
        for sample_index, index in enumerate(INDICES):
            for frame in FRAMES:
                for joint in JOINTS:
                    state_reports = {}
                    for label, state in (("bridge", bridge), ("free", free)):
                        small = finite_response(model, state, kwargs, sample_index, frame, joint, DELTAS[0])
                        large = finite_response(model, state, kwargs, sample_index, frame, joint, DELTAS[1])
                        linearity_error = float(torch.linalg.vector_norm(small-large) /
                                                torch.linalg.vector_norm(small).clamp_min(1e-12))
                        state_reports[label] = {**response_metrics(small, frame),
                                                "linearity_relative_error": linearity_error}
                    b, f = state_reports["bridge"], state_reports["free"]
                    valid = (b["near_to_self"] is not None and f["near_to_self"] is not None
                             and b["linearity_relative_error"] <= 0.1
                             and f["linearity_relative_error"] <= 0.1
                             and b["near_to_self"] > 1e-6)
                    ratio = f["near_to_self"] / b["near_to_self"] if valid else None
                    rows.append({"train_index": index, "frame": frame, "joint": joint,
                                 "bridge": b, "free": f, "valid": valid,
                                 "free_to_bridge_near_self_ratio": ratio})
    assert len(rows) == 8
    valid_rows = [row for row in rows if row["valid"]]
    attenuated = [row for row in valid_rows if row["free_to_bridge_near_self_ratio"] <= 0.5]
    median_ratio = float(np.median([row["free_to_bridge_near_self_ratio"] for row in valid_rows])) if valid_rows else None
    gate = len(valid_rows) >= 6 and len(attenuated) >= 6 and median_ratio <= 0.5
    assert state_hash(model) == initial_hash
    assert file_hash(source_path) == protocol["checkpoint_sha256"]
    assert file_hash(candidate_path) == candidate_hash
    result = {"status": "NO_UPDATE_BRIDGE_FREE_TEMPORAL_COUPLING_PROBE",
              "source_checkpoint_sha256": protocol["checkpoint_sha256"],
              "candidate_weights_sha256": candidate_hash,
              "model_state_sha256": initial_hash,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "train_indices": INDICES, "t": TIME, "frames": FRAMES,
              "joints": JOINTS, "deltas": DELTAS, "prefix_noise_std": 0.02,
              "sampler": "RK4/50; pure; no release/limit/smoothing",
              "model_calls_in_sampling": calls, "known_prefix_bridge_free_max_abs": prefix_max_abs,
              "rows": rows, "valid_count": len(valid_rows),
              "attenuated_count": len(attenuated), "median_free_to_bridge_near_self_ratio": median_ratio,
              "preregistered_free_specific_attenuation_gate": gate,
              "model_state_restored": True, "checkpoint_unchanged": True,
              "candidate_unchanged": True, "optimizer_instantiated": False,
              "optimizer_step_called": False, "seconds": time.perf_counter() - started,
              "limitations": ["Local finite differences in normalized input/output coordinates, not physical motion quality.",
                              "Two train windows and two arm joints only; no one-shot validation holdout.",
                              "A gate pass is a follow-up signal, not cause or training admission."]}
    OUT.mkdir()
    (OUT / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("valid_count", "attenuated_count", "median_free_to_bridge_near_self_ratio",
                       "preregistered_free_specific_attenuation_gate", "seconds")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
