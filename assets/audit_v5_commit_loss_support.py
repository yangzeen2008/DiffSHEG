"""Read-only checkpoint-bound audit of v5 loss support versus committed frames.

The checkpoint is read only for configuration and hash binding; no model is
instantiated, no GPU calculation is performed, and no training update occurs.
Source-contract assertions fail closed if inspected definitions change.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("beat_bvh_layout_readonly", ROOT / "datasets/beat_bvh_layout.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)

BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
CHECKPOINT = ROOT / "checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/model/ckpt_e004.tar"
OUT = BASE / "commit_loss_support_audit_v2.json"


def inspect():
    expected = json.loads((BASE / "generated_history_screen/protocol.json").read_text(encoding="utf-8"))
    checkpoint_hash = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    assert checkpoint_hash == expected["checkpoint_sha256"]
    saved = torch.load(CHECKPOINT, map_location="cpu")
    config = saved["config"]
    del saved
    prefix_source = (ROOT / "utils/prefix_conditioning.py").read_text(encoding="utf-8")
    temporal_source = (ROOT / "utils/temporal_training.py").read_text(encoding="utf-8")
    trainer_source = (ROOT / "trainers/ddpm_beat_trainer.py").read_text(encoding="utf-8")
    assert "mask = valid_frames[:, :-order] * valid_frames[:, order:]" in prefix_source
    assert "endpoint_is_free = ~known_frame_mask(condition)[:, order:]" in prefix_source
    assert "mask = mask * endpoint_is_free.to(mask.dtype)" in prefix_source
    assert "weights = torch.ones(frame_count, device=device, dtype=dtype)" in temporal_source
    assert "weights = torch.ones(joint_count, device=device, dtype=dtype)" in temporal_source
    assert "self._weighted_gesture_temporal_loss(fake_vel, real_vel)" in trainer_source
    assert "self._weighted_gesture_temporal_loss(fake_acc, real_acc)" in trainer_source
    assert "self._weighted_gesture_temporal_loss(fake_jerk, real_jerk)" in trainer_source
    prefix = int(config["fm_prefix_frames"])
    lookahead = int(config["fm_future_lookahead_frames"])
    frames = int(config["n_poses"])
    commit = frames - prefix - lookahead
    assert (frames, prefix, commit, lookahead) == (34, 20, 10, 4)
    assert bool(config["fm_prefix_condition"])
    assert bool(config["fm_prefix_loss_free_only"])
    assert float(config["fm_prefix_unconditional_prob"]) == .2
    assert int(config["net_dim_pose"]) == 192
    assert int(config["temporal_free_tail_frames"]) == 14
    assert float(config["temporal_free_tail_weight"]) == 2.0
    assert int(config["temporal_boundary_prefix_frames"]) == 20
    assert int(config["temporal_boundary_radius"]) == 2
    assert float(config["temporal_boundary_weight"]) == 4.0
    masks = {}
    for order, name in ((1, "velocity"), (2, "acceleration"), (3, "jerk")):
        endpoints = [index + order for index in range(frames - order)
                     if index + order >= prefix]
        assert endpoints == list(range(prefix, frames))
        weights = [1.0] * (frames - order)
        for index in range(len(weights) - int(config["temporal_free_tail_frames"]), len(weights)):
            weights[index] *= float(config["temporal_free_tail_weight"])
        center = prefix - order
        radius = int(config["temporal_boundary_radius"])
        for index in range(max(0, center - radius), min(len(weights), center + radius + 1)):
            weights[index] *= float(config["temporal_boundary_weight"])
        selected_weights = [weights[endpoint - order] for endpoint in endpoints]
        committed = [endpoint < prefix + commit for endpoint in endpoints]
        commit_weight = float(sum(weight for weight, keep in zip(selected_weights, committed) if keep))
        lookahead_weight = float(sum(weight for weight, keep in zip(selected_weights, committed) if not keep))
        assert (commit_weight, lookahead_weight) == (38.0, 8.0)
        masks[name] = {
            "free_endpoint_indices": endpoints,
            "committed_endpoint_count": int(sum(committed)),
            "discarded_lookahead_endpoint_count": int(len(committed) - sum(committed)),
            "free_endpoint_weights": selected_weights,
            "committed_weight_sum": commit_weight,
            "lookahead_weight_sum": lookahead_weight,
            "lookahead_weight_share_of_conditional_loss": lookahead_weight / (commit_weight + lookahead_weight),
        }
    names = tuple(layout.CANONICAL_SPINE_NECK_141_JOINTS)
    assert str(config["beat_cache_name"]).endswith("_principal_v4")
    assert (float(config["temporal_arm_weight"]), float(config["temporal_forearm_weight"])) == (4.0, 6.0)
    arm_names = {"RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand"}
    finger_names = {name for name in names if "Hand" in name and name not in ("LHand", "RHand")}
    groups = {"arm8": [i for i, name in enumerate(names) if name in arm_names],
              "fingers36": [i for i, name in enumerate(names) if name in finger_names],
              "torso3": [i for i, name in enumerate(names) if name not in arm_names | finger_names]}
    assert [len(groups[name]) for name in ("arm8", "fingers36", "torso3")] == [8, 36, 3]
    joint_weights = [float(config["temporal_forearm_weight"]) if name in ("RArm1", "LArm1")
                     else float(config["temporal_arm_weight"]) if name in arm_names
                     else 1.0 for name in names]
    assert sum(joint_weights) == 75
    joint_weight_share = {name: sum(joint_weights[i] for i in indices) / sum(joint_weights)
                          for name, indices in groups.items()}
    pink_protocol = json.loads((BASE / "gesture_only_low_lr_screen/protocol.json").read_text(encoding="utf-8"))
    effective = pink_protocol["effective_gesture_temporal_weights"]
    assert effective == {"vel_loss_weight": 1000.0, "acc_loss_weight": 500.0,
                         "jerk_loss_weight": 100.0, "temporal_tail_loss_weight": 250.0}
    return {
        "status": "CORRECTED_CHECKPOINT_BOUND_V5_COMMIT_LOSS_SUPPORT_AUDIT",
        "training_updates": 0, "model_loaded": False, "candidate_outputs_read": False,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": checkpoint_hash,
        "supersedes": str((BASE / "commit_loss_support_audit.json").relative_to(ROOT)),
        "inspected_code_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("utils/prefix_conditioning.py", "utils/temporal_training.py",
                         "trainers/ddpm_beat_trainer.py")},
        "window": {"frames": frames, "known_prefix": prefix, "committed_future": commit,
                   "discarded_lookahead": lookahead, "fps": 15,
                   "unconditional_row_probability": .2},
        "conditional_derivative_support": masks,
        "joint_weight_share_of_mean_temporal_losses": joint_weight_share,
        "pink_effective_temporal_weights": effective,
        "frequency_resolution_hz": {"committed_10_frames": 15 / commit,
                                    "all_free_14_frames": 15 / (commit + lookahead),
                                    "full_34_frames_with_known_prefix": 15 / frames},
        "interpretation_limits": [
            "The inspected source and v5 E4 checkpoint imply each conditional temporal derivative loss scores all 14 free endpoints, but boundary/tail frame weights make the four discarded lookahead endpoints 8/46 of weighted support; this is not proof of a bug because lookahead supervision may help context.",
            "A simple FFT of 10 committed frames has no nonzero bin below 1 Hz; even 14 free frames have first bin above 1 Hz. The full 34-frame window mixes 20 anchored GT frames and four discarded frames, so it is not a clean free-output low-band estimate.",
            "Arm/forearm joint weights are 4/6 while fingers and torso are 1; the separate top-k temporal tail term selects arm joints. Weight share is not the share of the final gradient or causal attribution.",
            "This corrects the earlier audit that mistakenly bound an older E4 replay config to the pink v5 candidate. The earlier JSON is preserved but invalid for the pink model.",
            "This is a checkpoint-bound support and objective audit, not a live training execution, gradient attribution, trained-model quality result or approval for a new loss.",
        ],
    }


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    result = inspect()
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("status", "conditional_derivative_support", "joint_weight_share_of_mean_temporal_losses",
                       "frequency_resolution_hz")}, indent=2))


if __name__ == "__main__":
    main()
