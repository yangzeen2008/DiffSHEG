"""Read-only checkpoint optimizer evidence for speaker-conditioning coverage.

This is an explicit post-result eligibility audit. Preserve the four-source
report and label any shared-ID summary exploratory, not preregistered success.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import compare_official_diffsheg_fm as c


def require_shared_speakers(zero_based_ids, audit):
    """Pre-inference eligibility check for a future seen-style comparison."""
    requested = {int(i)+1 for i in zero_based_ids}
    unsupported = requested-set(audit["shared_ids"])
    if unsupported:
        raise ValueError(f"No shared optimizer-update evidence for one-based speaker IDs {sorted(unsupported)}")
    return sorted(requested)


def inspect(label, path, expected):
    assert c.sha(path) == expected
    state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    enc, opt = state["encoder"], state["opt_encoder"]
    # All buffers in this architecture are PE tables and BatchNorm state.
    names = [k for k in enc if not k.endswith((".PE.pe", ".running_mean", ".running_var", ".num_batches_tracked"))]
    ids = [pid for group in opt["param_groups"] for pid in group["params"]]
    assert len(names) == len(ids) and len(ids) == len(set(ids)), (label, len(names), len(ids))
    mapping = dict(zip(names, ids)); shape_checks = 0
    for name, pid in mapping.items():
        if pid in opt["state"]:
            assert enc[name].shape == opt["state"][pid]["exp_avg"].shape == opt["state"][pid]["exp_avg_sq"].shape, name
            shape_checks += 1
    result = {"checkpoint_sha256": expected, "parameter_count": len(names), "optimizer_states": len(opt["state"]),
        "mapped_shape_checks": shape_checks, "param_groups": [{k: v for k, v in g.items() if k != "params"} for g in opt["param_groups"]], "modules": {}}
    for key in ("encoder_exp.pid_embed.0.weight", "encoder_ges.pid_embed.0.weight"):
        pid = mapping[key]; value = opt["state"][pid]
        a, b = value["exp_avg"].abs().sum(0), value["exp_avg_sq"].sum(0)
        assert a.shape == b.shape == (30,)
        active = (b > 0).nonzero().flatten().tolist()
        result["modules"][key] = {"optimizer_parameter_id": pid, "step": float(value["step"]),
            "nonzero_second_moment_speaker_ids": [x+1 for x in active], "first_moment_l1_by_column": a.tolist(), "second_moment_sum_by_column": b.tolist()}
    return result


def main():
    p = c.read(c.OUT / "protocol.json")
    evidence = {"official": inspect("official", c.UP / "fgd_best.tar", p["official_checkpoint_sha256"]),
        "e9": inspect("e9", p["checkpoint_paths"]["e9"], p["checkpoint_sha256"]["e9"])}
    active = {}
    for model, data in evidence.items():
        sets = [set(v["nonzero_second_moment_speaker_ids"]) for v in data["modules"].values()]
        assert sets[0] == sets[1]
        assert all(g["weight_decay"] == 0 for g in data["param_groups"])
        active[model] = sets[0]
    shared = active["official"] & active["e9"]
    selected = [i for i, x in enumerate(p["sources"]) if x["speaker"]+1 in shared]
    require_shared_speakers([p["sources"][i]["speaker"] for i in selected], {"shared_ids": sorted(shared)})
    physical = dict(np.load(c.OUT / "physical_outputs.npz", allow_pickle=False))
    import analyze_official_diffsheg_pair as a
    raw = c.read(c.OUT / "metrics.json")
    summaries = {}
    for model in ("official", "e9", "gesture_only"):
        records = [r for r in raw["per_clip_seed"][model] if any(r["clip"] == p["sources"][i]["clip"] for i in selected)]
        scores = {}
        for group in ("arm", "finger", "face"):
            keys = ["pose_rms_deg", "speed_deg_s", "gt_speed_deg_s", "jerk_deg_s3", "gt_jerk_deg_s3", "amplitude_deg", "gt_amplitude_deg"] if group != "face" else ["rmse", "jerk", "gt_jerk", "amplitude", "gt_amplitude"]
            row = {k: float(np.sqrt(np.mean([r["full"][group][k]**2 for r in records]))) for k in keys}
            for key in keys:
                if "gt_"+key in row: row[key+"_ratio"] = row[key]/row["gt_"+key]
            scores[group] = row
        # Independently recompute subgroup pose and face directly from arrays.
        for group, ids in (("arm", [i for i, n in enumerate(p["joint_names"]) if n in ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand")]),
                           ("finger", [i for i, n in enumerate(p["joint_names"]) if n.startswith(("RHand", "LHand")) and n not in ("RHand", "LHand")])):
            energies = []
            for seed in c.SEEDS:
                gt = physical["gt_aa"][selected].reshape(-1, 180, 47, 3)
                pred = physical[f"{model}_{seed}_aa"][selected].reshape(-1, 180, 47, 3)
                angles = np.rad2deg(a.relative(gt, pred))
                energies.append(np.square(angles[:, :, ids]).sum(-1).mean())
            np.testing.assert_allclose(np.sqrt(np.mean(energies)), scores[group]["pose_rms_deg"], rtol=1e-7)
        summaries[model] = scores
    c.write("speaker_audit.json", {"status": "PASS", "audit_timing": "AFTER_FOUR_CLIP_RESULTS", "evidence": evidence,
        "auditor_sha256": c.sha(__file__), "future_preflight": "require_shared_speakers(zero_based_ids, audit); rejects IDs1/3 for this pair",
        "nonzero_moment_speakers": {k: sorted(v) for k, v in active.items()}, "shared_ids": sorted(shared), "shared_clip_indices": selected,
        "shared_id_exploratory_summary": summaries,
        "interpretation": "Positive Adam second moments prove saved optimizer received gradient for these one-hot columns. Zero moments are absence of update evidence, not an author-signed full data manifest. Exact clip membership remains unknown. IDs outside the evidenced shared set cannot support a fair seen-style comparison.",
        "decision": "Preserve all four-source results; report shared-style subset as post-hoc exploratory eligibility correction. Re-register new already-open clips for prospective verification; no silent exclusion or quality victory."})
    print({"nonzero_moment_speakers": {k: sorted(v) for k, v in active.items()}, "shared_ids": sorted(shared), "shared_summary": summaries}, flush=True)


if __name__ == "__main__": main()
