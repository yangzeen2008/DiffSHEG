"""E150 CPU reconstruction and physical-angle analysis of saved FOPPAS steps."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import trace_official_diffsheg_jump as s
c = s.c


def step_angles(aa):
    a, b = aa[..., :-1, :], aa[..., 1:, :]
    ra = Rotation.from_rotvec(a.copy().reshape(-1, 3))
    rb = Rotation.from_rotvec(b.copy().reshape(-1, 3))
    angles = np.rad2deg((ra.inv()*rb).magnitude()).reshape(a.shape[:-1])
    trace = np.rad2deg(np.arccos(np.clip(((ra.as_matrix()*rb.as_matrix()).sum((1, 2))-1)/2, -1, 1))).reshape(a.shape[:-1])
    np.testing.assert_allclose(angles, trace, rtol=1e-6, atol=2e-5)
    return angles


def main():
    protocol = c.read(s.OUT / "protocol.json")
    run = c.read(s.OUT / "run_report.json")
    assert run["status"] == "PASS"
    for rel, digest in protocol["bindings"].items(): assert c.sha(c.ROOT / rel) == digest, rel
    assert c.sha(s.OUT / "archive_audit.json") == protocol["archive_audit_sha256"]
    bank = dict(np.load(c.OUT / "inputs.npz", allow_pickle=False))
    prior = c.read(c.OUT / "protocol.json")
    joint = prior["joint_names"].index("LArm1"); sl = slice(joint*3, joint*3+3)
    mean, std = bank["official_aa_mean"][sl], bank["official_aa_std"][sl]
    summaries, plot_rows = [], []
    numeric = 0
    for report in run["replays"]:
        seed = report["seed"]; path = s.OUT / f"trace_{seed}.npz"
        assert c.sha(path) == report["trace_sha256"]
        z = dict(np.load(path, allow_pickle=False)); ts = z["t"]
        assert z["input"].shape == z["epsilon"].shape == z["sample"].shape == z["pred_xstart"].shape == (27, 2, 34, 192)
        assert np.isfinite(np.concatenate([z[k].ravel() for k in ("input", "epsilon", "sample", "pred_xstart", "undo_input", "undo_sample")])).all()
        recip, recipm1, alpha = [z[key][ts].astype(np.float32).reshape(-1, 1, 1, 1) for key in ("recip_alpha", "recipm1_alpha", "alpha_prev")]
        derived_x0 = recip*z["input"]-recipm1*z["epsilon"]
        np.testing.assert_allclose(derived_x0, z["pred_xstart"], rtol=2e-6, atol=2e-5)
        numeric += derived_x0.size
        eps = (recip*z["input"]-z["pred_xstart"])/recipm1
        pure_ddim = np.sqrt(alpha)*z["pred_xstart"]+np.sqrt(1-alpha)*eps
        np.testing.assert_allclose(pure_ddim[:, :, 4:], z["sample"][:, :, 4:], rtol=2e-6, atol=2e-5)
        numeric += pure_ddim[:, :, 4:].size
        np.testing.assert_array_equal(z["sample"][-1, :, 4:], z["pred_xstart"][-1, :, 4:])
        # Trace continuity includes every re-noising jump, with no skipped state.
        previous = None
        for event in report["events"]:
            key = "undo_" if event["type"] == "undo" else ""
            index = event["index"]
            if previous is not None:
                np.testing.assert_array_equal(z[key+"input"][index], previous)
                numeric += previous.size
            previous = z[key+"sample"][index]
        np.testing.assert_array_equal(previous, z["traced"])
        fields = {key: z[key][..., sl]*std+mean for key in ("input", "pred_xstart", "sample")}
        angles = {key: step_angles(value) for key, value in fields.items()}
        # Reexpressing the exact same x0 as principal axis angle is not a fix.
        principal = Rotation.from_rotvec(fields["pred_xstart"].reshape(-1, 3)).as_rotvec().reshape(fields["pred_xstart"].shape)
        np.testing.assert_allclose(step_angles(principal), angles["pred_xstart"], rtol=1e-8, atol=1e-8)
        rows = []
        for i, t in enumerate(ts):
            rows.append({"denoise_index": i, "ddim_t": int(t), "network_t": report["network_timesteps"][i],
                "scott_x0_step_138_139_deg": float(angles["pred_xstart"][i, 0, 18]),
                "lawrence_x0_step_137_138_deg": float(angles["pred_xstart"][i, 1, 17]),
                "lawrence_x0_step_138_139_deg": float(angles["pred_xstart"][i, 1, 18]),
                "lawrence_sample_step_138_139_deg": float(angles["sample"][i, 1, 18]),
                "lawrence_x0_rotvec_137_138_139_140": fields["pred_xstart"][i, 1, 17:21].tolist()})
        summaries.append({"seed": seed, "epsilon_to_x0_max_abs_error": float(np.max(np.abs(derived_x0-z["pred_xstart"]))),
            "ddim_unknown_region_max_abs_error": float(np.max(np.abs(pure_ddim[:, :, 4:]-z["sample"][:, :, 4:]))),
            "final_unknown_x0_equals_sample": True, "principal_reexpression_preserves_physical_angles": True,
            "final_lawrence_angle_deg": float(angles["pred_xstart"][-1, 1, 18]), "denoise_steps": rows})
        plot_rows.append((seed, rows))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    for seed, rows in plot_rows:
        x = [r["denoise_index"] for r in rows]
        axes[0].plot(x, [r["lawrence_x0_step_138_139_deg"] for r in rows], marker=".", label=f"seed {seed}, predicted clean motion")
        axes[1].plot(x, [r["lawrence_sample_step_138_139_deg"] for r in rows], marker=".", label=f"seed {seed}, returned step state")
    for ax in axes:
        ax.set(xlabel="Denoise call index (0..26; includes repeated timesteps)", ylabel="SO(3) angle, frame138 to139 (degrees)")
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle("E150 exact replay | Lawrence left forearm | native FOPPAS unchanged\nIntermediate noisy states are diagnostic, not final animation quality")
    plot = s.OUT / "left_forearm_denoising_trace.png"; fig.savefig(plot, dpi=150); plt.close(fig)
    s.write("analysis.json", {"status": "PASS", "numeric_elements": numeric, "trace_summaries": summaries,
        "plot_sha256": c.sha(plot), "protocol_sha256": c.sha(s.OUT / "protocol.json"),
        "conclusion": "The archived jump is reproduced exactly, already present in clean x0 before final prefix-only blending, and unchanged by principal reexpression. Epsilon/x0 and DDIM formulas match. Source of the learned prediction remains a separate question; chart discontinuity is a hypothesis, not proven causation.",
        "limits": protocol["limits"]})
    print(json.dumps({"status": "PASS", "numeric_elements": numeric, "summary": [{"seed": r["seed"], "final_angle": r["final_lawrence_angle_deg"], "last_steps": r["denoise_steps"][-5:]} for r in summaries]}), flush=True)


if __name__ == "__main__": main()
