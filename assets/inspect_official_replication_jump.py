"""Post-result localization of E149's one adverse official arm-jerk pair.

No new predictions, clipping, masking, score removal or acceptance changes.
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import compare_official_shared_speakers as c
from verify_official_shared_speakers import log_between


def main():
    p = c.read(c.OUT / "protocol.json")
    metrics = c.read(c.OUT / "metrics.json")
    assert c.sha(c.OUT / "physical_outputs.npz") == metrics["physical_outputs_sha256"]
    z = dict(np.load(c.OUT / "physical_outputs.npz", allow_pickle=False))
    ids = [i for i, n in enumerate(p["joint_names"]) if n in ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand")]
    failed = [x for x in c.read(c.OUT / "directional_replication.json")["hypotheses"]["arm_jerk"]["pairs"] if not x["official_better"]]
    assert len(failed) == 1 and failed[0]["clip"] == p["sources"][1]["clip"] and failed[0]["seed"] == 244123
    joint = p["joint_names"].index("LArm1")
    rows, curves = [], {}
    for name in ("gt", "official_244123", "e9_244123", "gesture_only_244123"):
        x = z[name+"_aa"][1].reshape(180, 47, 3)
        step = np.rad2deg(log_between(x[:-1], x[1:]))
        # Verify the physical discontinuity independently by matrix trace.
        m = Rotation.from_rotvec(x.copy().reshape(-1, 3)).as_matrix().reshape(180, 47, 3, 3)
        trace_angles = np.rad2deg(np.arccos(np.clip(((m[:-1]*m[1:]).sum((-1, -2))-1)/2, -1, 1)))
        np.testing.assert_allclose(trace_angles, np.linalg.norm(step, axis=-1), atol=2e-5, rtol=1e-7)
        j = np.diff(step*15, n=2, axis=0)*225
        energy = np.square(j[:, ids]).sum(-1)
        top = np.unravel_index(np.argsort(energy.ravel())[-5:][::-1], energy.shape)
        seam = np.array([any(t < b <= t+3 for b in (30, 60, 90, 120, 150)) for t in range(177)])
        t, k = np.unravel_index(np.argmax(np.linalg.norm(step[:, ids], axis=-1)), (179, len(ids)))
        rows.append({"model": name, "official_boundary_energy_fraction": float(energy[seam].sum()/energy.sum()),
            "top5_stencils": [{"joint": p["joint_names"][ids[k2]], "relative_frames": [int(t2), int(t2+3)],
                "source_frames": [int(t2+100), int(t2+103)], "energy_fraction": float(energy[t2, k2]/energy.sum())} for t2, k2 in zip(*top)],
            "max_angular_step_deg": float(np.linalg.norm(step[:, ids], axis=-1).max()),
            "max_step_joint": p["joint_names"][ids[k]], "max_step_relative_frames": [int(t), int(t+1)],
            "max_step_source_frames": [int(t+100), int(t+101)],
            "max_step_raw_rotvec": x[t:t+2, ids[k]].tolist(), "matrix_trace_verification": "PASS"})
        curves[name] = np.linalg.norm(step[:, joint], axis=-1)
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    colors = ("#59656b", "#2c85a2", "#bf8933", "#b66376")
    for (name, values), color in zip(curves.items(), colors):
        ax.plot(np.arange(1, 180)/15, values, label=name, color=color, linewidth=1.2)
    for frame in (30, 60, 90, 120, 150): ax.axvline(frame/15, color="#d0d0d0", linewidth=.8)
    ax.set(xlabel="Seconds within 12 s evaluation clip", ylabel="Adjacent SO(3) rotation angle (degrees)",
        title="E149 Lawrence / seed 244123 / LArm1 (left forearm)\nPost-result adverse-case localization; all frames retained")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.2)
    plot = c.OUT / "adverse_case_left_forearm.png"
    fig.savefig(plot, dpi=160); plt.close(fig)
    c.write("adverse_case_localization.json", {"status": "POST_RESULT_DESCRIPTIVE_LOCALIZATION", "clip": p["sources"][1]["clip"], "seed": 244123,
        "selection_reason": "Only pair with worse official arm jerk than E9 in frozen E149 rule; no new inference or threshold changes",
        "physical_sha256": c.sha(c.OUT / "physical_outputs.npz"), "inspector_sha256": c.sha(__file__), "plot_sha256": c.sha(plot), "rows": rows,
        "interpretation": "True adjacent-rotation discontinuity inside an official 30-frame committed block; not an Euler rendering artifact or evidence of a native FOPPAS submission-seam fault. This localizes the event, not its cause."})
    print(json.dumps(rows[1]), flush=True)


if __name__ == "__main__": main()
