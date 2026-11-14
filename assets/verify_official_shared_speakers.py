"""Independent matrix-relative audit of E149 physical-array metrics."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
import compare_official_shared_speakers as c


def log_between(a, b):
    a, b = np.broadcast_arrays(a, b)
    ma = Rotation.from_rotvec(a.copy().reshape(-1, 3)).as_matrix()
    mb = Rotation.from_rotvec(b.copy().reshape(-1, 3)).as_matrix()
    return Rotation.from_matrix(np.swapaxes(ma, -1, -2) @ mb).as_rotvec().reshape(a.shape)


def energy_rms(value, vector=False):
    v = np.square(value)
    return float(np.sqrt(v.sum(-1).mean() if vector else v.mean()))


def independent_scores(aa, face, gt, gtf, groups, offset):
    # batch dimension can be one clip-seed or all equally supported clip-seeds.
    aa, gt = [x.reshape(len(x), -1, 47, 3) for x in (aa, gt)]
    t = aa.shape[1]
    error = np.rad2deg(log_between(gt, aa))
    v, gv = [np.rad2deg(log_between(x[:, :-1], x[:, 1:])) * 15 for x in (aa, gt)]
    j, gj = [np.diff(x, n=2, axis=1) * 225 for x in (v, gv)]
    starts = np.arange(t-3) + offset
    seam = np.array([any(k < boundary <= k+3 for boundary in range(30, 180, 10)) for k in starts])
    ref = np.arange(t)//30*30
    amp, gamp = [np.rad2deg(log_between(x[:, ref], x)) for x in (aa, gt)]
    result = {}
    for name, ids in groups.items():
        row = {"pose_rms_deg": energy_rms(error[:, :, ids], True)}
        for metric, p, g, vector in (("speed_deg_s", v, gv, False), ("jerk_deg_s3", j, gj, False), ("amplitude_deg", amp, gamp, True)):
            p, g = p[:, :, ids], g[:, :, ids]
            row[metric] = energy_rms(p, vector)
            row["gt_"+metric] = energy_rms(g, vector)
            row[metric+"_ratio"] = row[metric]/max(row["gt_"+metric], 1e-12)
            row[metric+"_matched_error"] = energy_rms(p-g, vector)
        for tag, mask in (("boundary", seam), ("interior", ~seam)):
            if mask.any():
                pj, g = j[:, mask][:, :, ids], gj[:, mask][:, :, ids]
                row[tag+"_jerk_ratio"] = energy_rms(pj)/max(energy_rms(g), 1e-12)
                row[tag+"_jerk_matched_error"] = energy_rms(pj-g)
        result[name] = row
    row = {"rmse": energy_rms(face-gtf)}
    for metric, p, g in (("speed", np.diff(face, axis=1)*15, np.diff(gtf, axis=1)*15),
                         ("jerk", np.diff(face, n=3, axis=1)*3375, np.diff(gtf, n=3, axis=1)*3375),
                         ("amplitude", face-face[:, ref], gtf-gtf[:, ref])):
        row[metric], row["gt_"+metric] = energy_rms(p), energy_rms(g)
        row[metric+"_ratio"] = row[metric]/max(row["gt_"+metric], 1e-12)
        row[metric+"_matched_error"] = energy_rms(p-g)
    result["face"] = row
    return result


def main():
    protocol = c.read(c.OUT / "protocol.json")
    metrics = c.read(c.OUT / "metrics.json")
    verification = c.read(c.OUT / "verification.json")
    selection = c.read(c.OUT / "selection.json")
    assert c.sha(c.OUT / "selection.json") == protocol["selection_sha256"]
    assert verification["status"] == "PASS" and c.sha(c.OUT / "metrics.json") == verification["metrics_sha256"]
    assert c.sha(c.OUT / "physical_outputs.npz") == metrics["physical_outputs_sha256"]
    for path, digest in {**selection["bindings"], **selection["reservation_protocol_hashes"], **protocol["script_hashes"]}.items():
        assert c.sha(c.ROOT / path) == digest, path
    names = protocol["joint_names"]
    groups = {"all": list(range(47)), "arm": [i for i, n in enumerate(names) if n in ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand")],
        "finger": [i for i, n in enumerate(names) if n.startswith(("RHand", "LHand")) and n not in ("RHand", "LHand")]}
    groups.update({"left_finger": [i for i in groups["finger"] if names[i].startswith("L")], "right_finger": [i for i in groups["finger"] if names[i].startswith("R")]})
    values = dict(np.load(c.OUT / "physical_outputs.npz", allow_pickle=False))
    checked = 0
    def compare(actual, expected):
        nonlocal checked
        assert actual.keys() == expected.keys()
        for group in actual:
            assert actual[group].keys() == expected[group].keys()
            for key in actual[group]:
                np.testing.assert_allclose(actual[group][key], expected[group][key], rtol=1e-6, atol=1e-7, err_msg=group+"/"+key)
                checked += 1
    for model in ("official", "e9", "gesture_only"):
        pred = np.concatenate([values[f"{model}_{seed}_aa"] for seed in c.SEEDS])
        face = np.concatenate([values[f"{model}_{seed}_face"] for seed in c.SEEDS])
        gt, gtf = [np.tile(values[key], (2, 1, 1)) for key in ("gt_aa", "gt_face")]
        for support, sl, offset in (("full", slice(None), 0), ("first30", slice(0, 30), 0), ("later150", slice(30, None), 30)):
            compare(independent_scores(pred[:, sl], face[:, sl], gt[:, sl], gtf[:, sl], groups, offset), metrics["pooled"][model][support])
            for i, row in enumerate(metrics["per_clip_seed"][model]):
                assert row["seed"] == c.SEEDS[i//2] and row["clip"] == protocol["sources"][i%2]["clip"]
                compare(independent_scores(pred[i:i+1, sl], face[i:i+1, sl], gt[i:i+1, sl], gtf[i:i+1, sl], groups, offset), row[support])
    channel_identity = c.read(c.PRIOR / "channel_identity.json")
    for src in protocol["sources"]:
        assert c.read(c.ROOT / src["face"])["names"] == channel_identity["face_names"]
    official, fm = [c.read(c.OUT / (label+"_report.json")) for label in ("official", "fm")]
    assert official["nfe_per_batch_window"] == [[25, 27, 27, 27, 27, 27]]*2
    assert official["new_windows"] == 24 and official["replay_windows"] == 2
    assert fm["new_windows"] == 128 and fm["replay_windows"] == 4
    assert official["training_updates"] == fm["training_updates"] == 0
    for label, report in (("official", official), ("fm", fm)):
        assert report["seconds"] < protocol["resource_caps"][label+"_seconds"]
        assert report["peak_allocated_mib"] < protocol["resource_caps"]["max_allocated_mib"]
    c.write("independent_metric_audit.json", {"status": "PASS", "matrix_metric_scalars": checked,
        "protocol_sha256": c.sha(c.OUT / "protocol.json"), "metrics_sha256": c.sha(c.OUT / "metrics.json"),
        "auditor_sha256": c.sha(__file__), "facial_order_matches_official": True, "selection_bindings_unchanged": True,
        "new_windows_including_replay": 158, "limits": "Numerical integrity verification, not quality acceptance."})
    print(json.dumps({"status": "PASS", "matrix_metric_scalars": checked}), flush=True)


if __name__ == "__main__": main()
