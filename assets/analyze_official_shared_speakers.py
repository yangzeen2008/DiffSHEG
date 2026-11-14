"""CPU metrics on common physical frames; independent quaternion checks."""
import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation
import compare_official_shared_speakers as c

CHECKS = 0


def check(a, b, tol=1e-7):
    global CHECKS
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol)
    CHECKS += np.asarray(a).size


def relative(a, b):
    a, b = np.broadcast_arrays(a, b)
    return (Rotation.from_rotvec(a.copy().reshape(-1, 3)).inv()*Rotation.from_rotvec(b.copy().reshape(-1, 3))).as_rotvec().reshape(a.shape)


def relative_quaternion(a, b):
    a, b = np.broadcast_arrays(a, b)
    qa = Rotation.from_rotvec(a.copy().reshape(-1, 3)).as_quat().reshape(*a.shape[:-1], 4)
    qb = Rotation.from_rotvec(b.copy().reshape(-1, 3)).as_quat().reshape(*b.shape[:-1], 4)
    xyz = qa[..., 3:]*qb[..., :3]-qb[..., 3:]*qa[..., :3]-np.cross(qa[..., :3], qb[..., :3])
    w = (qa*qb).sum(-1, keepdims=True)
    xyz = np.where(w < 0, -xyz, xyz); w = abs(w)
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    return xyz*(2*np.arctan2(norm, w)/np.maximum(norm, 1e-30))


def rms(a, vector=False):
    return float(np.sqrt(np.square(a).sum(-1).mean() if vector else np.square(a).mean()))


def scores(aa, face, gta, gtf, groups, offset=0):
    aa, gta = [a.reshape(len(a), 47, 3) for a in (aa, gta)]
    error = np.rad2deg(relative(gta, aa))
    pvel, gvel = [np.rad2deg(relative(a[:-1], a[1:]))*15 for a in (aa, gta)]
    pjerk, gjerk = [np.diff(v, n=2, axis=0)*15**2 for v in (pvel, gvel)]
    # A third-order stencil spans frames t..t+3. Union seam supports identical
    # across all models, even where official FOPPAS has no window boundary.
    starts = np.arange(len(pjerk))+offset
    seam = np.array([any(t < b <= t+3 for b in range(30, 180, 10)) for t in starts])
    pa, ga = [], []
    for i in range(0, len(aa), 30):
        if i+30 <= len(aa):
            pa.append(np.rad2deg(relative(aa[i:i+1], aa[i:i+30])))
            ga.append(np.rad2deg(relative(gta[i:i+1], gta[i:i+30])))
    pa, ga = np.concatenate(pa), np.concatenate(ga)
    out = {}
    for name, ids in groups.items():
        row = {"pose_rms_deg": rms(error[:, ids], True)}
        for metric, p, g, vector in (("speed_deg_s", pvel, gvel, False), ("jerk_deg_s3", pjerk, gjerk, False), ("amplitude_deg", pa, ga, True)):
            p, g = p[:, ids], g[:, ids]
            row[metric], row["gt_"+metric] = rms(p, vector), rms(g, vector)
            row[metric+"_ratio"] = row[metric]/max(row["gt_"+metric], 1e-12)
            row[metric+"_matched_error"] = rms(p-g, vector)
        for name2, mask in (("boundary", seam), ("interior", ~seam)):
            if mask.any():
                row[name2+"_jerk_ratio"] = rms(pjerk[mask][:, ids])/max(rms(gjerk[mask][:, ids]), 1e-12)
                row[name2+"_jerk_matched_error"] = rms((pjerk-gjerk)[mask][:, ids])
        out[name] = row
    row = {"rmse": rms(face-gtf)}
    for metric, p, g in (("speed", np.diff(face, axis=0)*15, np.diff(gtf, axis=0)*15),
                         ("jerk", np.diff(face, n=3, axis=0)*15**3, np.diff(gtf, n=3, axis=0)*15**3),
                         ("amplitude", face-face[np.arange(len(face))//30*30], gtf-gtf[np.arange(len(gtf))//30*30])):
        row[metric] = rms(p); row["gt_"+metric] = rms(g); row[metric+"_ratio"] = rms(p)/max(rms(g), 1e-12)
        row[metric+"_matched_error"] = rms(p-g)
    out["face"] = row
    return out


def main():
    protocol = c.read(c.OUT / "protocol.json")
    for rel, digest in protocol["script_hashes"].items():
        assert c.sha(c.ROOT / rel) == digest, rel
    bank = dict(np.load(c.OUT / "inputs.npz", allow_pickle=False))
    assert c.sha(c.OUT / "inputs.npz") == protocol["input_sha256"]
    official, fm = c.read(c.OUT / "official_report.json"), c.read(c.OUT / "fm_report.json")
    assert official["status"] == fm["status"] == "PASS"
    assert c.sha(c.OUT / "official_outputs.npz") == official["output_sha256"]
    for r in fm["models"]:
        assert c.sha(c.OUT / (r["model"]+"_outputs.npz")) == r["output_sha256"]
    names = protocol["joint_names"]
    groups = {"all": list(range(47)), "arm": [i for i, n in enumerate(names) if n in ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand")],
        "finger": [i for i, n in enumerate(names) if n.startswith(("RHand", "LHand")) and n not in ("RHand", "LHand")]}
    groups.update({"left_finger": [i for i in groups["finger"] if names[i].startswith("L")], "right_finger": [i for i in groups["finger"] if names[i].startswith("R")]})
    gta, gtf = bank["raw_gt_axis_angle"][:, :180], bank["raw_gt_face"][:, :180]
    physical = {"gt_aa": gta, "gt_face": gtf}
    metrics, diversity = {}, {}
    for model in ("official", "e9", "gesture_only"):
        data = np.load(c.OUT / (model+"_outputs.npz"), allow_pickle=False)
        prefix = "official_" if model == "official" else ""
        records = []
        for seed in c.SEEDS:
            win = data["seed"+str(seed)]
            assert np.isfinite(win).all()
            if model == "official":
                joined = np.concatenate([win[:, :5, :30].reshape(c.COUNT, 150, 192), win[:, 5]], axis=1)[:, :180]
                for i in range(180): check(joined[:, i], win[:, i//30, i%30], tol=0)
            else:
                assert win.shape == (c.COUNT, 16, 34, 192)
                np.testing.assert_array_equal(win[:, 1:, :20], win[:, :-1, 10:30])
                joined = c.join_fm(win)
                for i in range(180):
                    wi = 0 if i < 30 else (i-20)//10
                    check(joined[:, i], win[:, wi, i-wi*10], tol=0)
            aa = joined[..., :141]*bank[prefix+"aa_std"]+bank[prefix+"aa_mean"]
            face = joined[..., 141:]*bank[prefix+"face_std"]+bank[prefix+"face_mean"]
            physical[f"{model}_{seed}_aa"] = aa; physical[f"{model}_{seed}_face"] = face
            for ci, clip in enumerate(protocol["sources"]):
                a, g = aa[ci].reshape(180, 47, 3), gta[ci].reshape(180, 47, 3)
                check(relative(g, a), relative_quaternion(g, a))
                check(relative(a[:-1], a[1:]), relative_quaternion(a[:-1], a[1:]))
                # Independent matrix trace geodesics, including principal branch.
                pm = Rotation.from_rotvec(a.copy().reshape(-1, 3)).as_matrix()
                gm = Rotation.from_rotvec(g.reshape(-1, 3)).as_matrix()
                angles = np.arccos(np.clip(((pm*gm).sum((1, 2))-1)/2, -1, 1))
                check(angles, np.linalg.norm(relative(g, a).reshape(-1, 3), axis=-1), tol=2e-7)
                records.append({"clip": clip["clip"], "seed": seed,
                    "full": scores(aa[ci], face[ci], gta[ci], gtf[ci], groups),
                    "first30": scores(aa[ci, :30], face[ci, :30], gta[ci, :30], gtf[ci, :30], groups),
                    "later150": scores(aa[ci, 30:], face[ci, 30:], gta[ci, 30:], gtf[ci, 30:], groups, offset=30)})
        metrics[model] = records
        aa0, aa1 = [physical[f"{model}_{s}_aa"].reshape(c.COUNT, 180, 47, 3) for s in c.SEEDS]
        delta = np.rad2deg(relative(aa0, aa1))
        diversity[model] = [{"clip": x["clip"], **{g: rms(delta[ci, :, ids, :], True) for g, ids in groups.items()},
            "face": rms(physical[f"{model}_{c.SEEDS[0]}_face"][ci]-physical[f"{model}_{c.SEEDS[1]}_face"][ci])} for ci, x in enumerate(protocol["sources"])]
    np.testing.assert_array_equal(physical["e9_144123_face"], physical["gesture_only_144123_face"])
    np.testing.assert_array_equal(physical["e9_244123_face"], physical["gesture_only_244123_face"])
    np.savez_compressed(c.OUT / "physical_outputs.npz", **physical)
    # All clips and seeds have equal support. Pool RMS quantities through squared
    # energies; derive ratios again (never average ratios).
    pooled = {}
    for model, records in metrics.items():
        pooled[model] = {}
        for support in ("full", "first30", "later150"):
            pooled[model][support] = {}
            for group in records[0][support]:
                panel = {}
                for key in records[0][support][group]:
                    if not key.endswith("_ratio"):
                        panel[key] = float(np.sqrt(np.mean([r[support][group][key]**2 for r in records])))
                for key in records[0][support][group]:
                    if key.endswith("_ratio"):
                        base = key[:-6]
                        if "gt_"+base in panel:
                            panel[key] = panel[base]/max(panel["gt_"+base], 1e-12)
                        else:
                            # Same GT support across seeds; clip energy weight
                            # required for boundary ratios, supplied below.
                            seam = np.array([any(t < b <= t+3 for b in range(30, 180, 10)) for t in range(0 if support != "later150" else 30, (30 if support == "first30" else 180)-3)])
                            if base.startswith("interior"): seam = ~seam
                            gt = gta[:, :30] if support == "first30" else (gta[:, 30:] if support == "later150" else gta)
                            gt = gt.reshape(c.COUNT, -1, 47, 3)
                            v = np.rad2deg(relative(gt[:, :-1], gt[:, 1:]))*15
                            j = np.diff(v, n=2, axis=1)*225
                            energies = [rms(j[ci, seam][:, groups[group]])**2 for ci in range(c.COUNT)]*2
                            panel[key] = float(np.sqrt(np.sum([r[support][group][key]**2*w for r, w in zip(records, energies)])/max(np.sum(energies), 1e-24)))
                pooled[model][support][group] = panel
    definitions = (("arm_jerk", "arm", "jerk_deg_s3_ratio"), ("arm_amplitude", "arm", "amplitude_deg_ratio"), ("face_rmse", "face", "rmse"))
    hypotheses = {}
    for name, group, key in definitions:
        def loss(row):
            value = row[group][key]
            return abs(float(np.log(max(value, 1e-30)))) if key.endswith("_ratio") else value
        pairs = []
        for official_row, fm_row in zip(metrics["official"], metrics["e9"]):
            assert (official_row["clip"], official_row["seed"]) == (fm_row["clip"], fm_row["seed"])
            op, fp = loss(official_row["full"]), loss(fm_row["full"])
            pairs.append({"clip": official_row["clip"], "seed": official_row["seed"], "official_loss": op, "e9_loss": fp, "official_better": op < fp})
        wins = sum(x["official_better"] for x in pairs)
        op, fp = loss(pooled["official"]["full"]), loss(pooled["e9"]["full"])
        hypotheses[name] = {"pairs": pairs, "wins": wins, "total_pairs": 4, "pooled_official_loss": op, "pooled_e9_loss": fp, "replicated": op < fp and wins >= 3}
    control = scores(gta[0], gtf[0], gta[0], gtf[0], groups)
    assert control["arm"]["pose_rms_deg"] < 1e-9 and control["face"]["rmse"] == 0
    for group in control.values():
        for key, value in group.items():
            if key.endswith("_ratio"): check(value, 1)
            if key.endswith("_matched_error"): check(value, 0)
    c.write("directional_replication.json", {"status": "ALL_THREE_REPLICATED" if all(x["replicated"] for x in hypotheses.values()) else "NOT_ALL_THREE_REPLICATED",
        "rule": protocol["directional_hypotheses"], "hypotheses": hypotheses, "training_admission": "NO_GO", "quality_acceptance": False})
    c.write("metrics.json", {"status": "DESCRIPTIVE_COMPARISON_COMPLETE", "per_clip_seed": metrics, "pooled": pooled, "two_seed_distance": diversity,
        "physical_outputs_sha256": c.sha(c.OUT / "physical_outputs.npz"), "limits": protocol["limits"]})
    c.write("verification.json", {"status": "PASS", "independent_numeric_elements": CHECKS, "common_frames_per_clip": 180,
        "clips": c.COUNT, "seeds": 2, "models": 3, "same_face_fm_models": True, "metrics_sha256": c.sha(c.OUT / "metrics.json"),
        "source_raw_checks": [{k: r[k] for k in ("clip", "rotation_gt_max_error_deg", "face_gt_max_abs_error", "audio_all16windows_match_raw")} for r in protocol["sources"]]})
    for model in pooled:
        p = pooled[model]["full"]
        print(json.dumps({"model": model, "arm_pose": p["arm"]["pose_rms_deg"], "finger_pose": p["finger"]["pose_rms_deg"],
            "arm_speed_ratio": p["arm"]["speed_deg_s_ratio"], "arm_jerk_ratio": p["arm"]["jerk_deg_s3_ratio"],
            "arm_amplitude_ratio": p["arm"]["amplitude_deg_ratio"], "face_rmse": p["face"]["rmse"]}), flush=True)
    print("INDEPENDENT_VERIFICATION_PASS", CHECKS, flush=True)


if __name__ == "__main__":
    main()
