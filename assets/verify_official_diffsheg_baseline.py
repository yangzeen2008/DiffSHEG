"""Independent saved-array checks and a bounded public-demo skeleton preview."""
import ast
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "archives/downloads/official_diffsheg"
OUT = ROOT / "bvh_output/official_diffsheg/baseline_v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def main(render_video=True):
    protocol = json.loads((OUT / "protocol.json").read_text())
    summary = json.loads((OUT / "run_summary.json").read_text())
    assert sha(ROOT / "assets/run_official_diffsheg_baseline.py") == protocol["harness_sha256"]
    assert summary["windows"] == 18 and summary["training_updates"] == 0
    stats = BASE / "stats/data/BEAT/beat_cache/beat_4english_15_141/train"
    stat_arrays = {name: np.load(stats / name) for name in (
        "axis_angle_mean.npy", "axis_angle_std.npy", "facial52/json_mean.npy", "facial52/json_std.npy")}
    checks = []
    outputs = {}
    for run in summary["runs"]:
        arm, seed = run["arm"], run["seed"]
        stem = f"{arm}_seed{seed}" + ("_replay" if run["replay"] else "")
        path = OUT / (stem + ".npz")
        assert sha(path) == run["output_sha256"]
        data = dict(np.load(path, allow_pickle=False))
        assert data["windows"].shape == (3, 34, 192)
        assert all(np.isfinite(a).all() for a in data.values())
        frame_ids = np.r_[np.arange(30), 30+np.arange(30), 60+np.arange(34)]
        assert np.array_equal(frame_ids, np.arange(94))
        independently_joined = np.empty((94, 192), dtype=np.float32)
        for i in range(94):
            owner = min(i//30, 2)
            independently_joined[i] = data["windows"][owner, i-owner*30]
        np.testing.assert_array_equal(independently_joined, data["joined"])
        np.testing.assert_array_equal(data["axis_angle"], data["joined"][:, :141]*stat_arrays["axis_angle_std.npy"]+stat_arrays["axis_angle_mean.npy"])
        np.testing.assert_array_equal(data["expression"], data["joined"][:, 141:]*stat_arrays["facial52/json_std.npy"]+stat_arrays["facial52/json_mean.npy"])
        if run["replay"]:
            for k in data:
                np.testing.assert_array_equal(data[k], outputs[(arm, seed)][k])
        else:
            outputs[(arm, seed)] = data
        assert run["nfe_per_window"] == [25, 27, 27]
        for wi in (1, 2):
            observed = float(np.sqrt(np.mean((data["windows"][wi, :4] - data["windows"][wi-1, -4:])**2)))
            np.testing.assert_allclose(observed, run["history"][wi]["overlap_revision_rms"], rtol=1e-6, atol=1e-7)
        checks.append({"run": stem, "finite": True, "physical_frame_ownership": "94 unique ordered frames",
                       "denormalization": "exact official stats, no std clamp", "replay": run["replay"]})
    differences = []
    arm0, arm1 = protocol["arms"]
    for seed in protocol["seeds"]:
        a, b = outputs[(arm0, seed)], outputs[(arm1, seed)]
        angle = np.rad2deg((Rotation.from_rotvec(a["axis_angle"].reshape(-1, 3)).inv()*Rotation.from_rotvec(b["axis_angle"].reshape(-1, 3))).magnitude())
        differences.append({"seed": seed, "mean_joint_rotation_difference_deg": float(angle.mean()),
            "expression_difference_rms": float(np.sqrt(np.mean((a["expression"]-b["expression"])**2))),
            "interpretation": "Difference only; no paired GT or preference judgment"})
    stat_differences = {}
    for name in (*stat_arrays, "bvh_rot/bvh_mean.npy", "bvh_rot/bvh_std.npy"):
        official = np.load(stats / name)
        local = np.load(ROOT / "data/BEAT/beat_cache/beat_4english_15_141/train" / name)
        stat_differences[name] = {"official_dtype": str(official.dtype), "local_dtype": str(local.dtype),
            "max_abs_difference": float(np.max(np.abs(official-local))), "rms_difference": float(np.sqrt(np.mean((official-local)**2)))}
    write("verification.json", {"status": "PASS", "checks": checks, "audio_arm_differences": differences,
        "stats_differences": stat_differences, "protocol_sha256": sha(OUT / "protocol.json"),
        "run_summary_sha256": sha(OUT / "run_summary.json"), "verifier_sha256": sha(__file__),
        "limit": "One public clip, one speaker style, two seeds; not GT quality/generalization/real-time evidence"})
    print(json.dumps({"verification": "PASS", "runs": len(checks), "differences": differences}), flush=True)
    if render_video:
        render(protocol, outputs)


def render(protocol, outputs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.animation import FFMpegWriter
    # Reuse only the two pure FK functions, not the old evaluator entry point.
    helper = ROOT / "assets/render_v5_memorization_review.py"
    tree = ast.parse(helper.read_text(encoding="utf-8"))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("skeleton", "fk")]
    scope = {"np": np, "Rotation": Rotation}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(helper), "exec"), scope)
    data = subprocess.check_output(["git", "show", protocol["upstream_revision"]+":assets/data.tar.gz"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        name = "data/BEAT/beat_cache/beat_4english_15_141/test/bvh_rot_vis/2_scott_0_1_1.bvh"
        template = archive.extractfile(name).read()
    lines = template.decode().splitlines(keepends=True)
    mi = next(i for i, line in enumerate(lines) if line.strip() == "MOTION")
    hierarchy = lines[:mi+1]
    reference = np.fromstring(lines[mi+3], sep=" ")
    assert len(reference) == 228
    tree = ast.parse((BASE / "source/datasets/data_tools.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "joints_list" for t in n.targets))
    lists = ast.literal_eval(node.value)
    channels = [i for name, width in lists["spine_neck_141"].items()
                for i in range(lists["beat_joints"][name][1]-width, lists["beat_joints"][name][1])]
    assert len(channels) == len(set(channels)) == 141
    nodes = scope["skeleton"](hierarchy)
    arms = protocol["arms"]
    body, hands = [], {"RightHand": [], "LeftHand": []}
    for arm in arms:
        values = np.repeat(reference[None], 94, axis=0)
        aa = outputs[(arm, 1234)]["axis_angle"]
        values[:, channels] = Rotation.from_rotvec(aa.reshape(-1, 3)).as_euler("XYZ", degrees=True).reshape(94, 141)
        # Validate Euler conversion without filtering, clamping or branch edits.
        error = (Rotation.from_rotvec(aa.reshape(-1, 3)).inv()*Rotation.from_euler("XYZ", values[:, channels].reshape(-1, 3), degrees=True)).magnitude()
        assert np.max(error) < 1e-10
        body.append(scope["fk"](nodes, values))
        bvh = OUT / f"{arm}_seed1234.bvh"
        with bvh.open("w", encoding="utf-8") as f:
            f.writelines(hierarchy)
            f.write("Frames: 94\nFrame Time: 0.06666666666666667\n")
            np.savetxt(f, values, fmt="%.9f")
        finger_channels = [ch for n in nodes if n["name"].startswith(("RightHand", "LeftHand"))
            and n["name"] not in ("RightHand", "LeftHand") for _, ch in n["channels"]]
        all_rot = [ch for n in nodes for name, ch in n["channels"] if name.endswith("rotation")]
        local = values.copy()
        local[:, list(set(all_rot)-set(finger_channels))] = 0
        pos = scope["fk"](nodes, local)
        for side in hands:
            wrist = next(i for i, n in enumerate(nodes) if n["name"] == side)
            ids = []
            for i, n in enumerate(nodes):
                parent = i
                while parent >= 0 and parent != wrist:
                    parent = nodes[parent]["parent"]
                if parent == wrist:
                    ids.append(i)
            hands[side].append((pos[:, ids]-pos[:, wrist:wrist+1], ids))
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), layout="constrained", facecolor="#f7f8fa")
    plots = []
    labels = ["Official custom-audio recipe", "16 kHz input correction"]
    for row, kind in enumerate(("body", "RightHand", "LeftHand")):
        arrays = [body[i] if kind == "body" else hands[kind][i][0] for i in range(2)]
        projected = [np.stack((p[:, :, 0]+.25*p[:, :, 2], p[:, :, 1]), -1) for p in arrays]
        if kind == "body":
            edges = [(n["parent"], i) for i, n in enumerate(nodes) if n["parent"] >= 0]
        else:
            ids = hands[kind][0][1]
            index = {n: i for i, n in enumerate(ids)}
            edges = [(index[nodes[i]["parent"]], index[i]) for i in ids if nodes[i]["parent"] in index]
        allp = np.concatenate(projected)
        lo, hi = allp.min((0, 1)), allp.max((0, 1))
        pad = max(float((hi-lo).max())*.08, 1)
        for col, p in enumerate(projected):
            ax = axes[row, col]
            line = LineCollection([], colors=("#356b9b", "#c77a30")[col], linewidths=1.5)
            ax.add_collection(line)
            ax.set_xlim(lo[0]-pad, hi[0]+pad)
            ax.set_ylim(lo[1]-pad, hi[1]+pad)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(labels[col]+" | "+kind)
            plots.append((line, p, edges))
    title = fig.suptitle("")
    fig.text(.5, .005, "15 fps | seed1234 | native FOPPAS blend | fixed root/legs | wrist-local hands | no face mesh / no GT", ha="center", fontsize=8)
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg
    video = OUT / "official_demo_comparison_silent.mp4"
    assert not video.exists(), "Preserve existing visual"
    with FFMpegWriter(fps=15, codec="libx264", extra_args=["-crf", "19", "-pix_fmt", "yuv420p", "-threads", "2"]).saving(fig, str(video), 100) as writer:
        for frame in range(94):
            for line, p, edges in plots:
                line.set_segments([p[frame, [a, b]] for a, b in edges])
            title.set_text(f"Official DiffSHEG bounded demo | {frame/15:.2f} s | window {min(frame//30, 2)+1}")
            writer.grab_frame()
            if frame in (0, 30, 60):
                fig.savefig(OUT / f"preview_frame{frame}.png", dpi=100)
    plt.close(fig)
    final = OUT / "official_demo_comparison.mp4"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", str(video), "-i", str(OUT / "demo_audio.wav"),
        "-c:v", "copy", "-c:a", "aac", "-shortest", str(final)], check=True)
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(final), "-f", "null", "-"], check=True)
    write("visual_metadata.json", {"video": final.name, "sha256": sha(final), "frames": 94, "fps": 15,
        "helper_sha256": sha(helper), "template_sha256": hashlib.sha256(template).hexdigest(), "decode": "PASS",
        "scope": "Seed1234 public demo. Fixed template root/legs, no GT, no facial mesh. Wrist-local views only remove arm transforms for display."})
    print("VISUAL_DECODE_PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-render", action="store_true", help="Verify arrays without regenerating an existing video")
    main(render_video=not parser.parse_args().skip_render)
