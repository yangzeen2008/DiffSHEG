"""Two preselected diagnostic clips at real speed, with shared GT skeleton."""
import ast
import hashlib
import json
import shutil
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FFMpegWriter
import compare_official_shared_speakers as c


def main():
    protocol = c.read(c.OUT / "protocol.json")
    visual = c.read(c.OUT / "visual_protocol.json")
    assert c.sha(__file__) == visual["renderer_sha256"]
    assert c.read(c.OUT / "verification.json")["status"] == "PASS"
    metrics = c.read(c.OUT / "metrics.json")
    assert c.sha(c.OUT / "physical_outputs.npz") == metrics["physical_outputs_sha256"]
    physical = dict(np.load(c.OUT / "physical_outputs.npz", allow_pickle=False))
    helper = c.ROOT / "assets/render_v5_memorization_review.py"
    assert c.sha(helper) == visual["helper_sha256"]
    tree = ast.parse(helper.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("skeleton", "fk")]
    scope = {"np": np, "Rotation": Rotation}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(helper), "exec"), scope)
    ffmpeg = shutil.which("ffmpeg"); assert ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg
    labels = ["GT", "Official FOPPAS", "FM E9", "FM E140 (rejected)"]
    names = ["gt", "official_144123", "e9_144123", "gesture_only_144123"]
    result = []
    for ci in visual["clip_indices"]:
        src = protocol["sources"][ci]; path = c.ROOT / src["bvh"]
        assert c.sha(path) == src["sha256"][src["bvh"]]
        lines = path.read_text().splitlines(keepends=True)
        mi = next(i for i, line in enumerate(lines) if line.strip() == "MOTION")
        fps = 1/float(lines[mi+2].split(":")[1])
        ref = np.fromstring(lines[mi+3+round(src["source_start_frame15"]*fps/15)], sep=" ")
        skeleton = scope["skeleton"](lines[:mi+1])
        body, hands = [], {"RightHand": [], "LeftHand": []}
        for name in names:
            values = np.repeat(ref[None], 180, axis=0)
            aa = physical[name+"_aa"][ci]
            values[:, protocol["bvh_channels"]] = Rotation.from_rotvec(aa.reshape(-1, 3)).as_euler("XYZ", degrees=True).reshape(180, 141)
            body.append(scope["fk"](skeleton, values))
            fingers = [ch for n in skeleton if n["name"].startswith(("RightHand", "LeftHand")) and n["name"] not in hands for _, ch in n["channels"]]
            rotations = [ch for n in skeleton for name2, ch in n["channels"] if name2.endswith("rotation")]
            values[:, list(set(rotations)-set(fingers))] = 0
            pos = scope["fk"](skeleton, values)
            for side in hands:
                wrist = next(i for i, n in enumerate(skeleton) if n["name"] == side)
                ids = []
                for i in range(len(skeleton)):
                    parent = i
                    while parent >= 0 and parent != wrist: parent = skeleton[parent]["parent"]
                    if parent == wrist: ids.append(i)
                hands[side].append((pos[:, ids]-pos[:, wrist:wrist+1], ids))
        fig, axes = plt.subplots(3, 4, figsize=(16, 9), layout="constrained", facecolor="#f7f8fa")
        plots = []
        for row, kind in enumerate(("body", "RightHand", "LeftHand")):
            arrays = [body[i] if kind == "body" else hands[kind][i][0] for i in range(4)]
            projected = [np.stack((p[:, :, 0]+.3*p[:, :, 2], p[:, :, 1]+(.15*p[:, :, 2] if kind != "body" else 0)), -1) for p in arrays]
            if kind == "body": edges = [(n["parent"], i) for i, n in enumerate(skeleton) if n["parent"] >= 0]
            else:
                ids = hands[kind][0][1]; index = {n: i for i, n in enumerate(ids)}
                edges = [(index[skeleton[i]["parent"]], index[i]) for i in ids if skeleton[i]["parent"] in index]
            allp = np.concatenate(projected); lo, hi = allp.min((0, 1)), allp.max((0, 1)); pad = max(float((hi-lo).max())*.08, 1)
            for col, p in enumerate(projected):
                ax = axes[row, col]; lc = LineCollection([], colors=("#59656b", "#2c85a2", "#bf8933", "#b66376")[col], linewidths=1.3)
                ax.add_collection(lc); ax.set_xlim(lo[0]-pad, hi[0]+pad); ax.set_ylim(lo[1]-pad, hi[1]+pad)
                ax.set_aspect("equal"); ax.axis("off"); ax.set_title(labels[col]+" | "+kind, fontsize=10)
                plots.append((lc, p, edges))
        title = fig.suptitle("")
        fig.text(.5, .002, "Same audio / physical frames | 15 fps | native FOPPAS blend; FM no smoothing | fixed root/legs | wrist-local hands | no facial mesh", ha="center", fontsize=8)
        silent = c.OUT / (src["clip"]+"_comparison_silent.mp4"); assert not silent.exists()
        with FFMpegWriter(fps=15, codec="libx264", extra_args=["-crf", "19", "-pix_fmt", "yuv420p", "-threads", "2"]).saving(fig, str(silent), 100) as writer:
            for t in range(180):
                for lc, p, edges in plots: lc.set_segments([p[t, [a, b]] for a, b in edges])
                title.set_text(f"E149 shared-speaker replication | {src['clip']} | {t/15:.2f} s | seed stream 144123")
                writer.grab_frame()
                if t in (30, 90): fig.savefig(c.OUT / (src["clip"]+f"_frame{t}.png"), dpi=100)
        plt.close(fig)
        final = c.OUT / (src["clip"]+"_comparison.mp4")
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", str(silent), "-i", str(c.OUT / (src["clip"]+".wav")), "-c:v", "copy", "-c:a", "aac", "-shortest", str(final)], check=True)
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(final), "-f", "null", "-"], check=True)
        result.append({"clip": src["clip"], "frames": 180, "fps": 15, "video": final.name, "sha256": c.sha(final), "decode": "PASS"})
        print(json.dumps(result[-1]), flush=True)
    c.write("visual_report.json", {"status": "PASS", "clips": result, "helper_sha256": c.sha(helper), "limit": visual["limit"]})


if __name__ == "__main__":
    main()
