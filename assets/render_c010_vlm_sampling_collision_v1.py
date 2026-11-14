"""Plot only the saved synthetic counterexamples; no data/model execution."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"F:\study\DiffSHEG")
OUT = ROOT / "logs/c010_vlm_observability_CPU_20261102"


def d3(x):
    return [x[i + 3] - 3 * x[i + 2] + 3 * x[i + 1] - x[i] for i in range(len(x) - 3)]


def main():
    target = OUT / "frame_collision_v1.png"
    if target.exists():
        raise RuntimeError("Preserve existing figure")
    path = OUT / "result_v1.json"
    source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    data = json.loads(path.read_text(encoding="utf-8"))
    base = [x / data["angle_tick_denominator"] for x in data["base_angle_ticks"]]
    t = [i / data["fps"] for i in range(data["N"])]
    names = {"uniform_1fps_plus_endpoint": "1 fps + final frame (5 observations)", "uniform_8_including_endpoints": "8 uniformly spaced frames", "last_8": "Last 8 frames only"}
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.7), constrained_layout=True)
    for row, case in enumerate(data["cases"][:3]):
        variant = [x / data["angle_tick_denominator"] for x in case["variant_angle_ticks"]]
        idx = case["observed_indices"]
        ax = axes[row, 0]
        ax.plot(t, base, color="#2563eb", lw=2, label="Baseline order")
        ax.plot(t, variant, color="#dc2626", lw=1, alpha=0.8, label="Reordered unseen frames")
        ax.scatter([t[i] for i in idx], [base[i] for i in idx], s=35, color="black", zorder=5, label="Identical observed poses")
        ax.set(title=names[case["name"]], ylabel="Joint angle (rad)", ylim=(-0.23, 0.23))
        ax.grid(alpha=0.2)
        ax = axes[row, 1]
        ax.plot(t[3:], d3(base), color="#2563eb", lw=2)
        ax.plot(t[3:], d3(variant), color="#dc2626", lw=1, alpha=0.8)
        ax.set(title="Full-sequence amplitude exactly equal", ylabel="Third angular difference\n(rad/frame^3)")
        ax.grid(alpha=0.2)
    for ax in axes[-1, :]:
        ax.set_xlabel("Time (s), source motion at 15 fps")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Identical sparse observations can hide different temporal motion\nSynthetic common-axis SO(3) example; no learned judge evaluation", fontsize=14)
    fig.savefig(target, dpi=160, bbox_inches="tight")
    fig.savefig(OUT / "frame_collision_v1.pdf", bbox_inches="tight")
    plt.close(fig)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source_sha
    print(json.dumps({"figure": str(target), "result_unchanged": True}))


if __name__ == "__main__":
    main()
