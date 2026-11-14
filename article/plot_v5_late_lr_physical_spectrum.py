"""Plot archived E-129 SO(3) velocity-band RMS, retaining all five clips."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_physical_spectrum_v1/summary.json"
OUT = ROOT / "article/figures/v5_late_lr_physical_spectrum_known5"
LABELS = ("gt", "e9", "control", "low_lr")
BANDS = (
    ("0_to_1_hz", "0–1 Hz · 慢速变化"),
    ("1_to_3_hz", "1–3 Hz · 中速变化"),
    ("3_to_7_5_hz", "3–7.5 Hz · 高频变化"),
)
NAMES = ("真实动作\nGT", "E9", "E14\n维持 LR", "E14\n降低 LR")
COLORS = ("#AAB3BD", "#356FA0", "#CC6F21", "#277F78")


def values() -> dict[str, dict[str, list[float]]]:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    if payload["protocol"] != "protocol.json" or set(payload["results"]) != set(LABELS):
        raise ValueError("Unexpected spectrum audit structure")
    result = {}
    for label in LABELS:
        rows = payload["results"][label]["chains"]
        if [row["start"] for row in rows] != [0, 1000, 2000, 3000, 4000]:
            raise ValueError("The five source chains have changed")
        result[label] = {}
        for band, _ in BANDS:
            result[label][band] = [math.sqrt(row["groups"]["arm8"]
                                              ["velocity_band_variance_deg2_per_frame2"][band])
                                   for row in rows]
            if not all(math.isfinite(value) for value in result[label][band]):
                raise ValueError(f"Non-finite spectrum for {label}/{band}")
        archived = payload["results"][label]["equal_chain_mean"]["arm8"]["velocity_high_band_rms_deg_per_frame"]
        if not math.isclose(float(np.mean(result[label]["3_to_7_5_hz"])), archived, abs_tol=1e-10):
            raise ValueError(f"High-band aggregate mismatch for {label}")
    return result


def draw(data: dict[str, dict[str, list[float]]]) -> None:
    plt.rcParams.update({
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.8), sharey=True, facecolor="white")
    fig.subplots_adjust(left=.07, right=.987, top=.75, bottom=.23, wspace=.14)
    fig.suptitle("降学习率减少部分高频运动，残差仍在", y=.965, fontsize=17, weight="bold")
    fig.text(.5, .865, "五段已知开发片 / 四位说话人 · 每链 200 提交帧 · 手臂八关节 · SO(3) 物理角速度",
             ha="center", fontsize=10.5, color="#42505E")
    offsets = np.array([-.10, -.05, 0, .05, .10])
    for ax, (band, title) in zip(axes, BANDS):
        for x, label in enumerate(LABELS):
            samples = np.asarray(data[label][band])
            average = float(np.mean(samples))
            ax.bar(x, average, width=.69, color=COLORS[x], alpha=.78, edgecolor="#263644",
                   linewidth=.75, hatch=(None, None, "//", "\\\\")[x], zorder=2)
            ax.scatter(x + offsets, samples, s=23, facecolor="#17232E", edgecolor="white",
                       linewidth=.45, zorder=4)
            ax.annotate(f"{average:.2f}", (x, average), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=9, color="#263644", weight="bold")
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=11)
        ax.set_xticks(range(4), NAMES)
        ax.set_xlim(-.52, 3.52)
        ax.set_ylim(0, 2.75)
        ax.grid(axis="y", color="#DFE5EA", linewidth=.7, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=8)
    axes[0].set_ylabel("速度频段 RMS（°/帧）")
    fig.text(.5, .073, "柱：五条链各自频段 RMS 的等权均值   ·   点：各链数值（非置信区间）   ·   含窗口接缝；反复用于开发，非独立验证",
             ha="center", fontsize=9.4, color="#42505E")
    for suffix in (".png", ".pdf"):
        fig.savefig(OUT.with_suffix(suffix), dpi=190 if suffix == ".png" else None,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw(values())
