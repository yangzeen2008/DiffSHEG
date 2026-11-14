"""Plot the bounded E4/E9/E14 development comparison from archived outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E094 = BASE / "full_cache_lr_pair_v1/summary.json"
E095 = BASE / "late_lr_pair_v1/summary.json"
OUT = ROOT / "article/figures/v5_training_tradeoff_known100"


def load() -> dict[str, dict[str, float]]:
    first = json.loads(E094.read_text(encoding="utf-8"))
    second = json.loads(E095.read_text(encoding="utf-8"))
    if first["scope"] != second["scope"] or first["support"] != second["support"]:
        raise ValueError("The two archived comparisons use different scopes or supports")

    e9_first = first["models"]["control"]["rolling"]["global"]
    e9_second = second["models"]["e9"]["rolling"]["global"]
    for key, value in e9_first.items():
        if key in e9_second and isinstance(value, (int, float)):
            if abs(value - e9_second[key]) > 1e-12:
                raise ValueError(f"E9 replay mismatch: {key}")

    return {
        "E4": first["models"]["e4"]["rolling"]["global"],
        "E9": e9_first,
        "E14 original LR": second["models"]["control"]["rolling"]["global"],
        "E14 lower LR": second["models"]["low_lr"]["rolling"]["global"],
    }


def draw(data: dict[str, dict[str, float]]) -> None:
    plt.rcParams.update({
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "font.size": 10,
        "pdf.fonttype": 3,
        "ps.fonttype": 3,
    })
    colors = {
        "E4": "#5B6573",
        "E9": "#356FA0",
        "E14 original LR": "#CC6F21",
        "E14 lower LR": "#277F78",
    }
    markers = {"E4": "o", "E9": "s", "E14 original LR": "^", "E14 lower LR": "D"}
    xpos = {"E4": 0.0, "E9": 1.0, "E14 original LR": 1.88, "E14 lower LR": 2.12}
    panels = [
        ("arm_jerk_ratio", "手臂段内 jerk / GT ↓", 1.0, "{:.3f}"),
        ("arm_pose_rms_deg", "手臂姿态误差 RMS（度）↓", None, "{:.1f}"),
        ("arm_speed_ratio", "手臂速度 / GT →1", 1.0, "{:.3f}"),
        ("arm_excursion_ratio", "窗口手臂幅度 / GT →1", 1.0, "{:.3f}"),
        ("face_rmse", "全脸系数 RMSE ↓", None, "{:.3f}"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.8))
    fig.subplots_adjust(left=.065, right=.975, top=.82, bottom=.135, wspace=.24, hspace=.39)
    fig.suptitle("续训降低手臂抖动，但没有全面占优的终点", fontsize=18, weight="bold", y=.96)
    fig.text(.5, .895, "五段已知开发片 / 四位说话人 · 100 窗 · 自身历史滚动 · RK4/50 · 零后处理", ha="center", fontsize=11, color="#3B4654")

    for ax, (key, title, gt_line, fmt) in zip(axes.flat, panels):
        values = {name: data[name][key] for name in data}
        ymin, ymax = min(values.values()), max(values.values())
        span = max(ymax - ymin, max(abs(ymin), abs(ymax)) * .06)
        pad = span * .28
        if gt_line is not None:
            ymin = min(ymin, gt_line)
            ymax = max(ymax, gt_line)
        ax.set_ylim(max(0, ymin - pad), ymax + pad)
        ax.set_xlim(-.18, 2.30)
        ax.set_xticks([0, 1, 2], ["E4 / 5轮", "E9 / 10轮", "E14 / 15轮"])
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        ax.grid(axis="y", color="#DDE3E8", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        if gt_line is not None:
            ax.axhline(gt_line, color="#8F99A5", linewidth=1, linestyle="--", zorder=0)

        ax.plot([0, 1], [values["E4"], values["E9"]], color=colors["E9"], linewidth=2)
        for name in ("E14 original LR", "E14 lower LR"):
            ax.plot([1, xpos[name]], [values["E9"], values[name]], color=colors[name], linewidth=2)
        for name, value in values.items():
            ax.scatter(xpos[name], value, s=92, marker=markers[name], color=colors[name], edgecolor="white", linewidth=.9, zorder=5)
            ax.annotate(fmt.format(value), (xpos[name], value), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=colors[name], weight="bold")

    note = axes.flat[5]
    note.axis("off")
    note.text(.02, .92, "读图边界", fontsize=13, weight="bold", transform=note.transAxes)
    note.text(.02, .75, "E14 两点均从同一个 E9 模型与 Adam 状态出发；\n只改变随后五轮的学习率。", fontsize=10, linespacing=1.7, transform=note.transAxes)
    note.text(.02, .52, "E9 与 E4 来自同一全数据续训协议。\n这些是反复用于开发的五条链，未作独立确认。", fontsize=10, linespacing=1.7, transform=note.transAxes)
    note.text(.02, .26, "数值从 E-094/E-095 保存的逐窗汇总读取；\n图中的 GT=1 只适用于比值指标。", fontsize=10, linespacing=1.7, transform=note.transAxes)

    handles = [Line2D([0], [0], marker=markers[n], linestyle="None", color=colors[n], markersize=9, label={"E4": "E4 起点", "E9": "E9 原学习率", "E14 original LR": "E14 续用原学习率", "E14 lower LR": "E14 降低学习率"}[n]) for n in colors]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(.5, .04), frameon=False, fontsize=10)
    fig.savefig(OUT.with_suffix(".png"), dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    draw(load())
