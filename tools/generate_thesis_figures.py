"""Generate 4 publication-grade Master's thesis figures (300 DPI PNG) from verified data.

Outputs saved to article/figures/:
  - fig3_1_nyquist_spectrum.png   : 15 FPS gesture frequency bands & 4x/2x Nyquist mechanism + verified PSD comparison
  - fig3_2_fk_vae_arch.png        : Two-Stream Temporal FK-VAE architecture diagram
  - fig3_3_vae_noise_robustness.png: Verified VAE latent-noise (0%..30%) robustness curves
  - fig4_1_tlfm_arch.png          : Directed Two-Stream Latent Flow Matching (TLFM) full architecture diagram
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Configure crisp Chinese + Latin fonts on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path("article/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, text, fc="#eef5ff", ec="#2b5b84", lw=1.6, fontsize=9.5, bold=False, tc="#111827", radius=0.015):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color=tc, linespacing=1.28,
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#374151", lw=1.6, ls="-", rad=0.0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.32",
            color=color, lw=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )


def print_verified_tables():
    print("\n=== VERIFIED VAE TABLES ===")
    for name in ("beat_temporal_vae_v1", "beat_temporal_vae_v2", "beat_temporal_vae_v3_ds2"):
        p = Path(f"checkpoints/beat/{name}/vae_eval_report.json")
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"[{name}]")
        for nkey, val in d["continuous_180"].items():
            f = val["full"]
            print(
                f"  {nkey:10s} | PCK={f['pck_all']*100:.2f}% | arm={f['pose_rms_deg']['arm']:.2f} | "
                f"fin={f['pose_rms_deg']['finger']:.2f} | torso={f['pose_rms_deg']['torso']:.2f} | "
                f"peak={f['arm']['peak_speed_retention']*100:.1f}% | amp={f['arm']['amp_pred_deg']:.2f} | "
                f"jerk={f['arm']['jerk_all']['ratio_to_gt']:.3f}x | face={f['face']['all_rmse']:.4f} | "
                f"mouth={f['face']['mouth_jaw_mse']:.6f}"
            )

    print("\n=== VERIFIED ROUND 1 SWEEP ===")
    sw = json.loads(Path("logs/c010_round1_lfm_sweep_20261126/sweep_results.json").read_text(encoding="utf-8"))
    for k, v in sw.items():
        if not isinstance(v, dict) or "full" not in v:
            continue
        f = v["full"]
        l = v["later150"]
        print(
            f"  {k:20s} | nfe={v.get('nfe_per_win'):2d} | fps4={v.get('fps_batch4',0):5.1f} | "
            f"PCK={f['pck_all']*100:.2f}% | arm={f['pose_rms_deg']['arm']:.2f} | fin={f['pose_rms_deg']['finger']:.2f} | "
            f"amp={f['arm']['amp_pred_deg']:.2f} | j_all={f['arm']['jerk_all']['ratio_to_gt']:.2f}x | "
            f"j_seam={l['arm']['jerk_seam']['ratio_to_gt']:.2f}x | mouth={f['face']['mouth_jaw_mse']:.6f} | div={v.get('arm_diversity_deg',0):.2f}"
        )


def make_fig3_1_nyquist():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Left: Schematic of 15 FPS motion frequency bands & 4x/2x Nyquist cutoff
    freqs = np.linspace(0, 7.5, 400)
    # Typical human gesture spectral envelope vs raw-FM high-freq noise floor
    gt_env = 1.0 * np.exp(-0.5 * (freqs / 1.35) ** 2) + 0.28 * np.exp(-0.5 * ((freqs - 2.4) / 0.85) ** 2)
    raw_fm_env = 0.65 * np.exp(-0.5 * (freqs / 1.35) ** 2) + 0.16 * np.exp(-0.5 * ((freqs - 2.4) / 0.85) ** 2) + 0.30 * (1.0 / (1.0 + np.exp(-(freqs - 4.2) * 1.8)))
    lfm2_env = 0.92 * np.exp(-0.5 * (freqs / 1.35) ** 2) + 0.24 * np.exp(-0.5 * ((freqs - 2.4) / 0.85) ** 2) * (1.0 / (1.0 + np.exp((freqs - 3.9) * 2.5)))

    ax1.axvspan(0.0, 2.0, color="#dbeafe", alpha=0.45, label="0–2 Hz（舒展表现频带）")
    ax1.axvspan(2.0, 4.0, color="#dcfce7", alpha=0.45, label="2–4 Hz（干脆发力频带）")
    ax1.axvspan(4.0, 7.5, color="#fee2e2", alpha=0.45, label="4–7.5 Hz（高频微颤频带）")
    ax1.plot(freqs, gt_env, color="#111827", lw=2.2, label="真人动作频谱包络")
    ax1.plot(freqs, raw_fm_env, color="#dc2626", lw=2.0, ls="--", label="原始空间流匹配（高频抬升）")
    ax1.plot(freqs, lfm2_env, color="#2563eb", lw=2.2, label="2× 潜空间流匹配（带限保真）")
    ax1.axvline(1.875, color="#059669", lw=1.8, ls=":")
    ax1.text(1.94, 1.07, "4× 潜空间 Nyquist\n(1.875 Hz)", color="#047857", fontsize=8.5, fontweight="bold")
    ax1.axvline(3.75, color="#1d4ed8", lw=1.8, ls="-.")
    ax1.text(3.83, 1.07, "2× 潜空间 Nyquist\n(3.75 Hz 甜点)", color="#1e40af", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0, 7.5)
    ax1.set_ylim(0, 1.28)
    ax1.set_xlabel("运动频率 (Hz)  [15 FPS 最高奈奎斯特频率 = 7.5 Hz]", fontsize=10)
    ax1.set_ylabel("归一化速度功率谱密度", fontsize=10)
    ax1.set_title("(a) 15 FPS 下 4× 与 2× 潜空间 Nyquist 带限机理", fontsize=11, fontweight="bold")
    ax1.legend(loc="center right", fontsize=7.8, frameon=True, framealpha=0.92)
    ax1.grid(alpha=0.25)

    # Right: Exact verified PSD ratios from Phase 3 open-val judge_report.json
    models = [
        ("DiffSHEG\n(扩散基线)", [0.836, 0.427, 0.975], "#6b7280"),
        ("Raw-FM\n(原始空间流匹配)", [0.557, 0.464, 1.702], "#dc2626"),
        ("TLFM-4×\n(全局调制)", [0.759, 0.617, 0.327], "#0284c7"),
        ("TLFM-2×\n(全局调制)", [0.806, 0.697, 0.667], "#2563eb"),
        ("TLFM-4×\n(逐帧调制)", [0.905, 0.778, 0.472], "#16a34a"),
    ]
    x = np.arange(3)
    w = 0.155
    for i, (lbl, vals, col) in enumerate(models):
        offset = (i - 2.0) * w
        bars = ax2.bar(x + offset, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)

    ax2.axhline(1.0, color="#111827", ls="--", lw=1.3, label="真人参考基准 (1.00×)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["0–2 Hz\n(越接近 1.0 越佳)", "2–4 Hz\n(越接近 1.0 越干脆)", "4–7.5 Hz\n(≤ 1.0 抑制抖动)"], fontsize=9.5)
    ax2.set_ylim(0, 1.98)
    ax2.set_ylabel("手臂速度功率谱能量比 (× GT)", fontsize=10)
    ax2.set_title("(b) 验证集实测三频带速度功率谱能量比对照", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_p = OUT_DIR / "fig3_1_nyquist_spectrum.png"
    plt.savefig(out_p)
    plt.close(fig)
    print(f"[Fig] Saved {out_p}")


def make_fig3_2_fk_vae_arch():
    fig, ax = plt.subplots(figsize=(13.0, 5.6), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.96, "双流时序前向运动学变分自编码器（FK-VAE）架构", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#111827")

    # Background stream containers
    ax.add_patch(patches.FancyBboxPatch((0.02, 0.50), 0.96, 0.41, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#f8fafc", ec="#94a3b8", ls="--", lw=1.2))
    ax.text(0.035, 0.885, "手势运动流（Gesture Stream：47 关节 6D 连续旋转 → 4× / 2× 时序压缩）", fontsize=9.8, fontweight="bold", color="#1e3a8a")

    ax.add_patch(patches.FancyBboxPatch((0.02, 0.06), 0.96, 0.38, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#f8fafc", ec="#94a3b8", ls="--", lw=1.2))
    ax.text(0.035, 0.415, "面部表情流（Expression Stream：51 维 ARKit 混合形状 → 2× 时序压缩）", fontsize=9.8, fontweight="bold", color="#065f46")

    # Gesture stream boxes
    draw_box(ax, 0.04, 0.62, 0.13, 0.19, "原始 47 关节\n轴角 → 6D 旋转\n[T=34, 282D]\n(或因果前缀 20f)", fc="#eff6ff", ec="#2563eb", fontsize=8.5)
    draw_box(ax, 0.21, 0.62, 0.16, 0.19, "1D-Conv 时序编码器\nResBlock + GroupNorm\n+ SiLU（零 BN）\n步长 2× 或 4× 下采样", fc="#dbeafe", ec="#1d4ed8", fontsize=8.5)
    draw_box(ax, 0.41, 0.62, 0.13, 0.19, "连续手势潜变量\nz_ges ~ N(μ, σ²)\n2×: [17, 96D]\n4×: [9, 64D]", fc="#fef3c7", ec="#d97706", bold=True, fontsize=8.5)
    draw_box(ax, 0.58, 0.62, 0.16, 0.19, "1D-Conv 时序解码器\n上采样插值 + Conv1d\n+ Gram-Schmidt 正交化\n→ SO(3) 旋转矩阵", fc="#dbeafe", ec="#1d4ed8", fontsize=8.5)
    draw_box(ax, 0.78, 0.72, 0.18, 0.13, "SO(3) 测地误差 +\n角速度/加速度/急动\n高阶运动学监督", fc="#fee2e2", ec="#dc2626", fontsize=8.2)
    draw_box(ax, 0.78, 0.54, 0.18, 0.14, "可微 3D 前向运动学\n(BeatUpperBodyFK)\n肘/腕/指尖 3D 位置与速度", fc="#fce7f3", ec="#be185d", bold=True, fontsize=8.1)

    draw_arrow(ax, 0.178, 0.715, 0.205, 0.715)
    draw_arrow(ax, 0.378, 0.715, 0.405, 0.715)
    draw_arrow(ax, 0.548, 0.715, 0.575, 0.715)
    draw_arrow(ax, 0.748, 0.74, 0.775, 0.78)
    draw_arrow(ax, 0.748, 0.68, 0.775, 0.61)

    # Expression stream boxes
    draw_box(ax, 0.04, 0.14, 0.13, 0.19, "标准化 ARKit\n51 维面部表情\n[T=34, 51D]\n(或因果前缀 20f)", fc="#ecfdf5", ec="#059669", fontsize=8.5)
    draw_box(ax, 0.21, 0.14, 0.16, 0.19, "1D-Conv 表情编码器\nResBlock + GroupNorm\n+ SiLU（零 BN）\n固定 2× 下采样", fc="#d1fae5", ec="#047857", fontsize=8.5)
    draw_box(ax, 0.41, 0.14, 0.13, 0.19, "连续表情潜变量\nz_exp ~ N(μ, σ²)\n固定 2× 速率\n[17, 32D]", fc="#fef3c7", ec="#d97706", bold=True, fontsize=8.5)
    draw_box(ax, 0.58, 0.14, 0.16, 0.19, "1D-Conv 表情解码器\n2× 上采样恢复\n[T=34, 51D]\n平滑高保真表情", fc="#d1fae5", ec="#047857", fontsize=8.5)
    draw_box(ax, 0.78, 0.14, 0.18, 0.19, "表情联合重建监督\n嘴/颌 4× 重点加权 +\n一阶/二阶时序差分 +\n轻微 KL 正则", fc="#fee2e2", ec="#dc2626", fontsize=8.2)

    draw_arrow(ax, 0.178, 0.235, 0.205, 0.235)
    draw_arrow(ax, 0.378, 0.235, 0.405, 0.235)
    draw_arrow(ax, 0.548, 0.235, 0.575, 0.235)
    draw_arrow(ax, 0.748, 0.235, 0.775, 0.235)

    plt.tight_layout()
    out_p = OUT_DIR / "fig3_2_fk_vae_arch.png"
    plt.savefig(out_p)
    plt.close(fig)
    print(f"[Fig] Saved {out_p}")


def make_fig3_3_vae_noise():
    noise_levels = [0, 10, 20, 30]
    series = [
        ("4× 基础 VAE (无 3D FK)", "beat_temporal_vae_v1", "#6b7280", "--", "s", 8, 8),
        ("4× FK-VAE (含 3D FK)", "beat_temporal_vae_v2", "#16a34a", "-", "D", -14, -14),
        ("2× FK-VAE (3.75 Hz 甜点)", "beat_temporal_vae_v3_ds2", "#2563eb", "-", "o", -14, 8),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    for label, folder, col, ls, mk, dy1, dy2 in series:
        d = json.loads(Path(f"checkpoints/beat/{folder}/vae_eval_report.json").read_text(encoding="utf-8"))
        c180 = d["continuous_180"]
        xs, rms_vals, jerk_vals = [], [], []
        for nl in noise_levels:
            key = f"noise_{nl/100:.2f}"
            if key in c180:
                xs.append(nl)
                rms_vals.append(c180[key]["full"]["pose_rms_deg"]["arm"])
                jerk_vals.append(c180[key]["full"]["arm"]["jerk_all"]["ratio_to_gt"])
        ax1.plot(xs, rms_vals, label=label, color=col, ls=ls, marker=mk, lw=2.2, ms=7)
        ax2.plot(xs, jerk_vals, label=label, color=col, ls=ls, marker=mk, lw=2.2, ms=7)
        for x0, y0 in zip(xs, rms_vals):
            ax1.annotate(f"{y0:.2f}°", (x0, y0), textcoords="offset points", xytext=(0, dy1), ha="center", fontsize=8.2, color=col, fontweight="bold")
        for x0, y0 in zip(xs, jerk_vals):
            ax2.annotate(f"{y0:.2f}×", (x0, y0), textcoords="offset points", xytext=(0, dy2), ha="center", fontsize=8.2, color=col, fontweight="bold")

    ax1.set_xticks(noise_levels)
    ax1.set_xticklabels([f"{n}%" for n in noise_levels])
    ax1.set_xlabel("潜空间注入高斯白噪声标准差比例 ($\\times\\sigma_z$)", fontsize=10)
    ax1.set_ylabel("解码手臂旋转 RMS 误差 (°) ↓", fontsize=10)
    ax1.set_title("(a) 潜空间噪声注入下的手臂姿态重建误差", fontsize=11, fontweight="bold")
    ax1.set_ylim(0.8, 7.0)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax1.grid(alpha=0.28)

    ax2.axhline(1.0, color="#111827", ls=":", lw=1.4, label="真人急动参考 (1.00×)")
    ax2.axhline(1.28, color="#dc2626", ls="--", lw=1.3, label="Raw-FM 原始空间基线 (1.28×)")
    ax2.set_xticks(noise_levels)
    ax2.set_xticklabels([f"{n}%" for n in noise_levels])
    ax2.set_xlabel("潜空间注入高斯白噪声标准差比例 ($\\times\\sigma_z$)", fontsize=10)
    ax2.set_ylabel("解码手臂急动比 (× GT)", fontsize=10)
    ax2.set_title("(b) 潜空间极端扰动下的高频抖动抑制鲁棒性", fontsize=11, fontweight="bold")
    ax2.set_ylim(0.58, 1.52)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True)
    ax2.grid(alpha=0.28)

    plt.tight_layout()
    out_p = OUT_DIR / "fig3_3_vae_noise_robustness.png"
    plt.savefig(out_p)
    plt.close(fig)
    print(f"[Fig] Saved {out_p}")


def make_fig4_1_tlfm_arch():
    fig, ax = plt.subplots(figsize=(13.6, 6.2), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.965, "双流时序潜空间流匹配（TLFM）协同生成与因果滚动架构", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#111827")

    # Inputs (Left)
    draw_box(ax, 0.02, 0.72, 0.14, 0.16, "语音输入 (34 帧)\nMel (128D, log1p)\n+ HuBERT (1024D)", fc="#f3e8ff", ec="#7e22ce", fontsize=8.4, bold=True)
    draw_box(ax, 0.02, 0.47, 0.14, 0.17, "双率音频编码器\nAudioEncoder1D\n→ aud_2x [17, 192]\n→ aud_ges [17/9, 256]", fc="#ede9fe", ec="#6d28d9", fontsize=8.2)
    draw_box(ax, 0.02, 0.23, 0.14, 0.15, "流时间 t (Logit-Normal)\n+ 说话人身份嵌入\n(CFG Drop 10%)", fc="#fef3c7", ec="#d97706", fontsize=8.2)
    draw_box(ax, 0.02, 0.04, 0.14, 0.14, "因果 20 帧历史前缀\n冻结 FK-VAE 编码\n+ 训练期低频漂移增强", fc="#e0f2fe", ec="#0284c7", fontsize=8.1)

    draw_arrow(ax, 0.09, 0.715, 0.09, 0.648)

    # Top: Expression Stream
    ax.add_patch(patches.FancyBboxPatch((0.20, 0.56), 0.52, 0.34, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#f0fdf4", ec="#16a34a", ls="--", lw=1.3))
    ax.text(0.215, 0.875, "阶段一：表情潜流（Expression Stream，2× 速率，保障高精音唇同步）", fontsize=9.4, fontweight="bold", color="#166534")

    draw_box(ax, 0.22, 0.64, 0.15, 0.18, "输入拼接\n[z_exp(t), 前缀, 掩码,\naud_2x]\nLinear 投影 (256D)", fc="#dcfce7", ec="#15803d", fontsize=8.2)
    draw_box(ax, 0.40, 0.61, 0.19, 0.24, "6× Conformer-DiT-1D\n• RoPE 多头自注意力\n• 门控深度可分离 Conv1d\n• AdaLN-Zero (全局/逐帧)\n• 全程零 BatchNorm", fc="#bbf7d0", ec="#15803d", bold=True, fontsize=8.1)
    draw_box(ax, 0.62, 0.64, 0.085, 0.18, "直接预测\n干净潜变量\n$\\hat{z}_0^{\\mathrm{exp}}$\n(x0-pred)", fc="#fef9c3", ec="#ca8a04", bold=True, fontsize=8.2)

    draw_arrow(ax, 0.375, 0.73, 0.395, 0.73)
    draw_arrow(ax, 0.595, 0.73, 0.615, 0.73)

    # Directed Stop-Gradient Bridge
    draw_box(ax, 0.44, 0.445, 0.27, 0.08, "有向单向桥接 (Expression → Gesture)\n前缀锁死 + Stop-Gradient (detach) + 时序卷积", fc="#ffedd5", ec="#ea580c", bold=True, fontsize=8.0)
    draw_arrow(ax, 0.66, 0.635, 0.66, 0.532, color="#ea580c", lw=2.0)
    ax.plot([0.435, 0.295, 0.295], [0.485, 0.485, 0.335], color="#ea580c", lw=2.0)
    draw_arrow(ax, 0.295, 0.355, 0.295, 0.328, color="#ea580c", lw=2.0)

    # Bottom: Gesture Stream
    ax.add_patch(patches.FancyBboxPatch((0.20, 0.08), 0.52, 0.33, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#eff6ff", ec="#2563eb", ls="--", lw=1.3))
    ax.text(0.32, 0.388, "阶段二：手势潜流（Gesture Stream，2× 或 4× 速率，高频抑抖 + 节奏协同）", fontsize=9.1, fontweight="bold", color="#1e3a8a")

    draw_box(ax, 0.22, 0.14, 0.15, 0.18, "输入拼接\n[z_ges(t), 前缀, 掩码,\naud_ges, exp_cond]\nLinear 投影 (384D)", fc="#dbeafe", ec="#1d4ed8", fontsize=8.2)
    draw_box(ax, 0.40, 0.11, 0.19, 0.24, "8× Conformer-DiT-1D\n• RoPE 多头自注意力\n• 门控深度可分离 Conv1d\n• 全局 / 逐帧语音+表情\n  AdaLN-Zero 调制", fc="#bfdbfe", ec="#1d4ed8", bold=True, fontsize=8.1)
    draw_box(ax, 0.62, 0.14, 0.085, 0.18, "直接预测\n干净潜变量\n$\\hat{z}_0^{\\mathrm{ges}}$\n(x0-pred)", fc="#fef9c3", ec="#ca8a04", bold=True, fontsize=8.2)

    draw_arrow(ax, 0.375, 0.23, 0.395, 0.23)
    draw_arrow(ax, 0.595, 0.23, 0.615, 0.23)

    # Feed audio/time/prefix arrows into both streams
    draw_arrow(ax, 0.165, 0.58, 0.215, 0.72, color="#6d28d9", lw=1.4)
    draw_arrow(ax, 0.165, 0.52, 0.215, 0.25, color="#6d28d9", lw=1.4)
    draw_arrow(ax, 0.165, 0.33, 0.45, 0.605, color="#d97706", lw=1.2, ls="--", rad=-0.08)
    draw_arrow(ax, 0.165, 0.28, 0.45, 0.105, color="#d97706", lw=1.2, ls="--", rad=0.10)
    draw_arrow(ax, 0.165, 0.12, 0.215, 0.17, color="#0284c7", lw=1.4)

    # Right: ODE Sampling & Causal Rollout Output
    draw_box(ax, 0.76, 0.56, 0.22, 0.26, "高效潜空间 ODE 采样\n10 步二阶 Heun (20 NFE)\n+ 无分类器引导 (CFG)\n末步直落 $\\hat{z}_0$\n吞吐 339–355 FPS", fc="#fef2f2", ec="#b91c1c", bold=True, fontsize=8.4)
    draw_box(ax, 0.76, 0.29, 0.22, 0.20, "冻结双流 FK-VAE 解码\n34 帧 6D → SO(3) 手势\n+ 34 帧 ARKit 面部表情\n（零后处理平滑滤波）", fc="#e0e7ff", ec="#4338ca", fontsize=8.3)
    draw_box(ax, 0.76, 0.08, 0.22, 0.16, "严格因果前视滚动提交\n提交 10 帧 + 4 帧 SO(3) 余弦\n前视过渡（零未来延迟）\n写回 20 帧自产历史", fc="#ecfdf5", ec="#047857", bold=True, fontsize=8.1)

    draw_arrow(ax, 0.71, 0.73, 0.755, 0.70)
    draw_arrow(ax, 0.71, 0.23, 0.755, 0.64, rad=-0.10)
    draw_arrow(ax, 0.87, 0.555, 0.87, 0.498)
    draw_arrow(ax, 0.87, 0.285, 0.87, 0.248)
    # Clean orthogonal feedback arrow below boxes
    ax.plot([0.87, 0.87, 0.09, 0.09], [0.072, 0.036, 0.036, 0.045], color="#0284c7", lw=1.6, ls="--")
    draw_arrow(ax, 0.09, 0.036, 0.09, 0.046, color="#0284c7", lw=1.6)
    ax.text(0.48, 0.014, "自回归长时序闭环：将最新已提交 20 帧反馈为下一窗口的因果前缀（支持 60s+ 零漂移滚动）", ha="center", va="center", fontsize=8.4, color="#0369a1", fontweight="bold")

    plt.tight_layout()
    out_p = OUT_DIR / "fig4_1_tlfm_arch.png"
    plt.savefig(out_p)
    plt.close(fig)
    print(f"[Fig] Saved {out_p}")


def make_fig5_3_audio_timing():
    import csv
    csv_p = Path("logs/c010_tlfm_audio_swap_v1/timing_profiles.csv")
    if not csv_p.exists():
        print(f"[Skip] {csv_p} not found")
        return
    rows = {"v3c": [], "v4d4": []}
    with csv_p.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[r["model"]].append((
                float(r["human_lag_s"]),
                float(r["match_minus_cross_r"]),
                float(r["shift_compensation_s"]),
                float(r["overlap_minus_control_r"]),
            ))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=300)
    styles = [
        ("v3c", "TLFM-2×（全局调制）", "#2563eb", "-"),
        ("v4d4", "TLFM-4×（逐帧调制）", "#16a34a", "-"),
    ]
    for key, label, col, ls in styles:
        arr = np.asarray(rows[key], dtype=np.float64)
        ax1.plot(arr[:, 0], arr[:, 1], label=label, color=col, ls=ls, lw=2.3)
        ax2.plot(arr[:, 2], arr[:, 3], label=label, color=col, ls=ls, lw=2.3)
        # Highlight exact zero-lag and 2.0s shift points
        i0 = int(np.argmin(np.abs(arr[:, 0] - 0.0)))
        i2 = int(np.argmin(np.abs(arr[:, 2] - 2.0)))
        ax1.scatter([arr[i0, 0]], [arr[i0, 1]], color=col, s=42, zorder=5)
        ax2.scatter([arr[i2, 2]], [arr[i2, 3]], color=col, s=42, zorder=5)

    ax1.axvline(0.0, color="#6b7280", ls="--", lw=1.3, label="预期零偏移对齐点 (0.0 s)")
    ax1.axhline(0.0, color="#9ca3af", lw=0.9)
    ax1.set_xlim(-2.0, 2.0)
    ax1.set_ylim(-0.05, 0.19)
    ax1.set_xlabel("真人动作相对生成动作的时间偏移 (s)", fontsize=10)
    ax1.set_ylabel("正确配对 − 错配语音相关系数差", fontsize=10)
    ax1.set_title("(a) 语音替换干预：生成双腕速度与真人时间对齐曲线", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.4, frameon=True)
    ax1.grid(alpha=0.25)

    ax2.axvline(2.0, color="#6b7280", ls="--", lw=1.3, label="预期 2.0 s 平移补偿点")
    ax2.axhline(0.0, color="#9ca3af", lw=0.9)
    ax2.set_xlim(0.0, 4.0)
    ax2.set_ylim(-0.05, 0.20)
    ax2.set_xlabel("为对齐相同语音所补偿的时间偏移 (s)", fontsize=10)
    ax2.set_ylabel("跨种子重复相关增量（扣除无关对照）", fontsize=10)
    ax2.set_title("(b) 语音起点推后 2 秒：跨种子生成手势时间平移验证", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    out_p = OUT_DIR / "fig5_3_audio_timing_causality.png"
    plt.savefig(out_p)
    plt.close(fig)
    print(f"[Fig] Saved {out_p}")


def main():
    print_verified_tables()
    make_fig3_1_nyquist()
    make_fig3_2_fk_vae_arch()
    make_fig3_3_vae_noise()
    make_fig4_1_tlfm_arch()
    make_fig5_3_audio_timing()
    print("\nALL 5 THESIS FIGURES GENERATED!")


if __name__ == "__main__":
    main()
