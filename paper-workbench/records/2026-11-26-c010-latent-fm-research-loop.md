# C-010 双流时序 VAE + 潜空间流匹配长程研究循环

启动日期：2026-11-26。用户授权按最优技术路线持续推进长程研究循环。

## 研究目标与核心指标边界

在严格隔离封存 52 段独立测试集的前提下（仅使用 BEAT 训练集 38,468 窗训练、4 条开放验证录制 Scott 93/92 & Lawrence 94/90 × 两种子 144123/244123 的 180 帧滚动面板评测），围绕 **双流时序 1D-Conv VAE + 潜空间有向 `x0`-prediction Conformer-DiT-1D Flow Matching** 推进以下五个里程碑：

1. **Round 1（零重训推理边界与视觉导出）**：
   - 在已训练的 `beat_latent_fm_v1` 上系统扫测采样步数（`5 / 10 / 15 / 25`）、求解器（`euler / heun`）、因果前视融合帧数（`0 / 2 / 3 / 4`）与初始噪声温度（`0.80 / 0.90 / 1.00`），摸清实时速度下限与“顺滑 vs 干脆”平衡点。
   - 导出 `Scott 93` 与 `Lawrence 94`（种子 `144123`）的 `GT / Official / E9 / LFM-v1` 规范化 BVH 文件，供正常速度视觉复核。
2. **Round 2（VAE v2：保峰速与运动学精度升级）**：
   - 诊断 v1 VAE 存在的约 `4.28°` 手臂 / `3.26°` 手指重建误差及 `0.73×` 轻微偏软 jerk，检验更高容量/更低 KL + 显式前向运动学（FK）腕肘指尖 3D 位置/速度监督（或手势 2× vs 4× 时间压缩对照），目标把干净重建推进到 `arm_rms < 2.2°`、`peak_ret > 93%`、`arm_jerk ≈ 0.85–0.98× GT`，同时保持 20%–30% 潜空间噪声下无高频抖动爆炸。
3. **Round 3（Latent FM v2：抗过拟合 + 解码空间物理监督，冲刺 Official 姿态精度）**：
   - 针对 v1 在 Ep 75 后训练集过拟合（`val arm_rms` 停在 `37.52°` vs Official `34.67°`，`Scott 92` 单片略弱于 E9）的问题，加入更强泛化正则（`dropout=0.10`, `weight_decay=1e-2`, 音频 SpecAugment 掩码）及低 $t$ 区间经冻结 VAE 解码器的 SO(3) 姿态/速度联合监督。
   - 目标：在保持全段/接缝低抖动（`0.65×–0.95× GT`）、高幅度（`≥ 24.5°`）、低嘴/颌 MSE（`≤ 0.0040`）与多种子多样性（`arm_div ≥ 25°`）的前提下，推动 `PCK` 逼近/超过 `84–86%`、手臂 RMS 压至 `≤ 35.5°`、4/4 条录制全面优于 E9。
4. **Round 4（论文级严格单变量消融）**：
   - 在最优潜空间框架下补齐核心消融对照（`x0`-pred vs `v`-pred、Conformer-RoPE+Conv1d vs Linear Attention、有/无表情到动作有向条件、有/无因果前缀漂移增强、有/无 EMA），形成可直接入表的实验证据。
5. **Round 5（工作台与论文同步收口）**：
   - 将所有经独立复核的表格、消融结论、BVH 产物与证据边界同步写入 `paper-workbench/C010_CURRENT.md`、`paper-workbench/claims.md` 及 `article/thesis_draft.md`。

## 基线锚点（Round 0，2026-11-26）

详见 [2026-11-26-c010-temporal-vae-latent-fm-jitter-solution.md](2026-11-26-c010-temporal-vae-latent-fm-jitter-solution.md)：
- Official DiffSHEG (Ep 999): `PCK 86.00%`, `arm 34.67°`, `fin 16.59°`, `amp 23.42°`, `arm_jerk 1.39× (later150 0.94×, seam 1.22×)`, `mouth_mse 0.007967`, `uf_jerk 1.05×`.
- FM E9 (原始空间, 200 NFE): `PCK 80.98%`, `arm 40.10°`, `fin 21.38°`, `amp 20.43°`, `arm_jerk 1.28× (seam 1.50×)`, `mouth_mse 0.007118`, `uf_jerk 1.81×`.
- **LFM v1-b0 (零后处理, 50 NFE)**: `PCK 81.71%`, `arm 38.39°`, `fin 20.31°`, `amp 23.52°`, `arm_jerk 0.83× (f30 0.51×, intra 0.56×, seam 1.27×)`, `mouth_mse 0.004000`, `uf_jerk 0.81×`.
- **LFM v1-b4 (因果 4 帧前视融合, 50 NFE)**: `PCK 81.55%`, `arm 37.52°`, `fin 20.55°`, `amp 24.00°`, `arm_jerk 0.59× (seam 0.55×)`, `mouth_mse 0.003897`, `uf_jerk 0.79×`.

## 调度与退出规则

- 定时触发：当前对话内每 25 分钟自动触发一次（`*/25 * * * *`，上限 16 轮）。
- 每轮执行逻辑：先检查是否有运行中的 GPU 后台任务；若有则查看进度并等待其完成，若无则读取上一轮指标，按上述里程碑推进下一个可证伪实验，并在本文件与 `C010_CURRENT.md` 记录结果。
- 自动停止条件：完成全部 5 个里程碑，或连续 3 轮无有效推进/遇不可自动解除的阻塞时自动取消定时任务并汇总汇报。
- 严格禁令：未经用户新授权，绝不读取或评估封存的 52 段独立测试集；不修改原 E9/Official 封存权重或历史评估归档。

## 轮次日志

- **Round 0（2026-11-26 03:04）**：完成 `beat_temporal_vae_v1`（40 ep）与 `beat_latent_fm_v1`（120 ep）训练及完整分录制/多样性/GPU 耗时审计，确立潜空间去抖基线。
- **Round 1（2026-11-26 23:41）**：完成 `beat_latent_fm_v1` 零重训 11 组推理扫测（[sweep_results.json](../../logs/c010_round1_lfm_sweep_20261126/sweep_results.json)）及 `Scott 93` / `Lawrence 94` 共 10 份 15 FPS 规范化对比 BVH 导出（`bvh_output/latent_fm_v1_compare/`）。核心发现：
  1. **`heun10_b4_t1.00`（仅 20 NFE/窗，比 E9 少 10×）为帕累托最优点**：batch=4 吞吐达 **99.9 FPS**，且多项指标略优于 50 NFE 的 `heun25_b4`（`PCK 81.81%`、`ArmRMS 37.42°`、`FinRMS 20.25°`、`Amp 24.02°`、`J_all 0.58×`、`J_seam 0.55×`、`MouthMSE 0.003872`、`ArmDiv 31.26°`）；即使 5 步 Heun（10 NFE）也可达 **194.3 FPS**（`ArmRMS 37.91°`, `Amp 22.34°`, `J_all 0.56×`）。
  2. **融合帧数对照**：`b0 → b2 → b3 → b4` 使接缝 jerk 从 `1.27× → 0.75× → 0.60× → 0.55×` 单调下降且幅度与嘴部误差同步改善；`b2` 已可消除接缝尖峰，`b4` 最平滑。
  3. **噪声温度反例**：降低温度（`t=0.85/0.70/0.50`）虽可拉高 PCK（至 `83.32%`），但会明显压扁摆幅（`24.02° → 12.58°`）并过度钝化动态（`J_all → 0.17×`），**否决降温度捷径**，后续保持 `t=1.00`，通过 Round 2（FK 增强 VAE v2）与 Round 3（抗过拟合+解码物理监督 Latent FM v2）获取真实姿态与干脆度提升。
- **Round 2（2026-11-27 00:02 完成）**：FK 增强版 `beat_temporal_vae_v2`（`9.53M` 手势参数，`z=96`, `h=320`, `kl=5e-5`, `fk=0.5`, 50 epochs）全面超越 v1（详见 [vae_eval_report.json](../../checkpoints/beat/beat_temporal_vae_v2/vae_eval_report.json)）：
  - 34 帧滑动窗干净重建：`PCK 100.00%`，手臂 RMS `4.28° → 3.94°`（首 30 帧 `3.47° → 3.16°`），手臂幅度 `28.82° → 29.16° / 29.47°`（**98.95% 保真**），手臂/手指 jerk 分别提升至更干脆自然的 `0.79× / 0.68× GT`（接缝 `0.70×`），全脸 RMSE `0.0061`、嘴/颌 MSE `0.000039`、上半脸 jerk `0.99× GT`。
  - 30% 潜空间高斯噪声压力测试：手臂 RMS 从 v1 的 `5.81°` 降至 **`5.06°`**，且从 `0% → 30%` 潜噪手臂 jerk 始终锁定在 **`0.74× → 0.74× GT`**（零高频抖动增长）。
- **Round 3（2026-11-27 01:11 完成）**：基于 VAE v2 训练 `beat_latent_fm_v2`（90 epochs，抗过拟合 SpecAugment + 低 $t$ 解码物理监督，最优 EMA 位于 Ep 60；详见 [benchmark_comparison.json](../../checkpoints/beat/beat_latent_fm_v2/benchmark_comparison.json)）。关键结果与精准诊断：
  - **后 150 帧滚动阶段（83% 帧支撑）全面刷新最佳**：`LFM-v2 (heun10_b4)` 将后 150 帧 `PCK` 由 v1 的 `81.06% → 82.12%`，手臂 RMS 由 `37.21° → 36.72°`（较 E9 `40.20°` 降 `3.48°`，仅距 Official `35.60°` 差 `1.12°`），手指 RMS `21.18° → 20.10°`，峰速保留由 `27.7% → 37.7%`（`cfg1.25` 达 `39.9%`），嘴/颌 MSE 创新低 **`0.003452`**（`cfg1.25` **`0.003308`**，比 Official 低 64%），上半脸 jerk 精准对齐真人 **`0.98× GT`**，手臂接缝 jerk `0.52× GT`（匹配误差 `30,071` vs Official `35,843` / E9 `42,638`）。
  - **首 30 帧冷启动退化归因与修复**：全段合并 `PCK 81.18% / ArmRMS 38.09°` 略受首 30 帧（`44.31°` vs v1 `38.99°`）拖累，代码复核精准定位为 `decoded_loss_weight` 仅对 `[20:34]` 施加监督而漏掉了无前缀冷启动窗的 `[0:20]` 自由帧；已立即在 `tools/train_latent_fm.py` 修正为按 `is_warm` 动态覆盖全部自由帧。
- **Round 4（2026-11-27 02:35 完成）**：在统一 `beat_temporal_vae_v2`、30 epochs、20 NFE `heun10` 预算下完成全部 6 组控制变量消融（[ablation_summary.json](../../logs/c010_round4_ablations_20261127/ablation_summary.json) · [ablation_table.md](../../logs/c010_round4_ablations_20261127/ablation_table.md)）：
  - **`x0`-pred vs `v`-pred**：同预算 Ep 30 终点 `ref_30ep_full`（`x0`-pred：`PCK 81.66%`, `ArmRMS 37.59°`, `Amp 23.65°`, `MouthMSE 0.004261`）全面优于 `ab1_v_pred` Ep 30（`PCK 81.34%`, `ArmRMS 38.12°`, `Amp 23.5°`, `MouthMSE 0.004619`）；且 `ab1_v_pred` 在 Ep 1 零后处理下接缝 jerk 曾暴涨至 **`2.95× GT`**（`85,701°/s³`）、嘴部 MSE 恶化至 `0.008503`（`ref` 零后处理接缝仅 `1.22×`）。同时，即使改用 `v`-pred，潜空间内窗内 jerk 仍维持 `0.58×–0.73×`，证明**双流 1D-Conv VAE 潜空间是去抖的第一结构性根因，`x0`-pred 则进一步守住接缝连续性与精准口型**。
  - **Conformer (RoPE+Conv1d) vs Linear Attention**：`ab2_linear_attn` 使 `PCK` 下降 `0.99%`（`81.66% → 80.67%`）、手指 RMS 上升 `+0.73°`（`20.31° → 21.04°`）、摆幅收缩 `-0.69°`、零后处理接缝恶化（`1.22× → 1.30×`）、嘴/颌 MSE 恶化（`0.004261 → 0.004475`）。
  - **有向 `Expression → Gesture` 条件**：`ab3_no_expr2ges` 使 `PCK` 下降 `0.37%`、摆幅收缩 `-0.82°`（`23.65° → 22.83°`）、零后处理接缝由 `1.22× → 1.31×`。
  - **因果前缀漂移增强**：`ab4_no_prefix_drift` 使 `PCK` 下降 `0.44%`、后 150 帧手臂/嘴部均略退化。
  - **同检查点非 EMA 对照（保留诚实反例）**：在 30 轮较短预算且余弦退火末期（`lr=9e-6`），`ab5_no_ema_same_step` 在线权重（后 150 帧 `ArmRMS 35.46°` 略胜 Official `35.60°`、`PCK 82.04%`、`MouthMSE 0.004116`）优于滞后的 `0.999` EMA，但上半脸 jerk 偏高（`1.13×` vs `1.08×`）且摆幅略小（`23.31°` vs `23.65°`）；长训或需适配更短 EMA 半衰期。
- **Round 5（2026-11-27 02:36 完成，第一阶段收束）**：已将 Round 0–4 全部复核数据、消融表、BVH 产物索引与证据边界同步写入 `paper-workbench/C010_CURRENT.md`、`paper-workbench/claims.md`（`C-066`）及 `article/thesis_draft.md`（新增 4.14 节并同步第五章）。第一阶段 5 个里程碑达成，已主动取消定时任务 `task-222`，封存 52 段独立测试集保持原管控未触碰。

## 第二阶段：无人工介入自动化去抖评审与 2× Nyquist 对齐闭环（2026-11-27）

响应用户“短期内无需人工看动画、自动评估抖动并推进”的要求，构建多维物理/频谱自动化去抖评审器 [auto_jitter_judge.py](../../tools/auto_jitter_judge.py)（8 项硬门禁：3D FK 世界坐标腕部 jerk 与 `>GT P95` 尖峰率、3 帧反向震颤率、`0–2 / 2–4 / 4–7.5 Hz` 手臂与 3D 腕部速度功率谱比、缝内 jerk 比、幅度、上半脸平滑度、嘴/颌 MSE 与多种子多样性，并自动渲染 4 联诊断图供直接视觉核验），连续推进 5 个无人值守轮次：

- **Phase II-0（自动化抖动与频谱基线评审，[judge_report.json](../../logs/c010_auto_jitter_judge_baseline/judge_report.json)）**：
  - 精准量化了肉眼可见抖动来源：`FM_E9` 仅过 **1/8 门禁**（综合分 `82.30`，越低越好）：`4–7.5 Hz` 高频抖动 PSD 达 **`1.70× GT`**（3D 腕部高达 **`18.14× GT`**）、反转震颤 **`2.86× GT`**、3D 腕部尖峰率 **`49.7%`**（近一半帧剧烈抖动）、上半脸 jerk `1.81×`；`Official` 过 **4/8 门禁**（`59.65`）：30 帧窗口拼接处出现高达 `116,000 cm/s³` 的腕部尖峰（`Seam/Intra = 1.98`、`WSpk = 10.8%`、腕部高频 PSD `14.51×`）。
  - `LFM_v1_b4`（**8/8 门禁**，综合分 **`54.29`**）与 `LFM_v2_b4`（**8/8 门禁**，`55.47`）将 `4–7.5 Hz` 抖动压至 `0.33× / 0.26×`、反转震颤压至 `0.49× / 0.55×`、腕部尖峰率压至 `3.0% / 3.5%`、缝内比压至 `1.02 / 0.97`；同时暴露出 4× 下采样模型 `2–4 Hz` 干脆发力段偏低（`0.46–0.62×`）的根本信号学原因——15 FPS 下 4× 下采样潜变量的 Nyquist 截止频率仅 `1.875 Hz`。
- **Phase II-1（`beat_latent_fm_v2_1`，冷启动自由帧掩码修复 + `ema_decay=0.995` + 防 Ep1 误选）**：
  - [judge_report.json](../../logs/c010_auto_jitter_judge_r2_1/judge_report.json) 显示 `LFM_v2.1_b4` 稳定过 **8/8 门禁**（`Amp 24.20°`、`Seam/Intra 0.96`、`UF_J 1.02×`、`WSpk 3.5%`、`Score 55.66`），并通过 `b0 → b2 → b4`（`Seam/Int: 2.56 → 1.28 → 0.96`、`WSpk: 14.4% → 6.3% → 3.5%`）进一步证实严格因果 4 帧前视融合的必要性；同时证明仅靠 4× VAE 与重权重解码损失无法将 `2–4 Hz` 推高（仍 `0.48×`）。
- **Phase II-2（`beat_temporal_vae_v3_ds2`：2× 下采样 `3.75 Hz` Nyquist 甜点 FK-VAE，45 ep）**：
  - 在 15 FPS 下采用 `ges_downsample=2`（潜变量速率 `7.5 Hz` → **Nyquist = `3.75 Hz`**，精确落在 `2–4 Hz` 干脆发力与 `4–7.5 Hz` 高频抖动的分界线），[vae_eval_report.json](../../checkpoints/beat/beat_temporal_vae_v3_ds2/vae_eval_report.json) 全面验证该理论：
    - 34 帧滑动窗干净重建：`PCK 100.00%`、手臂 RMS 从 VAE v2 的 `3.94°` 减半至 **`1.75°`**、手指 RMS `2.13°`、发力峰速保留率跃升至 **`89.0%`**、手臂幅度 `29.04 / 29.47°`、嘴/颌 MSE `0.000043`。
    - 潜空间噪声压力测试：`20%` 潜噪下 `arm_jerk = 0.90× GT`（`arm 3.33°`）；即使在 **`30%` 极端高斯白噪**下，解码手臂 jerk 仍严格锁定在 **`0.97× GT`**（手指 `0.98× GT`，`arm 4.58°`），无高频抖动放大。
- **Phase II-3 / II-3b（`17 ↔ 17` 严格 1:1 时序对齐的 2× Latent FM：`beat_latent_fm_v3_ds2` 与 `beat_latent_fm_v3_clean`）**：
  - `beat_latent_fm_v3_ds2`（含 `specaug=0.20`，75 ep）在**零后处理 `blend0`** 下即将拼接缝手臂 jerk 压至 **`0.97× GT`**（优于所有 4× 模型的 `1.24–1.27×` 与 Official `1.22×`），彻底修复冷启动（`first30 = 37.11°`），`blend4` 缝内比降至 `0.93`；但 `specaug=0.20` 略微压低了 `cfg=1.0` 幅度（`22.31°`）与口型（`0.004433`）。
  - 去除 SpecAugment 后的 **`beat_latent_fm_v3_clean`**（60 ep，干净正则 `dropout=0.05, wd=1e-4`）成为 2× 干脆姿态帕累托最优（[phase2_all judge_report.json](../../logs/c010_auto_jitter_judge_phase2_all/judge_report.json)）：
    - `LFM_v3c_b4 (cfg=1.0)`：全序列手臂 RMS 创全场最低 **`36.57°`**（`later150 36.44°`，较 E9 降 `3.53°`），3D 世界坐标腕部位置误差 **`25.95 cm`**（**超越 Official `26.52 cm` 与 E9 `30.24 cm`**），3D 腕部尖峰率全场最低 **`2.6%`**，手臂 `2–4 Hz` PSD 升至 `0.64×`，上半脸 jerk `0.97×`；唯一不足为 `cfg=1.0` 幅度偏保守（`21.45°`）。
    - **`LFM_v3c_c135 (cfg=1.35, b4)`**：全序列手臂 RMS **`36.79°`**（`later150 36.72°`）、幅度回升至 **`22.90°`**（距 `23.0°` 门禁仅差 `0.10°`）、手臂 `0–2 / 2–4 / 4–7.5 Hz` PSD 达 **`0.75 / 0.66 / 0.60`**（`2–4 Hz` 干脆发力全场最高，较 Official `0.43×` 提升 `+53%`）、3D 腕部 PSD **`1.37 / 0.95 / 0.85`**、3D 腕部 jerk **`0.95× GT`**（极接近真人自然发力）、尖峰率 **`3.9%`**、缝内比全场最佳 **`0.93`**、嘴/颌 MSE **`0.003969`**、上半脸 jerk **`1.02×`**、综合分 **`54.87`**。
- **Phase II-4（BVH 导出与 3D 骨架/腕部轨迹直接视觉验证）**：
  - 导出 `Scott 93 / Lawrence 94 / Lawrence 90`（种子 `144123`）共 12 份 15 FPS 规范化对比 BVH 至 `bvh_output/latent_fm_phase2_best/`。
  - 渲染并视觉核验了 [Scott_93_wrist_trajectory_zoom.png](../../logs/c010_phase2_visual_verify/Scott_93_wrist_trajectory_zoom.png)、[Lawrence_94_wrist_trajectory_zoom.png](../../logs/c010_phase2_visual_verify/Lawrence_94_wrist_trajectory_zoom.png) 与 [Scott_93_skeleton_filmstrip.png](../../logs/c010_phase2_visual_verify/Scott_93_skeleton_filmstrip.png)、[Lawrence_94_skeleton_filmstrip.png](../../logs/c010_phase2_visual_verify/Lawrence_94_skeleton_filmstrip.png)：清晰可见 `Official` 在 30 帧拼接缝出现高达 `205 cm/s` 的瞬移尖峰、`FM_E9` 全程锯齿状高频微颤，而 `LFM_v3c_c135` 呈现跨接缝平滑自然的人体弧线与合理舒展的 3D 上半身骨架姿态，无解剖畸变或穿模。
- **Phase II-5（文档/论文同步与定时任务收束，2026-11-27 12:12）**：已同步全部 Phase-II 结果至 `C010_CURRENT.md`、`claims.md`、`article/thesis_draft.md` 并主动终止周期定时任务 `task-378`。封存 52 段独立测试集全程零触碰。

## 第三阶段：差距归因与逐帧音频/表情 AdaLN-Zero 架构升级（2026-11-27）

在保持封存 52 段独立测试集零触碰的前提下，针对第二阶段遗留的“为何 Official PCK 仍高于 LFM”及“如何同时突破 `2–4 Hz` 干脆度与全序列姿态精度”开展第三阶段研究：

- **Phase III-0（逐部位/逐录制分解与 `LFM_v3c` CFG 扫测）**：
  - 逐部位分解揭示：`Official` 的 `PCK 86.00%` 大量源于**手指大幅冻结**（`FinAmp = 7.38°` 仅为真人 `15.67°` 的 47%），而 `LFM_v3c` 保留了逼真活跃的手指动作（`10.93°`）；在躯干（`LFM_v2 9.83°` 胜 Official `10.68°`）、`law94` 手臂（`37.0°` 胜 Official `37.4°`）与 3D 腕部位置误差（`25.95 cm` 胜 Official `26.52 cm`）上，潜空间流匹配已追平或反超 Official。
  - 零重训 CFG 扫测确认 **`LFM_v3c_c155`（2× 对齐 VAE v3, `cfg=1.55`, 20 NFE）满分通过全部 8/8 门禁**：综合分 **`54.65`**、全序列手臂 **`37.01°`（后 150 帧 `36.99°`）**、幅度 **`23.30°`**、`0–2 / 2–4 / 4–7.5 Hz` PSD **`0.81 / 0.70 / 0.67`**（`2–4 Hz` 发力较 Official 提升 `+63%`）、3D 腕尖峰率 **`4.3%`**、缝内比全场最佳 **`0.92`**、嘴/颌 MSE **`0.003854`**、上半脸 jerk `1.06×`。
- **Phase III-1 & III-2（Per-Token Audio+Expression AdaLN-Zero 与 `beat_latent_fm_v4_ds2`）**：
  - 在 [latent_flow_matching.py](../../models/latent_flow_matching.py) 新增 `per_token_cond` 开关，将逐帧对齐的 Mel/HuBERT 韵律特征与有向表情特征直接注入全部 Conformer-DiT 块的 AdaLN-Zero 调制门控。
  - 在 2× FK-VAE v3 上训练 `beat_latent_fm_v4_ds2`（75 ep，最优 EMA 位于 Ep 15）：全序列 `PCK` 跃升至全系历史新高 **`82.83%`**（后 150 帧 **`83.09%`**、手指误差首次跌破 `20°` 至 **`19.55°`**）；`LFM_v4d2_c135` 取得综合分 `54.81`、`2–4 Hz` 发力 `0.74×`、缝内比历史最佳 **`0.87`**；同时揭示了机制权衡——在 2× 流上逐帧高频音频调制穿透至腕部使 `wrist_psd_high = 1.24×` 略超 `1.05×` 门禁。
- **Phase III-3（`beat_latent_fm_v4_ds4`：4× 流形 + Per-Token Audio+Expression AdaLN-Zero，60 ep）**：
  - [phase3_all judge_report.json](../../logs/c010_auto_jitter_judge_phase3_all/judge_report.json) 与 [jitter_diagnostic_sheet.png](../../logs/c010_auto_jitter_judge_phase3_all/jitter_diagnostic_sheet.png) 显示：
    - `LFM_v4d4_b4 (cfg=1.0)`：全序列手指 RMS 首次跌破 `20°`（**`19.95°`**）、首 30 帧 `PCK 84.62%`、手臂幅度 `24.41°`、反转震颤全系最低 **`0.47×`**、3D 腕部 jerk **`0.98× GT`**、全脸 `0.0925`。
    - **`LFM_v4d4_c135 (cfg=1.35)` 刷新全场历史最优综合分 `53.74`**：`0–2 / 2–4 / 4–7.5 Hz` 手臂速度谱达 **`0.91× / 0.78× / 0.47×`**（低/中频最接近真人 `1.00×`，`2–4 Hz` 较 Official `0.43×` 提升 **`+81%`**，高频抖动仅 E9 的 1/3.6）、幅度全场最高 **`24.87°`**、缝内比 **`1.01`**、全脸 RMSE **`0.0918`**（后 150 帧 **`0.0901`**，较 Official `0.0978` 降 `7.9%`）、嘴/颌 MSE **`0.004119`**、上半脸 `0.90×`；仅 `wrist_psd_high = 1.41×` 略超严格 `1.05×` 腕部高频门禁（7/8 门禁），揭示了全局 AdaLN（8/8 满门禁、99 FPS）与逐帧 AdaLN（最高表现力与最低综合分 `53.74`）的清晰帕累托前沿。
- **Phase III-4（BVH 导出、3D 视觉验证与文档同步，2026-11-27 21:06）**：
  - 导出 `LFM_v3c_c155` 与 `LFM_v4d4_c135` 共 24 份 15 FPS 规范化对比 BVH 至 `bvh_output/latent_fm_phase3_best/{v3c_c155, v4d4_c135}/`，并完成 `Scott 93` 3D 腕部局部放大轨迹与骨架序列图视觉复核（[v3c_c155 轨迹](../../logs/c010_phase3_visual_verify/v3c_c155/Scott_93_wrist_trajectory_zoom.png) · [v4d4_c135 轨迹](../../logs/c010_phase3_visual_verify/v4d4_c135/Scott_93_wrist_trajectory_zoom.png)），确认零锯齿微颤、零接缝瞬移、骨架姿态自然舒展。全部结果已同步至 `C010_CURRENT.md`、`claims.md` 与 `article/thesis_draft.md`。
- **Phase III-5（封板前两项收尾验证：`LFM_v5_ds2_smooth` 帕累托核验 + 60 秒 87 暖窗超长滚动压测，2026-11-28）**：
  - **`LFM_v5_ds2_smooth`（`2× FK-VAE` + 零相位 `[1,4,6,4,1]/16` 频带受限手势 AdaLN，60 ep，[judge_report.json](../../logs/c010_v5_ds2_smooth_openval/judge_report.json)）**：成功消除 `v4_ds2` 早停问题（Ep 30 最优，Ep 40 手臂 RMS 达 `35.86°`），`v5_b4_c100` 将腕部高频谱压至 `1.08×` 并创全系最低 3D 腕位误差 `25.83 cm`，`v5_b4_c155` 综合分 `54.40`；但开放验证仍为 `7/8`（或 `6/8`）门禁，未同时超越 `LFM_v3c_c155`（满 `8/8` 门禁）与 `LFM_v4d4_c135`（综合分 `53.74`），确证 `v3c` + `v4d4` 已位于帕累托最优前沿。
  - **60 秒（900 帧、87 个连续自回归暖窗）超长滚动稳定性压测（[long_rollout_60s_report.json](../../logs/c010_long_rollout_60s/long_rollout_60s_report.json) · [long_rollout_60s_drift.png](../../logs/c010_long_rollout_60s/long_rollout_60s_drift.png)）**：在 4 位说话人同稿验证长录音（`0_8_8`，73–102s）× 2 种子上，`FM_E9_rk25` 全程高抖且 12s 后幅度跌至 `65–76% GT`（60s 均值分 `122.96`、腕尖峰 `65.4%`）；三代冻结潜空间模型实现 60 秒零漂移、零僵直、零抖动累积——`LFM_v4d4_c135` 综合分最优 **`44.07`**（`48–60s` 末段 **`38.76`**、幅度 `99.4% GT`、`Arm RMS 29.20°→27.64°`），`LFM_v3c_c155` 手臂 RMS **`30.74°`**（`−0.08°` 零姿态漂移）与嘴 MSE **`0.003752`** 最优，`LFM_v1_b4` 腕尖峰 **`5.01%`** 与全 696 接缝最坏单跳 **`13.2°`** 最低。模型训练至此正式封板。
