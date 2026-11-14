# R-2026-09-22-003：主值轴角 v4 五轮纯输出准入

## 当前结论

用户实际观看反馈：v4 仅好一点，抖动依然非常严重。视觉质量判定为不合格；“极端翻转减少”不等于自然度或连续性已解决。后续见 [严格段内及训练约束定位](2026-09-22-principal-v4-jitter-diagnosis.md)。

大幅小臂翻转在本次 100 窗口预检中显著减少，但**尚未通过更长训练准入**：动作 PCK 和表情系数保真度退化，动作 jerk 仍高于 GT。保留 v4 的数据/逻辑修复，不回退错误缓存；不自动延长 20/500 epochs。

## 复现条件

- 新模型：`beat_FM_aa_principal_v4_lookahead4_pilot_v1/ckpt_e004.tar`，5 epochs。
- 对照：E-015 的 epoch 4、E-017 的 epoch 4，均为五轮预算；不是拿 500 轮模型与五轮直接排序。
- seed 1234，RK4 50 steps，20 已知 + 10 提交 + 4 不提交前视。
- 关闭 release blend、角速度上限及平滑；每条序列首窗无 GT 前缀，后续窗使用自身预测。
- 固定样本范围：`0:20,1000:20,2000:20,3000:20,4000:20`，五条连续序列。
- 同物理帧比较范围：每段 `[24,220)`，共 980 帧。完整拼接报告另包含每段前 24 帧，数值不可混用。
- 新旧欧拉角导出 mean/std 的 SHA-256 完全一致；训练轴角统计量已改变，不能用旧轴角统计解释新 checkpoint。
- 新旧 GT 音频完全相同；GT 最大旋转差 0.000153°，属于浮点误差。表情 GT 也已核验。

## 同范围结果

| 指标 | 旧 lookahead4 E4 | principal v4 E4 | 判断 |
|---|---:|---:|---|
| 手臂单帧转角 P99 | 133.74° | 22.91° | 明显改善 |
| 手臂/左小臂最大单帧转角 | 179.81° | 47.60° | 明显改善；不代表所有片段均已根治 |
| 手臂 >60°/帧比例 | 3.333% | 0% | 本预检未检出 |
| jerk RMS / GT | 7.648 | 3.875 | 下降，但仍约 GT 的 3.9 倍 |
| 动作幅度 / GT | 1.518 | 1.381 | 仍有幅度过冲 |
| 旋转 MSE（rad²） | 0.26433 | 0.24539 | 略有改善 |
| 旋转 PCK（阈值 0.5 rad） | 82.20% | 77.08% | 下降约 5.12 个百分点 |
| 表情系数 MSE | 0.01145 | 0.02448 | 约增至 2.14 倍 |

旋转 MSE 小幅下降而 PCK 下降并不矛盾：极端错误减少，但更多中等误差可能落在阈值外。动作与 GT 不一致也不自动等于不自然；这里联合使用快速旋转、jerk、幅度、保真度和视频，不以单一 PCK 排名。

完整拼接的表情系数显著越界率（低于 -0.01 或高于 1.01）约 3.34%，输出范围约 -0.171～1.067。本次没有裁剪系数来掩盖问题。系数指标不等价于 FMD/FED、音唇同步或人脸感知质量。

## 视频

均为 220 个源动作帧 / 15 FPS，正常速度约 14.67 秒；导出 30 FPS 仅重复帧，不改变动作或语音时间轴。慢放截取原视频 7.0～10.5 秒，4 倍慢放且无音频。

从左到右：GT / OLD PREFIX24 E4 / OLD LOOKAHEAD E4 / PRINCIPAL V4 E4。
未建模的根位移和腿部统一固定，属于可视化口径，不是模型输出的全身自然运动。

- [Wayne 正常速度](../../bvh_output/root_motion_validation/principal_v4/visual/chain_0/comparison_fullspeed.mp4) / [慢放](../../bvh_output/root_motion_validation/principal_v4/visual/chain_0/comparison_slow4x.mp4)
- [Solomon 正常速度](../../bvh_output/root_motion_validation/principal_v4/visual/chain_3/comparison_fullspeed.mp4) / [慢放](../../bvh_output/root_motion_validation/principal_v4/visual/chain_3/comparison_slow4x.mp4)

两段已核验 GT 回写旋转与原始 BVH 对齐；已检查标签和关键帧，四个 MP4 全部通过完整解码。主观自然度仍待用户观看，不能以静帧检查替代动态盲评。

## 证据文件

- [同物理帧比较](../../bvh_output/root_motion_validation/principal_v4/common_support.json)
- [完整拼接与手势/表情统计](../../bvh_output/root_motion_validation/principal_v4/pure_report.json)
- [新旧输入一致性](../../bvh_output/root_motion_validation/principal_v4/comparison_contract.json)
- [下载清单](../../bvh_output/root_motion_validation/principal_v4/download.json)
- [训练记录](2026-09-22-principal-v4-training.md)

## 执行边界与限制

一次本地 SSH 等待超时没有重启服务器推理；已修正后台启动的 shell 分组，并以只收集已有任务的方式接回。Blender 首段曾将相对渲染输出放到 `C:\bvh_output`，220 张本次生成帧已移回准确的项目产物目录，渲染入口现强制使用绝对路径；没有改动动作数据或其他用户文件。

本轮是多个已确认逻辑修复的综合验证，不把改善全部归因于单一轴角改动。仅一个 seed、100 个预选窗口，不能替代全验证集及多 seed。

## 随机流配对的真实前缀诊断

最初 teacher-prefix 分支复用了训练条件构造函数，即使无条件概率为零也会额外消耗一次随机数，因而只设相同 seed 不足以实现噪声配对。已改为不消耗随机数的真实前缀构造，仅修改诊断分支，未改变训练和正常连续推理，也未重训。

CPU/CUDA 随机状态测试通过；78 项本地回归通过。独立重跑 `principal_v4_e4_teacher_paired_20260922` 后，五条序列首窗的手势/表情最大差均为 **0**。初次未配对运行保留在 `download_unpaired.json` 及其结果路径；以下只使用已配对结果。

每窗只统计新生成的第 `[20,30)` 帧，共 100 窗口/1000 帧；不把复制的真实已知帧计入保真度。该范围与上方 980 个连续共同物理帧不同，不能直接混用数字。

| 指标 | 自身预测前缀 | GT 手势和表情前缀 |
|---|---:|---:|
| 新生成动作旋转 MSE | 0.242420 | 0.053131 |
| 新生成动作 PCK | 77.34% | 95.54% |
| 表情系数 MSE | 0.024219 | 0.008123 |
| 嘴/下颌系数 MSE | 0.010054 | 0.005776 |
| 其余上半脸系数 MSE | 0.040155 | 0.010764 |

真实前缀显著改善保真度，支持把**自身预测前缀分布偏移及累积误差**列为下一优先诊断方向。但同时替换了手势和表情前缀，不能据此确定是哪一分支主导；也不能证明加大训练噪声或多训若干轮必然解决问题。下一步先设计“GT 手势 + 预测表情 / 预测手势 + GT 表情”的配对对照，再决定训练方案。

表情退化更集中在非嘴/下颌部分：旧 lookahead 对照该组 MSE 为 0.015948，新模型为 0.040155。分组是系数名的操作性划分，并非完整面部感知评估。真实前缀诊断在 95 个条件窗口的入口七帧内仍出现 64.48°/帧最大值，亦不是连续性完全通过，更不是可部署修复。

`known_prefix_rms_to_gt` 是导出归一化欧拉角空间的量，不能与训练归一化轴角空间的 prefix noise std=0.02 直接比较。

- [配对首窗检查](../../bvh_output/root_motion_validation/principal_v4/paired_rng_check.json)
- [前缀诊断](../../bvh_output/root_motion_validation/principal_v4/prefix_exposure.json)
- [只计新生成帧的表情分组](../../bvh_output/root_motion_validation/principal_v4/expression_committed.json)

## 本地证据保全

精确用于评估的 [ckpt_e004.tar](../../checkpoints/beat/beat_FM_aa_principal_v4_lookahead4_pilot_v1/model/ckpt_e004.tar) 已完整下载，1,878,148,074 字节；本地/远程 SHA-256 一致：`7a3807f2a2c5ecb996507c91a7eeadbaadf581d2c777445e55ecf2345a716363`。配置、统计绑定、训练/缓存日志、原始推理和视频均保留。见 [模型下载核验](../../bvh_output/root_motion_validation/principal_v4/checkpoint_download.json)。

## 服务器收尾

北京时间 2026-09-22 02:18 再次确认无训练、预处理或 GPU 计算进程；GPU 利用率 0%，显存 1 MiB，数据盘剩余约 248 GiB。`latest` 再次通过 epoch 4/有限值/配置绑定审计，四种 checkpoint 文件均非空；四份推理日志均有完成标记并已下载。

按用户此前“训练完成且无待推进任务时关机防计费”的授权，本轮有界 GPU 工作与证据下载结束后执行关机。第一次固定 `/sbin/shutdown` 路径不存在，未关机；已修复为解析实例实际命令 `/usr/bin/shutdown`，重新核验空闲条件后执行，后续 SSH 不再返回 banner。**没有访问云平台控制台，不能宣称已核实停止计费**。详见 [收尾证据](../../bvh_output/root_motion_validation/principal_v4/server_finalization.json)。

本轮不再启动 GPU 作业。下一步是本地制定两种模态前缀拆分的有界诊断方案，且仍须用户确认后才可进入新的长训练。
