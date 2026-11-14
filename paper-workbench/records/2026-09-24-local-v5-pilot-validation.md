# R-2026-09-24-001：本地 v5-A 五轮训练与纯输出验证

## 当前状态

五轮试训、100 窗口纯输出/配对真实前缀推理及统计均已完成。**v5-A 有局部改善但没有通过更长训练准入**：总体 jerk/小臂峰值/表情总误差改善，动作保真度未明显改善，幅度过冲增加，Solomon 样本的段内抖动与嘴部误差出现退化。不启动 20/500 epochs，不冻结默认值。两段 GT/v4/v5 视频已生成并核验媒体完整性，主观自然度待用户观看。

- [检查点审计](../../bvh_output/root_motion_validation/principal_v5_temporalA/checkpoint_audit.json)
- [指标收集状态](../../bvh_output/root_motion_validation/principal_v5_temporalA/analysis_collector_status.json)
- [自回归推理日志](../../logs/local_v5_validate_v5A_e4_sequential_20260924.log)
- [训练日志](../../logs/local_v5_run.log)

## 训练核验

实验 `beat_FM_aa_principal_v5_temporalA_local_pilot_v1`，本地 RTX 4070 SUPER，2026-09-24 21:12:05 开始，21:24:45 流程正常完成，约 12 分 40 秒。从新初始化开始，未从 v4 或 smoke 恢复。完整训练集 38,468 窗口，微批次 128、累积 2，有效 batch 256；五轮共 1505 微批次，**755 次 Adam 更新**。v5-A 同时放大手势/表情时序损失组，不改变已确认的学习率、有效批量和五轮预算。

`latest`、`mse_best`、`pck_best`、`ckpt_e004` 均为 epoch 4（零起始），所有模型/优化器数值有限，统计/缓存 ID、前缀和无后处理配置通过，Adam state 的 step 均为 755。四份 checkpoint 的模型权重 SHA 完全相同；文件 SHA 因序列化名称/元数据不同而不同。

- 精确评估文件：`ckpt_e004.tar`
- 文件 SHA-256：`7b10c93c4e6adb6b23324ad1a04306748db813e8dd392c724fb8b5842666a139`
- 模型权重摘要：`1eb2c641b90fecb8096480b6de1adaa22917689a6bd8fa282f21bba06953d40d`
- 训练代码指纹：`9cd16bb385e69d26db4c800ad66341318741c4388e51b2e5bed873b53a3c4cfb`

最后训练内验证 MSE=0.0386485、PCK=0.969357；64 个无前缀首窗验证 MSE=0.104657、PCK=0.890674。这些是训练内验证口径，**不能当作连续自回归的旋转 PCK、表情 MSE 或自然度**。

## 有界验证协议

- 相同五条连续范围 `0:20,1000:20,2000:20,3000:20,4000:20`，共 100 窗口。
- 固定 seed 1234、RK4 50 步、20 帧前缀 + 10 提交 + 4 不提交前视。
- 输出三组：GT、预测历史自回归、GT 双模态前缀诊断。诊断首窗必须与自回归首窗随机配对。
- 关闭 release blend、角速度限制及平滑，不把真实前缀诊断当部署效果。
- 以同为五轮的已保存 v4 输出为对照，重新在相同物理帧上计算 SO(3) 旋转误差、PCK、速度/加速度/jerk、幅度、快速转动和表情误差。
- 当前 v4/v5 都为 20 帧前缀，共同比较区间是每条 `[20,220)`，共 1000 帧；与旧三模型报告 `[24,220)` 的 980 帧不同，不直接混用旧表数字。
- 一次训练种子、100 个预选窗口、两次运行平台不同，仍不能替代全验证集/多种子和人眼视频评审。

## 输入核对与收集边界

Euler mean/std 哈希与旧 v4 完全一致；GT 音频逐窗相同、表情最大差 0。GT 归一化欧拉分量最大差约 3.55e-6，但物理旋转最大差仅 0.000152588°，与历史 v4 比较时同量级，低于既有 0.001° 容差。

初版已启动的协调程序用了过严的逐分量 `atol=1e-6` 判断，预计在三个推理作业成功结束后会因 `gesture` 断言停止分析。没有中断或重启健康推理；分析代码已改为沿用历史物理旋转判据，并启动一次性收集器（最长等待 2400 秒）。收集器仅接收这个明确的分析层错误，要求三个作业均有 100 份完整输出、checkpoint/训练指纹未变，再执行统计；任何其他错误仍停下。原失败收据保留，后续完成收据注明替代关系，不覆盖推理数据或放宽表情/音频匹配要求。

相关入口：[有界验证](../../assets/validate_local_v5_pilot.py)、[一次性统计收集](../../assets/finish_local_v5_analysis.py)。无服务器操作、无训练恢复、无长训练启动。

## 22:02 验证完成：同口径结果

两个预测组各 100 窗口，音频与 GT 对齐，五条首窗的手势/表情纯输出与真实前缀诊断最大差均为 0。原 `gesture` 分量断言失败仅发生在分析阶段，已按上述物理旋转契约完成收集；[完成收据](../../bvh_output/root_motion_validation/principal_v5_temporalA/complete.json)明确保留该替代关系。没有重启推理或修改原始输出。

以下全部在每条 `[20,220)`、共 1000 个相同物理帧上重算；不与旧 980 帧表格混用。

| 指标 | v4 E4 | v5-A E4 | 解释 |
|---|---:|---:|---|
| 全关节连续 jerk RMS / GT | 3.888 | 3.149 | 下降约 19%，但仍偏高 |
| 左小臂最大单帧转角 | 47.60° | 30.31° | 下降约 36% |
| 手臂最大单帧转角 | 47.60° | 39.78° | 极值减小 |
| 手臂 >60°/帧比例 | 0 | 0 | 本预选集未检出，不等于普遍安全 |
| 旋转 MSE / rad² | 0.24242 | 0.24838 | 增加约 2.46% |
| 旋转 PCK / 0.5 rad | 77.34% | 77.60% | 基本持平，不是明显保真改善 |
| 动作幅度 / GT | 1.380 | 1.528 | 过冲更大，不是靠动作缩小取得稳定 |
| 表情系数 MSE | 0.024219 | 0.018402 | 下降约 24%，非感知/音唇同步指标 |

来源：[同物理帧统计](../../bvh_output/root_motion_validation/principal_v5_temporalA/common_support.json)、[完整拼接报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/pure_report.json)。

### 不应被平均数掩盖的退化

严格只在每窗生成区 `[20,30)` 内计算三阶差分，手臂段内 jerk / GT 由 **3.895 → 2.926**。五条链中四条下降，但 chain 3（Solomon）从 **3.210 → 4.655，增加约 45%**。chain 0（Wayne）从 **7.812 → 4.026**，虽改善明显仍不理想。两段沿用历史样本，不筛掉退化视频。

表情总 MSE 的改善主要来自非嘴部组 **0.040155 → 0.026589**；嘴/下颌 **0.010054 → 0.011125（增加约 10.65%）**。表情 jerk / GT 为 **1.463 → 1.162**，显著越界率 **3.42% → 2.20%**，未裁剪输出系数。

真实双模态前缀将 v5 旋转 MSE 降至 **0.046184**、PCK 提升至 **96.33%**，但手臂严格段内 jerk 仍为 **2.434×GT**。这表明历史分布差异和单窗生成本身的抖动都仍存在，不能把问题全归于拼接。真实前缀组的拼接接缝不是可部署滚动轨迹，不用于部署自然度排名。

来源：[残留问题统计](../../bvh_output/root_motion_validation/principal_v5_temporalA/residuals.json)、[前缀诊断](../../bvh_output/root_motion_validation/principal_v5_temporalA/prefix_exposure.json)。

## 两段视觉对比

从左到右为 **GT / v4 / v5-A**，无平滑、限速或 release blend。均为 220 源动作帧 / 15 FPS，正常速度 14.67 秒，有原始连续音频；编码 30 FPS 只重复源帧。慢放为 7.0–10.5 秒片段的 4 倍慢放，无音频。根位移和未建模腿部统一固定，仅作上半身手势诊断；这不是表情或完整人体感知视频。

- Wayne：[正常速度](../../bvh_output/root_motion_validation/principal_v5_temporalA/visual/chain_0/comparison_fullspeed.mp4) / [慢放](../../bvh_output/root_motion_validation/principal_v5_temporalA/visual/chain_0/comparison_slow4x.mp4)
- Solomon（退化样本）：[正常速度](../../bvh_output/root_motion_validation/principal_v5_temporalA/visual/chain_3/comparison_fullspeed.mp4) / [慢放](../../bvh_output/root_motion_validation/principal_v5_temporalA/visual/chain_3/comparison_slow4x.mp4)

两段 GT 回写均通过源 BVH 的物理旋转检查，画面标签/关键帧已检查，四个 MP4 完整解码通过。正常版 440 帧、音轨约 14.656 秒；慢放 419 帧约 13.967 秒、无音轨。110 项回归再次通过。静帧及媒体检查不代替用户动态自然度评审。

## 下一步与边界

优先围绕 Solomon 退化段和嘴/下颌误差做固定 checkpoint 的分模态历史介入及逐窗误差定位，将“前缀误差积累”和“真实前缀下仍抖”分别归因。之后设计单变量、同初始化/随机流的有界修复实验；本轮结果不足以支持简单延长训练或一并加大全部时序权重。只读分析/小规模诊断不改模型默认值；新增训练另行明确预算。
