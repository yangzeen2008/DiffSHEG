# 官方 DiffSHEG 与 FM E9 同口径滚动评价结果

2026-11-14。本机完成预先冻结的四段录制和两个种子。官方 `fgd_best.tar`（epoch 999，FOPPAS）与 FM `ckpt_e009.tar`（E9，RK4/50）均生成八条 180 帧序列。两方在相同源时间轴 `[100,280)` 和 15 FPS 上评分，共 720 个唯一参考帧，每帧重复两个种子。全流程 488.078 秒，训练更新为 0。 [冻结设计与来源](2026-11-14-official-e9-rolling-evaluation-preparation.md) · [完成回执](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01/completion.json)

## 全段结果

| 指标 | 官方 DiffSHEG | FM E9 |
|---|---:|---:|
| 全关节 SO(3) PCK（<0.5 rad） | 85.96% | 80.98% |
| 全关节 SO(3) MSE（rad²） | 0.129096 | 0.192944 |
| 手臂姿态 RMS（°） | 34.616 | 40.096 |
| 手指姿态 RMS（°） | 16.661 | 21.376 |
| 手臂段内 jerk，匹配 GT 的 RMS 误差（°/s³） | 26,322.62 | 22,544.32 |
| 手臂接缝 jerk，匹配 GT 的 RMS 误差（°/s³） | 19,653.48 | 30,245.48 |
| 手臂幅度 RMS / GT | 0.8583 | 0.6931 |
| 嘴／颌原系数 MSE | 0.001532 | 0.007118 |
| 全脸原系数 RMSE | 0.064600 | 0.115154 |
| 同条件两种子姿态距离 RMS（°） | 13.316 | 20.311 |

手臂段内预测 jerk RMS 为 21,908.82／17,263.67 °/s³（官方／E9），对应 GT 为 14,759.00 °/s³。接缝处分别为 10,605.89／25,089.78 °/s³，GT 为 16,749.08 °/s³。两方在接缝上分别低估和高估动态强度。幅度采用固定 30 帧块内相对首帧的角位移，GT RMS 为 29.468°。两种子距离描述随机响应的大小，保真和多样性需要结合解释。 [完整评分](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01/metrics.json) · [独立复算](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01/independent_metric_audit.json)

官方在四段录制上的手臂姿态、嘴／颌误差和接缝 jerk 匹配误差均较低。全段段内 jerk 误差在 Scott 93 和 Lawrence 90 上由 E9 取得较低值，其余两段由官方取得较低值。Lawrence 90 的官方段内误差为 39,958.95 °/s³，E9 为 25,216.08 °/s³。汇总首 30 帧时，官方段内误差为 46,038.07 °/s³，E9 为 25,351.35 °/s³。后 150 帧的汇总方向反转，分别为 18,056.42 和 21,764.07 °/s³。 [逐片差值与分段评分](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01/metrics.json)

## 运行与复核

官方与 E9 的窗口数组分别为 `[2,4,6,34,192]` 和 `[2,4,16,34,192]`，均为有限 float32。两方同设备首窗重放逐值相等，前后权重文件和编码器状态匹配，E9 后窗 20 帧历史逐值来自前窗。独立复算重新按每个物理帧索引拼接输出，并用 SciPy 相对旋转计算各段各种子、合并种子和全段的姿态、幅度、jerk 及表情误差，逐项核对评分和源片配对差值。原协议、输入、评分和两方生成数组 SHA-256 均通过核对。 [官方回执](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01/official_report.json) · [E9 回执](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01/e9_report.json) · [独立复算回执](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01/independent_metric_audit.json)

同一 RTX 4070 SUPER、PyTorch 2.1.0+cu121、批大小 4 下，官方和 E9 的同步采样累计分别为 22.930 秒和 408.415 秒，均排除额外首窗重放。带重放的批级根调用总数为 345 和 6,600。计时对应固定面板已备好音频条件后的生成过程，两个原生系统的推进步长与求解预算不同。端到端速度、实时性、FGD 及感知质量留待专门实验。官方训练片归属和双方训练预算未匹配，本面板结论限定为这两份检查点及其原生采样器。 [第四章表4-1](../../article/thesis_draft.md#43-主比较与表示消融)
