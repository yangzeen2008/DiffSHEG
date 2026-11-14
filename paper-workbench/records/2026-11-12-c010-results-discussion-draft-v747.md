# C-010 v747 · Solomon 右臂四组替换的局部角运动代价

2026-11-12。沿用 [v746](2026-11-12-c010-results-discussion-draft-v746.md) 的 val_chain_03000、Solomon、seed 1234、AT 对 I 与两个固定 Spine 背景，60 帧、15 Hz，右侧四组本地旋转来自 AT。核验 [v119](2026-11-10-c010-results-discussion-draft-v119.md) 与 [v120](2026-11-10-c010-results-discussion-draft-v120.md) 的公开逐例 JSON、原 SHA、同源 bundle/metric 与原度量源码。预设假说为右腕世界位置 23 项改善仍伴随至少一项局部幅度误差或角 D1–D3 RMS 大小差退化。

原度量把 RShoulder、RArm、RArm1、RHand 定义为右臂组，左侧为对应四组。局部幅度取组内局部旋转的两两测地距离 RMS。角 D1 由相邻局部旋转的相对主 Log 除以帧周期，D2/D3 继续差分。角差分回执保存预测和 GT 各自的均方范数。所有这些量只依赖所属四个本地通道，固定 Spine 背景无影响。右侧四组替换逐项继承 AT 的局部值，左臂逐项继承 I。

**预设退化假说未通过。** 六个十帧分箱和整窗共七项右臂局部幅度绝对误差均下降。整窗从 0.08138 降至 0.06179 rad，[30,40) 从 0.03563 降至 0.03343 rad。两背景下的世界腕部收益保持 v746 的范围，左臂所审计局部值不变。

| 角差分阶次 | 支持 | I 的 RMS 大小差 | 替换后的 RMS 大小差 | 变化 |
|---|---|---:|---:|---:|
| 1 | full | 0.8766 | 0.7897 | -0.0868 |
| 1 | seam | 1.1169 | 1.0842 | -0.0327 |
| 1 | interior | 0.8622 | 0.7716 | -0.0906 |
| 2 | full | 14.2382 | 12.6837 | -1.5544 |
| 2 | seam | 13.6877 | 12.8913 | -0.7963 |
| 2 | interior | 14.3980 | 12.7378 | -1.6602 |
| 3 | full | 358.0727 | 321.0730 | -36.9997 |
| 3 | seam | 303.8135 | 289.8153 | -13.9982 |
| 3 | interior | 369.4514 | 328.2011 | -41.2503 |

角差分单位分别为 rad/s、rad/s²、rad/s³。大小差是预测和 GT 各自角差分 RMS 的绝对差。九项都下降。配对向量 RMS 误差可用这两个 RMS 的绝对差与和值给出区间。新旧区间在九项右侧读数均重叠，配对角差分误差方向仍未知。四组聚合也无法分离保留 I 的 RHand 时的三组局部代价。

本轮排除了这批可见局部幅度和差分大小差中的退化。逐帧配对姿态和向量差分、手指世界运动、表情、自然度及协调仍待核验。该反事实限于同一输入及两个背景。原 I/AT 全量负结果、v126 物理 STOP、v5 的全部已测代价与原 neural 最终 RNG/flags 未知保留。未生成动作。

## 执行与唯一下一步

本机单逻辑 CPU 一次，原生退出 0。分析进程 0.360 秒，完整运行 0.391 秒，准备 0.013 秒，峰值工作集 20,221,952 字节，传输 0 秒、0 字节。只读开放指标及冻结源码，没有执行 FK、训练、模型、远端调用或读取动作、标签及封存载荷。

唯一下一步 C010_FM_FK_SOLOMON_RIGHT_ONLY_PAIRED_POSE_COST_READBACK。从 [原完整数值对照报告](2026-11-08-c010-antithetic-full-panel-final-result.md) 已公开的成本分片，仅核对同一 Solomon、seed 1234、AT/I 的右臂 component_mse 姿态及角 D1–D3 配对项。先核对原维度、局部组与分片 SHA。若这些项目齐全，直接补上四组替换的配对代价，检验是否存在被 RMS 大小差掩盖的姿态或角时序退化。继续保留三组版的逐关节缺项。无需读任何动作或封存输出。

[冻结计划](../../logs/c010_FM_FK_solomon_right_only_local_angular_cost_audit_LOCAL_20261112_once_v1/plan.json) · [完整局部读数与区间](../../logs/c010_FM_FK_solomon_right_only_local_angular_cost_audit_LOCAL_20261112_once_v1/completion.json) · [复核证书](../../logs/c010_FM_FK_solomon_right_only_local_angular_cost_audit_LOCAL_JSON_20261112_v1/operator_certificate.json)
