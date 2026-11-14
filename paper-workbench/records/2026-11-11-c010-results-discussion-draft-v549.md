# C-010 v549 · 微小腕部速度扰动可制造额外节拍

更新于 2026-11-12。**固定端点与总行程，仅在一条右腕旋转通道注入最大 0.001°/帧的速度扰动，严格极小值从 2 个增至 8 个。作者代码的单向 BeatAlign 仍为 1，一对一事件 F1 从 1 降至 2/5。**

作者代码取相邻旋转通道的差分并求三维范数，对右腕速度序列按严格小于左右各两个采样点的规则找极小值。测试配置的 order=2，依赖声明固定 SciPy 1.6.3。本轮只在固定的 60 帧支撑上计算该规则，时间沿作者口径使用速度索引除以 15。 [作者右腕提取](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/utils/metric.py#L88-L100) · [测试初始化](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/test.py#L70-L76) · [SciPy 1.6.3 极值谓词](https://github.com/scipy/scipy/blob/v1.6.3/scipy/signal/_peak_finding.py#L22-L82)

基线含 59 个正的角度增量。索引 10 和 40 为 1/2°/帧，其余为 1°/帧。扰动在 18:36 内叠加六组 (−ε, ε/2, ε/2)，ε=1/1000°/帧。两条轨迹端点均为 0°、58°，总行程均为 58°。最大角度差为 0.001°，全窗姿态编辑 RMS 为 0.00035355°。一轴成对距离 RMS 的改变量上界为 0.00050422°。解析三阶差分编辑 RMS 为 3.935385°/s³，仅量化此通道的改动。

| 条件 | 原始速度极小值索引 | 单向分数 | 一对一 F1 | 加入深度门后 |
|---|---|---:|---:|---|
| 基线 | [10, 40] | 1 | 1 | [10, 40] |
| 扰动 | [10, 18, 21, 24, 27, 30, 33, 40] | 1 | 2/5 | [10, 40] |

固定音频事件在索引 10、40。两个查询都仍有零距离动作匹配，额外六个腕部极小值不会降低原分数。以 1/15 秒为容差的一对一计数保留两个匹配，并把六个额外动作事件计入分母。局部深度取左右各两点最大值中较小者减去当前值。新增峰深为 0.001–0.0015°/帧，原两峰均为 0.5°/帧，预设 0.1°/帧门在本例可区分两者。该固定深度门依赖输入单位和速度尺度。 [作者单向评分](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/utils/metric.py#L143-L175)

本轮减少了一个具体不确定性。极小值检测可以把任意小的该类扰动计成额外节拍，而存档单向聚合会漏掉这些事件。合成角度和时间不能代表真实 I/AT 的 FK 腕点、幅度修复、自然度或语音协调。讨论 v5 的所有收益、退化与三条 REGRESSION_STOP 保留，历史 producer 认证和原 neural 最终 RNG/flags 仍按既有边界记录。未读取真实轨迹、音频或语料，未执行评分器、模型或训练，研究主机和研究数据传输均为零。

唯一下一步为 C010_IAT_BEAT_DEPTH_GAIN_AND_OFFSET_CONTROL。检验固定绝对深度门在低幅度时是否漏掉原事件，并用相对深度门测试对缩放及速度基线偏移的敏感性。

[10 个事件判定](../../logs/c010_IAT_beat_wrist_minima_microjitter_control_JSON_20261111_v1/beat_wrist_minima_microjitter_controls.csv) · [解析轨迹构造与源码](../../logs/c010_IAT_beat_wrist_minima_microjitter_control_JSON_20261111_v1/iat_beat_wrist_minima_microjitter_control.json) · [唯一下一步](../../logs/c010_IAT_beat_wrist_minima_microjitter_control_JSON_20261111_v1/next_single_unit.json)
