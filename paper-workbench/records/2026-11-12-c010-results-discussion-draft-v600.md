# C-010 v600 · 段内腕 jerk 降低是否总伴随整窗距离比下降

更新于 2026-11-12。**AT／I 的 20 个匹配腕部配对中，有 8 个段内世界腕 jerk RMS 下降而整窗最大距离/RMS 比上升，预设假说成立。** 其中原最大距离上升 2 个、下降 6 个。比值上升和最大距离增加是两个不同观察。

按比较、录制、种子和手侧，精确联结 v120 的 60 个段内世界腕三阶差分标量与 v599 的 60 个整窗距离比。段内 jerk 使用 48 个不跨提交接缝的模板，整窗距离比使用 60 帧的 1770 个唯一无序帧对。两项支持不同，单位分别为 m/s³ 和无量纲。jerk 方向按 v120 发布的平方变化及数值分辨界，距离比方向沿用 v599 的外扩交叉乘积。原世界腕 jerk 对真值绝对误差的 120 个比较端点与 v5 逐值复核，另保留 v599 的两种幅度误差方向。[段内世界腕 jerk](2026-11-10-c010-results-discussion-draft-v120.md) · [整窗距离比](2026-11-12-c010-results-discussion-draft-v599.md)

| 比较 | 腕部配对 | jerk 降、比值降 | jerk 降、比值升 | jerk 升、比值降 | jerk 升、比值升 | 其余或未定 |
|---|---:|---:|---:|---:|---:|---:|
| I / E9 | 20 | 11 | 8 | 1 | 0 | 0 |
| AT / E9 | 20 | 12 | 8 | 0 | 0 | 0 |
| AT / I | 20 | 9 | 8 | 1 | 2 | 0 |

| AT／I 录制 | 种子 | 手侧 | 原 jerk RMS | 最大距离/RMS | 原最大距离方向 | 原 jerk / 距离 RMS / 最大距离误差方向 |
|---|---:|---|---:|---:|---|---|
| val_chain_00000 | 4321 | LeftHand | 39.82052 → 39.47853 | 3.239481 → 3.334403 | up | down / down / up |
| val_chain_01000 | 4321 | RightHand | 66.95594 → 64.68817 | 2.442954 → 2.463337 | down | down / up / up |
| val_chain_02000 | 1234 | LeftHand | 106.6616 → 105.7843 | 2.481542 → 2.531074 | down | down / up / up |
| val_chain_02000 | 1234 | RightHand | 192.3703 → 188.3867 | 2.188276 → 2.230804 | down | down / down / down |
| val_chain_03000 | 1234 | LeftHand | 93.2462 → 89.29377 | 2.278667 → 2.31368 | down | down / up / up |
| val_chain_04000 | 1234 | RightHand | 132.3615 → 132.1714 | 1.808698 → 1.852719 | down | down / down / down |
| val_chain_04000 | 4321 | LeftHand | 79.59554 → 76.80018 | 2.074154 → 2.205152 | up | down / up / down |
| val_chain_04000 | 4321 | RightHand | 94.13691 → 92.97483 | 1.920848 → 1.947008 | down | down / down / down |

本轮排除了“段内世界腕 jerk 下降必伴随整窗距离分布相对峰值收缩”这一有限面板的普遍描述。v121 检验的是两项对真值误差及欠幅方向，本轮直接比较预测 jerk 与无量纲距离比。没有对 jerk 施加独立干预，无法判断它如何改变整窗形状或训练因果机制。讨论 v5 的全部收益、退化和三个 REGRESSION_STOP 保留，原 neural 最终 RNG/flags、自然度、双腕及语音协调仍维持既有未知。无封存读取、Gram 解码、FK、原评分、训练、数据传输或研究主机调用。[原幅度与 jerk 误差比较](2026-11-10-c010-results-discussion-draft-v121.md)

唯一下一步为 C010_IAT_FULL_WRIST_SCALE_NORMALIZED_JERK。在同一 60 帧范围内，将整窗世界腕 jerk 按实际距离 RMS 归一，检验原 jerk 的下降是否仍然保留。

[60 个同键配对](../../logs/c010_IAT_wrist_jerk_shape_concentration_screen_JSON_20261112_v1/wrist_jerk_shape_concentration_screen.csv) · [原值、统计与来源 SHA](../../logs/c010_IAT_wrist_jerk_shape_concentration_screen_JSON_20261112_v1/iat_wrist_jerk_shape_concentration_screen.json) · [唯一下一步](../../logs/c010_IAT_wrist_jerk_shape_concentration_screen_JSON_20261112_v1/next_single_unit.json)
