# C-010 v602 · 整窗腕部 jerk／幅度中的两个变化因子

2026-11-12。**AT／I 有 8/20 个腕部配对的 jerk／速度与速度／幅度反向。** 预设假说判定为 SUPPORTED。v601 的 9 个原 jerk 降、归一 jerk 升配对中，两个因子依次为同升 6 个、先降后升 3 个、先升后降 0 个，其余 0 个。[v601](2026-11-12-c010-results-discussion-draft-v601.md)

用 v120 的完整 60 帧世界腕差分 RMS 和 v599 的同一 60 帧空间距离 RMS。速度 V 使用 59 个一阶模板（3 个跨缝），jerk J 使用 57 个三阶模板（9 个跨缝），空间幅度 R 使用 1770 个唯一无序帧对。统一 R 为米。逐端点精确验证 J/R = (J/V)×(V/R)，两因子单位分别为 s⁻² 与 s⁻¹。候选相对基线的倍数之积也逐项验证。源值在原单位以 10⁻¹⁰×max(1, |原值|) 外扩，先核对正分母下界，再用有理交叉乘积判方向。区间仅表征判向精度。[v120](2026-11-10-c010-results-discussion-draft-v120.md) · [v599](2026-11-12-c010-results-discussion-draft-v599.md)

| 比较 | 两降 | 先降后升 | 先升后降 | 两升 | 未定 | 原速度 GT 误差降／升／平 |
|---|---:|---:|---:|---:|---:|---:|
| I／E9 | 15 | 5 | 0 | 0 | 0 | 7／13／0 |
| AT／E9 | 16 | 4 | 0 | 0 | 0 | 8／12／0 |
| AT／I | 3 | 5 | 3 | 9 | 0 | 13／7／0 |

| AT／I 反向配对 | 种子 | 手侧 | J/V 候选÷基线 | V/R 候选÷基线 | J/R 方向 | 原 jerk／速度／距离 RMS 误差方向 |
|---|---:|---|---:|---:|---|---|
| val_chain_00000 | 1234 | LeftHand | 1.03088 | 0.969491 | down | up／down／up |
| val_chain_00000 | 4321 | LeftHand | 0.952124 | 1.01436 | down | down／up／down |
| val_chain_00000 | 4321 | RightHand | 0.966723 | 1.01662 | down | down／down／up |
| val_chain_01000 | 1234 | LeftHand | 1.00423 | 0.97289 | down | down／up／down |
| val_chain_02000 | 1234 | RightHand | 0.993309 | 1.0117 | up | down／down／down |
| val_chain_02000 | 4321 | LeftHand | 0.985877 | 1.02516 | up | down／up／up |
| val_chain_02000 | 4321 | RightHand | 0.997353 | 1.01805 | up | down／up／up |
| val_chain_04000 | 1234 | LeftHand | 1.00468 | 0.947745 | down | up／down／down |

240 个原速度和 jerk GT 误差端点逐值核验。原完整 8670 成本的 I／E9、AT／E9、AT／I 退化数仍为 1115、1039、1268，三个 REGRESSION_STOP 继续适用。表中的两因子区分了单位速度的 jerk 和单位空间幅度的速度在这批输出中如何共同变化。比值含共用的 V，反向可由该代数结构产生，不能解释为独立机制或干预效果。有限整窗模板无法定位抖动频段或动作时刻。自然度、协调、原 neural 最终 RNG/flags 仍未知。未新增动作质量测量、训练、研究主机调用、传输或预算。[讨论 v5](2026-11-08-c010-results-discussion-draft-v5.md)

唯一下一步是在相同配对上，移除两种导数各自的跨缝模板，检验 v602 的 J/V 方向是否有严格翻转。只复用 v120 已发布的内段一阶和三阶 RMS，保留整窗方向作为对照。

[全部配对](../../logs/c010_IAT_wrist_jerk_scale_speed_decomposition_JSON_20261112_v1/wrist_jerk_scale_speed.csv) · [输入绑定与结果](../../logs/c010_IAT_wrist_jerk_scale_speed_decomposition_JSON_20261112_v1/evidence.json)
