# C-010 v604 · 哪种跨缝差分改变腕部 jerk／速度方向

2026-11-12。**AT／I 的 5 个既有 J/V 翻转中，5 个可通过只移除一种导数的跨缝差分重现。** 其中仅去除 jerk 跨缝模板即可重现 5 个，仅去除速度跨缝模板即可重现 0 个，任一单独改动均可重现 0 个。预设假说判定为 SUPPORTED。[v603](2026-11-12-c010-results-discussion-draft-v603.md)

使用 v603 绑定的同一 60 个配对。J 的 57 个整窗模板含 9 个跨缝，V 的 59 个含 3 个跨缝。分别比较两者均含跨缝、仅 J 移除跨缝、仅 V 移除跨缝、两者均移除跨缝。每个配置均用同样的端点外扩及有理交叉乘积判向。两个原配置的比值、交叉乘积区间和方向逐项相同。混合配置用于检查哪种模板选择足以改变统计方向。

| 比较 | 既有翻转数 | 仅 jerk 可重现 | 仅速度可重现 | 任一可重现 | 单独均不可重现 | 未定 |
|---|---:|---:|---:|---:|---:|---:|
| I／E9 | 0 | 0 | 0 | 0 | 0 | 0 |
| AT／E9 | 0 | 0 | 0 | 0 | 0 | 0 |
| AT／I | 5 | 5 | 0 | 0 | 0 | 0 |

| AT／I 录制 | 种子 | 手侧 | 均含跨缝 | 仅 J 去跨缝 | 仅 V 去跨缝 | 均去跨缝 | 判定 | 段内 jerk／速度／整窗距离 RMS 原 GT 误差方向 |
|---|---:|---|---|---|---|---|---|---|
| val_chain_01000 | 1234 | RightHand | down | up | down | up | 仅 jerk 可重现 | down／down／down |
| val_chain_02000 | 1234 | RightHand | down | up | down | up | 仅 jerk 可重现 | down／down／down |
| val_chain_03000 | 4321 | RightHand | up | down | up | down | 仅 jerk 可重现 | down／down／up |
| val_chain_04000 | 1234 | LeftHand | up | down | up | down | 仅 jerk 可重现 | up／down／down |
| val_chain_04000 | 4321 | LeftHand | up | down | up | down | 仅 jerk 可重现 | down／up／up |

逐例保留 v603 的 480 个整窗、段内速度和 jerk 原 GT 误差端点，以及整窗距离 RMS 原误差方向。完整 8670 成本源经 SHA 核验，I／E9、AT／E9、AT／I 的退化数依次为 1115、1039、1268。三个 REGRESSION_STOP 仍适用。结果识别的是改动哪一组测量模板可重现指标翻转。它不能识别哪一组模型因素造成抖动，也未测量自然度、协调或更新原 neural 最终 RNG/flags。研究主机调用、训练、传输和新增动作质量观测均为零。[讨论 v5](2026-11-08-c010-results-discussion-draft-v5.md)

唯一下一步核验段内 J/V 到真值比值的绝对误差。检验该误差降低时，段内 jerk、速度或同腕整窗距离 RMS 的原 GT 误差是否仍有退化。用已发布端点和代价，保留两种范围。

[全部配对](../../logs/c010_IAT_wrist_jerk_per_speed_stencil_factorial_JSON_20261112_v1/wrist_jerk_per_speed_stencil_factorial.csv) · [输入绑定与结果](../../logs/c010_IAT_wrist_jerk_per_speed_stencil_factorial_JSON_20261112_v1/evidence.json)
