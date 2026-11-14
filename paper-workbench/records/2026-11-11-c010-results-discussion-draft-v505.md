# C-010 v505 · 合成手部轨迹的幅度保持切向检验

更新于 2026-11-12。沿用 v504 的问题与 v495 固定一维合成 AT/GT 轨迹，测试零基帧 3、4 的等量反向扰动。采用原提交接缝支持。段内 `Q=‖D³x‖²/‖D²x‖²`，均为非跨接缝差分。商法则给出沿 `e₃−e₄` 的 Q 导数 +0.008024951/cm，故选反向作为下降方向。原帧等值且 GT 对应帧也等值，七个成对 RMS 幅度误差和整窗位置均方误差的一阶导数均为零。

在两个固定步长上，整窗和首块的成对平方 RMS 增量分别为 `4h²/59`、`4h²/9`，位置 MSE 增量为 `h²/30`。两次都保留了七个最大距离及原接缝二、三阶差分。其它五块的幅度值不变。逐对距离和位置误差复核得到：

| 步长 cm | 段内 Q 变化 | 到 GT 的 Q 误差变化 | 整窗位置 MSE 变化 cm² | 首块 RMS 幅度误差变化 cm |
|---|---:|---:|---:|---:|
| 0.0010 | -8.0246e-06 | +8.0246e-06 | +3.3333e-08 | +1.0618e-08 |
| 0.0005 | -4.0124e-06 | +4.0124e-06 | +8.3333e-09 | +2.6544e-09 |

合成 AT 的初始段内 Q 为 3.095390，低于合成 GT 的 3.101694，所以下降方向让 Q 更偏离参考。该对照只确定在此点一阶目标与约束可分离，也直接显示有限步长的幅度和位置代价。位置 MSE 仅是单手位置代理，真实全身姿态、表情、协调、自然度和 FM 抖动成因仍待独立证据。原 I/AT 三个 REGRESSION_STOP、完整成本和原 neural 最终 RNG/flags 的未知保留，没有新增动作质量测量。

唯一下一步为 `C010_WORLD_WRIST_EXACT_AMPLITUDE_POSE_LOCAL_COMPATIBILITY`，检验同一构造在精确保留幅度时，有限扰动是否必然提高位置误差。

[全部有限步长成本](../../logs/c010_world_wrist_roughness_amplitude_tangent_control_JSON_20261111_v1/synthetic_wrist_tangent_costs.csv) · [解析导数与证据](../../logs/c010_world_wrist_roughness_amplitude_tangent_control_JSON_20261111_v1/world_wrist_roughness_amplitude_tangent_control.json) · [唯一下一步](../../logs/c010_world_wrist_roughness_amplitude_tangent_control_JSON_20261111_v1/next_single_unit.json)
