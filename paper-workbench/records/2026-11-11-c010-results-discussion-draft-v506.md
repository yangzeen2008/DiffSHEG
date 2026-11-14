# C-010 v506 · 精确保幅时的局部位置代价

更新于 2026-11-12。延续 v495–v505 的固定合成一维 AT/GT 手部轨迹。仅允许零基帧 3–6 变化，每帧至多 0.001 cm。令 `δs,δe` 为坐标总和、坐标平方和的变化。对长度 `n` 的支持，无序成对平方距离和是 `nΣx²−(Σx)²`。首块与整窗的 RMS 精确保留同时要求 `δe=2μₙδs+δs²/n`。联立后，除 `δs=0` 外的根为 +1475.5622 cm，绝对值远大于最多 0.004 cm 的允许和偏移。所以局部可行扰动必须满足 `δs=δe=0`。

四个可动坐标精确满足 `x=c·GT+b`，其中 `c=1.170786060>0`。由 `δe=0` 得 `x·δ=−‖δ‖²/2`，由 `δs=0` 得 `GT·δ=x·δ/c`。于是整窗位置 MSE 增量严格等于 `‖δ‖²/(60c)`，任何非零局部精确保幅扰动都会使其上升。v505 的零位置一阶导数和这个有限二阶代价同时成立。

在四个坐标的固定均值和范数球面上，以 `+1e-05` rad 旋转。旋转方向将段内 Q 拉向合成 GT。最大单帧位移为 1.666e-04 cm，Q 的参考误差减少 1.337e-06，位置 MSE 增加 **7.903e-10 cm²**。旋转解析地保持七个 RMS 幅度，有限算术的最大偏差为 8.0e-93 cm。七个最大距离和所有原接缝的二、三阶差分保持一致。

本轮确认这个合成点的幅度精确保留和有限位置代价之间存在严格取舍。证据依赖固定可动帧、范围和合成 AT 与 GT 的仿射关系，无法推出真实动作或模型参数空间的取舍。位置误差是单手代理。原 I/AT 三个 REGRESSION_STOP、完整成本、自然度、协调及原 neural 最终 RNG/flags 的未知保留，本轮未新增动作测量。

唯一下一步为 `C010_WORLD_WRIST_SCALE_ADJUSTED_ACCELERATION_RESIDUAL_BOUND`，回到已发布的真实用例，用段内 Q 区间约束即使允许最佳统一缩放仍无法消除的加速度残差。

[有限成本](../../logs/c010_world_wrist_exact_amplitude_pose_local_compatibility_JSON_20261111_v1/exact_amplitude_rotation_costs.csv) · [证明与核验](../../logs/c010_world_wrist_exact_amplitude_pose_local_compatibility_JSON_20261111_v1/world_wrist_exact_amplitude_pose_local_compatibility.json) · [唯一下一步](../../logs/c010_world_wrist_exact_amplitude_pose_local_compatibility_JSON_20261111_v1/next_single_unit.json)
