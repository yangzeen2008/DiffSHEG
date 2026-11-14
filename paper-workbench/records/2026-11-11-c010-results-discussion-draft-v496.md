# C-010 v496 · 固定幅度成本时，块内帧顺序可反转 jerk 误差

更新于 2026-11-12。使用 v495 的一维构造，保持合成 GT、E9 和六个 10 帧块的顺序。I 和 AT 每块保持完全相同的点集，只交换块内递增顺序和确定性的交替极值顺序。逐对核验两组都匹配全部 42 项公开幅度绝对误差，最大差 1.07e-14 cm。跨块成对距离平方均值的 AT−I 差固定为 -106.3627 cm²。

按源码的 15 Hz 和 57 个三阶差分计算整窗 jerk RMS 对 GT 的绝对误差。I 递增、AT 交替时，误差 AT−I 为 **+2286.08 m/s³**。I 交替、AT 递增时为 **-2306.79 m/s³**。由此通过固定预测，幅度成本和跨块差相同的情况下，jerk 误差方向可以相反。

补充对照在每个 10 帧块固定首尾各三帧，只重排中间四帧。逐值核验所有跨 10 帧边界的三阶差分都保留，包括真实提交接缝的九个差分。在同样的交叉排列中，非接缝的 48 个差分给出 jerk 误差 AT−I 分别为 +865.75 和 -867.79 m/s³。接缝 AT−I 维持 -44.01 m/s³。这将块内次序引起的反转和接缝变化区分开。

上述因果对照仅针对合成点列中帧排列对评分的作用。辨认真实比较的方向须直接使用相同支持上的 jerk RMS 误差或原三阶差分统计。没有重新测量 I/AT 动作、估计 FM 成因或匹配其它姿态和表情代价。原三个 REGRESSION_STOP、自然度、协调及原 neural 最终 RNG/flags 的未知保留。

唯一下一步为 `C010_IAT_WORLD_JERK_INTERIOR_SEAM_JOINT_SIGNS`，使用已发布的真实 I/AT 代价，核对整窗世界坐标 jerk 误差收益是否同时出现在真实接缝和段内。

[合成点列与排列](../../logs/c010_IAT_world_amplitude_temporal_order_jerk_witness_JSON_20261111_v1/synthetic_temporal_order_witnesses.csv) · [核验与支持](../../logs/c010_IAT_world_amplitude_temporal_order_jerk_witness_JSON_20261111_v1/iat_world_amplitude_temporal_order_jerk_witness.json) · [唯一下一步](../../logs/c010_IAT_world_amplitude_temporal_order_jerk_witness_JSON_20261111_v1/next_single_unit.json)
