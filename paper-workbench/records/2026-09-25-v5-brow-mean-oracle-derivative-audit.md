# R-2026-09-25-109：95窗GT眉毛历史均值干预的导数复核

关联 **E-111**，承接[E-098只改眉毛历史均值](2026-09-25-v5-brow-history-mean-intervention.md)与[E-110偏差/jerk分项核验](2026-09-25-v5-brow-bias-jerk-separation.md)。只读E-097/E-098已归档的五条已见验证链、各19个有历史窗口：原自身历史、仅把眉毛历史均值平移到GT、完整GT眉毛历史，三条件各95窗。复用当时同检查点/随机流的原始输出，没有新模型推理、训练或参数修改。每窗仍独立使用原归档上一窗历史，不把干预输出滚动到下一窗。

## 主要结果

E-098的“只改GT历史均值使眉毛提交RMSE**0.2580→0.1469**”得以原始数组复现；但同一95窗的**接缝匹配三阶差分误差RMS由0.0811增到0.0992（+22.3%）**，95窗仅**31/95**接缝误差更低。段内匹配jerk误差**0.0720→0.0738（+2.5%）**，仅**46/95**更低。于是“总RMSE明显下降”不能当“抖动下降”。

完整GT眉毛历史条件的接缝导数误差为**0.0622**，低于原历史；说明单独替换均值与保留真实历史形状不等价。不过其段内误差为**0.0746**，并未证明全部时序问题解决。GT均值单独在95窗中**70/95**偏差较低，却仅**4/95**同时在预列的眉毛偏差、去均值误差、接缝与段内导数误差及幅度相对原历史更好。该计数是描述性相对比较，不是绝对质量通过率。

| 条件 | 提交RMSE | 均值偏差RMS | 去均值误差RMS | 接缝jerk/GT | 接缝jerk误差RMS | 段内jerk/GT | 段内jerk误差RMS | 窗内幅度/GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Archived history | 0.2580 | 0.2510 | 0.0594 | 1.467 | 0.0811 | 1.173 | 0.0720 | 1.082 |
| GT mean only | 0.1469 | 0.1359 | 0.0557 | 1.939 | 0.0992 | 1.249 | 0.0738 | 1.075 |
| Entire GT brow history | 0.1075 | 0.0905 | 0.0582 | 1.269 | 0.0622 | 1.260 | 0.0746 | 1.157 |

![95窗均值偏差与接缝导数误差的权衡](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/oracle_mean_jerk_tradeoff.png)

## 链间差异与证据边界

| 链起点 | 条件 | 均值偏差RMS | 接缝jerk误差RMS | 段内jerk误差RMS | 窗内幅度/GT |
|---:|---|---:|---:|---:|---:|
| 0 | Archived history | 0.146 | 0.088 | 0.084 | 0.651 |
| 0 | GT mean only | 0.143 | 0.106 | 0.090 | 0.755 |
| 0 | Entire GT brow history | 0.083 | 0.062 | 0.089 | 0.684 |
| 1000 | Archived history | 0.368 | 0.094 | 0.076 | 1.228 |
| 1000 | GT mean only | 0.138 | 0.116 | 0.080 | 1.078 |
| 1000 | Entire GT brow history | 0.067 | 0.076 | 0.084 | 1.123 |
| 2000 | Archived history | 0.114 | 0.088 | 0.078 | 0.863 |
| 2000 | GT mean only | 0.117 | 0.082 | 0.071 | 0.794 |
| 2000 | Entire GT brow history | 0.083 | 0.061 | 0.071 | 0.888 |
| 3000 | Archived history | 0.363 | 0.060 | 0.060 | 2.222 |
| 3000 | GT mean only | 0.185 | 0.110 | 0.069 | 2.347 |
| 3000 | Entire GT brow history | 0.137 | 0.064 | 0.071 | 2.733 |
| 4000 | Archived history | 0.115 | 0.071 | 0.058 | 1.431 |
| 4000 | GT mean only | 0.070 | 0.075 | 0.054 | 1.314 |
| 4000 | Entire GT brow history | 0.061 | 0.044 | 0.053 | 1.377 |

链0的幅度/GT在三条件下约0.65–0.76，链3000却约2.22–2.73；合并幅度接近1无法代表每条链。1000和3000的均值偏差改善明显，但接缝误差分别上升。2000链的均值偏差在本轮按**逐窗偏差RMS**汇总后甚至略增；这与E-098按整链误差分解报告的整体眉毛RMSE略降使用不同统计单位，不是原数字互相矛盾。

三阶后向差分沿用E-103：新提交端点20–22为接缝，23–29为完全生成的段内。导数误差与相同真实帧逐值相减后再求RMS，不把预测/GT导数幅值倍率近1当作时序匹配。输入历史的均值平移使用推理时不可获得的GT，且E-098已发现部分眉毛输入越过本批真实系数范围；本轮的接缝是**每个独立反事实窗口对自身前缀的条件兼容性**，不等于已部署的连续动画接缝。五条链先前已被检查，不是新的独立确认集；95个重叠窗口也不视为95个独立人物。

E-110在四条train链/16个随机历史对照上发现均值与接缝误差权衡，本轮在不同的五条已见验证链/95个GT均值条件上复核同一**方向**，但二者改变历史的方式不同，不能合并成同一个因果效应或人口统计估计。独立脚本从原输出逐链、逐窗重算全部指标与计数，和E-098原眉毛RMSE逐值一致；解析阶跃支持核验通过，69项源码和输入哈希完整，零新模型调用/更新。

## 决策

关闭“把生成眉毛历史均值直接校正到GT就能同时减抖”的推断：它依赖不可用的GT均值，且这两批局部对照均表明偏差收益可伴随接缝代价。接下来只考虑**可在推理时取得的慢基线状态**，并在任何训练前先审计它的目标可识别性、跨窗连续性以及与未来真实动作的兼容性；E-106的硬回接目标已失败，不重跑同类短训。仍未证明流匹配原理本身错误，也未得到满足偏差、jerk、幅度、全身保真的修复模型。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/protocol.json) / [完整逐窗指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/summary.json)
- [物理眉毛窗口](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/physical_brow_windows.npz) / [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/independent_verification.json)
- [本轮分析脚本](../../assets/analyze_v5_brow_mean_oracle_derivatives.py) / [源码快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/analysis_source.zip) / [核验脚本](../../assets/verify_v5_brow_mean_oracle_derivatives.py)
