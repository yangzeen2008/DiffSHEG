# R-2026-09-25-108：眉毛偏差、接缝与段内jerk分项核验

关联 **E-110**，承接[E-109眉毛历史均值/形状拆分](2026-09-25-v5-brow-history-mean-shape.md)及[E-103真实输出抖动位置](2026-09-25-v5-brow-jitter-locations.md)。本轮只读E-109/E-108已归档的四种第二窗条件：参照原输出、仅换历史均值、仅换去均值形状、完整换眉毛历史。四条已见train链×四个替代种子，第二窗固定噪声；无新模型调用或更新。参照输出在四种子下只是重复的对照，不能当作四次独立采样。

## 结论：偏差与高阶突变不能用同一个数验收

合并16个成对条件，历史**均值单独**使眉毛提交均值偏差RMS从参照**0.245**移到**0.206**，但接缝三阶差分对同帧GT的误差RMS从**0.083**升到**0.130**。完整眉毛替换偏差更低（**0.187**），接缝导数误差仍为**0.096**。去均值形状单独使接缝导数误差降至**0.060**，但偏差仍为**0.238**、窗内幅度只有GT的**0.429**。这些是局部反事实结果，不能把任何一组当作真实长链修复。

参照输出段内jerk幅值是GT的**0.981倍**，看起来接近1，其逐帧匹配的导数误差RMS却为**0.102**；幅值相近不等于时间、方向和形状正确。四条件窗内幅度/GT为**0.454、0.567、0.429、0.519**，合并后均明显不足。这里的幅度比按16个条件窗口各自去均值后统一求RMS，不以链间慢漂移冒充局部运动。

| 条件 | 均值偏差RMS | 去均值误差RMS | 接缝jerk/GT | 接缝jerk误差RMS | 段内jerk/GT | 段内jerk误差RMS | 窗内幅度/GT | 非眉毛187维归一化RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference seed | 0.245 | 0.085 | 2.014 | 0.083 | 0.981 | 0.102 | 0.454 | 1.032 |
| History mean only | 0.206 | 0.080 | 3.124 | 0.130 | 1.102 | 0.110 | 0.567 | 1.031 |
| Centered shape only | 0.238 | 0.083 | 1.553 | 0.060 | 0.879 | 0.098 | 0.429 | 1.031 |
| Entire brow history | 0.187 | 0.079 | 2.390 | 0.096 | 1.089 | 0.110 | 0.519 | 1.030 |

![眉毛均值偏差、接缝误差及段内幅度的权衡](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/bias_jerk_tradeoff.png)

相对完整眉毛历史条件，均值单独在16例中只有**5/16**例的均值偏差更低、**5/16**例接缝导数误差更低、**8/16**例段内导数误差更低；在本轮五项眉毛相对比较中同时较好的为**0/16**。形状单独的接缝/段内误差较低分别为**15/16**和**11/16**，但它的平均偏差和幅度不理想。这些计数只是相对归档对照，不是预注册的绝对过线数。

## 链间差异与测量边界

| 链起点 | 条件 | 均值偏差RMS | 接缝jerk/GT | 段内jerk/GT | 窗内幅度/GT |
|---:|---|---:|---:|---:|---:|
| 6100 | Reference seed | 0.040 | 3.77 | 3.99 | 1.12 |
| 6100 | History mean only | 0.240 | 7.49 | 4.82 | 1.60 |
| 6100 | Centered shape only | 0.013 | 3.80 | 3.02 | 1.13 |
| 6100 | Entire brow history | 0.211 | 7.65 | 4.62 | 1.57 |
| 14100 | Reference seed | 0.198 | 2.02 | 4.00 | 1.42 |
| 14100 | History mean only | 0.253 | 2.53 | 3.44 | 1.44 |
| 14100 | Centered shape only | 0.151 | 1.14 | 4.62 | 1.35 |
| 14100 | Entire brow history | 0.191 | 1.52 | 4.17 | 1.32 |
| 22100 | Reference seed | 0.420 | 1.23 | 0.06 | 0.19 |
| 22100 | History mean only | 0.194 | 3.55 | 0.22 | 0.21 |
| 22100 | Centered shape only | 0.406 | 3.33 | 0.07 | 0.17 |
| 22100 | Entire brow history | 0.198 | 3.40 | 0.25 | 0.21 |
| 35100 | Reference seed | 0.151 | 0.81 | 1.18 | 0.56 |
| 35100 | History mean only | 0.105 | 2.90 | 1.41 | 0.84 |
| 35100 | Centered shape only | 0.199 | 0.99 | 0.81 | 0.45 |
| 35100 | Entire brow history | 0.142 | 1.07 | 1.03 | 0.64 |

例如22100链仅换均值时，偏差从参照**0.420**降到**0.194**，接缝jerk倍率却从**1.23**升到**3.55**；6100链换均值反而让偏差从**0.040**增到**0.240**。合并改善不代表每条链都可校正。

三阶后向差分沿用E-103同一索引：提交端点20–22为接缝，涉及历史与新输出；23–29完全在新输出内部。独立解析阶跃测试和逐数组重算通过。**均值/形状两组前缀是人为构造的历史**，所以这里的接缝指标只能叫该条件下的边界兼容性，不能当已部署连续动画的接缝质量。非眉毛187维归一化RMSE仅作交叉通道保真监视，也不替代物理动作与视觉审查。

首次冻结的`v1`在逐样本计算前因过严的数组形状断言停止，保留[失败记录](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v1/failure.json)；`v2`仅放宽对批量/单样本共同适用的断言，在新目录完整重算，未改输入或指标定义。81项源码及输入哈希、全192维参照、物理眉毛数组和逐样本指标由独立脚本核验通过；零新推理、零参数更新。

## 决策

当前证据不支持“纠正眉毛均值即可减抖”，也不支持只压低jerk幅值：必须分别验收均值保真、去均值误差、接缝与段内匹配导数误差、窗内幅度，并继续守住其他通道保真。下一项先对可学习的慢基线状态/目标做**连续性与可行性预检**，同时与E-106已失败的直接回接目标区分；预检通过前不训练，不读取预留确认链。四条已见训练链的一窗局部干预无法证明流匹配原理本身错误或模型在留出数据上的泛化表现。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/protocol.json) / [逐条件逐链指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/summary.json)
- [物理眉毛数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/physical_brow_windows.npz) / [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/independent_verification.json)
- [分析脚本](../../assets/analyze_v5_brow_bias_jerk_separation_v2.py) / [源码快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/analysis_source.zip) / [核验脚本](../../assets/verify_v5_brow_bias_jerk_separation.py)
