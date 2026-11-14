# R-2026-09-26-003：生成眉毛动态的时间与通道对齐审计

关联 **E-121**，承接[E-120推理可见重建器失败](2026-09-26-v5-brow-state-reconstruct-screen.md)。E-120的五维形状回归增益只有0.0087–0.0407，导致动态幅度几乎消失。本轮只读E-114原12条片段和E-120新四条片段的原模型输出，检查低增益是否只是**统一时间延迟**或**眉毛通道对应错误**。没有新增推理、训练、校正器或“最佳时差”干预。

每个有历史窗取上一窗输出10:30与当前窗GT 0:20，转换成物理眉毛系数；在每窗每通道先去掉时间均值，再对固定`-5..+5`帧逐一计算生成五通道与GT五通道的相关矩阵。主描述分数是同通道五个相关系数绝对值的平均；同时保留符号、全部时差、5×5矩阵和每片结果。另在每条片内把GT历史窗口循环移开五窗，作为打断局部配对的描述性参照。它不是正式显著性检验，且11个时差中的最大值有选择偏差。

| 队列 | 零时差同通道平均绝对相关 | 固定范围内最大值及位置 | 打乱窗口参照的最大值 | 片数 |
|---|---:|---:|---:|---:|
| E-114旧拟合片 | **0.0248** | 0.0745，-5帧 | 0.0303 | 12 |
| E-120新检查片 | **0.0865** | 0.0865，0帧 | 0.1174 | 4 |

两批都没有一个**同方向、同位移、跨片一致**的时间峰值。旧片的合并最大值落在预定扫描边缘-5帧，但分数仍只有0.0745；新片的最大值反而在0帧，而且其打乱窗口参照在另一时差可达0.1174。新四片各自的最高位置为+3、-5、-2、+4帧；Lawrence片+4帧的分数达0.459，但不能外推成统一延迟。零时差跨通道矩阵的绝对值整体也很小（旧片最大约0.101、新片最大约0.100），且眉毛控制量之间本来有共变：某生成通道“最相关”的GT索引不等于一对一稳定置换。因此当前数据不支持用固定帧位移或简单交换五通道修复E-120动态塌缩。

首版分析在逐片相关性处分母为零时**按断言停止**，原[协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_shape_alignment_v1/protocol.json)与[失败回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_shape_alignment_v1/failure.json)保留。原因是旧12片中的4片，其GT眉毛通道0、1在这些短窗内完全不变；这两个通道的逐片Pearson相关**未定义**，不能写成0或假装有动态。修订版在逐片结果中标记`null`并报告有效通道数，合并队列的五通道均有变化。独立脚本重新计算全部时差、打乱参照、无变化通道和E-120形状增益身份，状态`COMPLETE_VERIFIED_DESCRIPTIVE`。

低相关性说明当前原模型生成眉毛的**局部时间形状**对同时间GT曲线缺少稳定线性对应；它与[E-119的大幅结构化历史误差](2026-09-26-v5-brow-prefix-train-gap.md)及E-120固定重建器失败相容。它不证明数据无条件信息、音频或潜在状态无法预测眉毛，也不证明底层FM原理错误。两批都属于原主模型训练缓存，窗口重叠；E-120四片已用于先前候选检查，故本轮是追因描述而非新的盲法确认。下一候选不能简单平移、换序、放大白噪声或收缩生成曲线；应先说明额外**推理可见**信息如何恢复动态，在片段隔离检查中保住幅度和范围，再进入FM输出质量门槛。正式长训练维持NO-GO。

- [修订版冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_shape_alignment_v2/protocol.json) / [全时差、矩阵及逐片结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_shape_alignment_v2/summary.json)
- [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_shape_alignment_v2/verification.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_shape_alignment_v2/completion.json)
- [修订版分析](../../assets/audit_v5_brow_shape_alignment_v2.py) / [核验源码](../../assets/verify_v5_brow_shape_alignment.py)
