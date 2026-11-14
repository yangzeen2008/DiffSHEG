# R-2026-09-26-013：已否决眉毛sidecar的拟合—检查落差

关联 **E-128、D-073**，只读复用[E-127已否决候选](2026-09-26-v5-brow-dynamic-input-screen.md)的固定32条拟合片、8条检查片、原始E14轨迹和已保存的sidecar。指标、数据哈希和解释边界在[只读协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/postmortem_protocol.json)中写定；本轮没有原FM调用、优化器更新、改结构或检查片调参。拟合与检查各片内窗口重叠，独立单位仍是**片段**。原FM此前已训练过两组train片，这不是它的独立泛化验证。

## 固定模型在两组片段的表现

按相同的20帧物理眉毛五系数和有历史窗评分：

| 指标 | 32拟合片原生成历史 | 32拟合片sidecar | 8检查片原生成历史 | 8检查片sidecar |
|---|---:|---:|---:|---:|
| 位置MSE | `0.04331` | `0.00331` | `0.03282` | `0.03792` |
| 去均值形状误差RMS | `0.08366` | `0.04752` | `0.07477` | `0.07708` |
| 匹配三阶差分误差RMS | `0.08522` | `0.07032` | `0.08809` | `0.12728` |
| 动态幅度/GT | `0.817` | `0.840` | `0.824` | `0.899` |

拟合片候选位置MSE仅为其原历史的`0.0763×`，**32/32片**同时优于原历史与只用拟合片估计的说话人常量；检查片候选却是原历史的`1.155×`，只有**2/8片**同时优于两基线。候选检查/拟合MSE比为**11.47×**；原生成历史相应比为`0.758×`，即按原历史位置误差看检查片并不更难。说话人常量的检查/拟合比为`1.397×`，因此仍存在目标基线/片段构成差异，不能把11.47×全部叫作“纯模型过拟合”。拟合最后一批训练损失`0.00777`与这些全片MSE并非相同统计量，也不能作公平替代。

固定拟合片标准化后，超过候选`±5`裁剪上限的元素比例为：生成192维历史拟合/检查`0.0776%/0.0940%`、mel`0.4982%/0.3486%`、HuBERT`0.00351%/0.00305%`。检查片没有出现大量新增的音频极值裁剪；mel标准化RMS从拟合约`1.000`变为检查`0.760`，HuBERT从`1.000`到`0.959`，说明输入分布**仍有变化**，不能从尾部比例相近推断分布完全相同。该审计不识别语义、录制会话、人物动作内容或训练暴露差异。

独立脚本用显式三阶差分和不同分批方式重算**763个数值字段**，sidecar重放最大绝对差`2.31e-7`；检查侧逐值匹配E-127存档，哈希与权重未改变。[完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/postmortem_completion.json)确认E-127失败判定不变。结果支持**这个固定sidecar存在严重跨片迁移失败**，但无法在“记住拟合片、片段/会话分布改变、可见输入对真值不足或它们叠加”之间作因果区分；更不能推成Flow Matching原理缺陷。

决策仍是停止在已看的8条检查片重拟合、调损失或换参数，也不将校正历史送入FM。后续若提出新的训练—推理条件一致机制，须用新的结果盲片段和独立的质量/成本准入；缺候选时将本次负结果和边界写进论文，不重复以训练集损失替代动态质量。

- [冻结只读协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/postmortem_protocol.json) / [拟合与检查逐片结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/postmortem_summary.json) / [763字段独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/postmortem_verification.json)
- [只读分析源码](../../assets/audit_v5_brow_information_generalization.py) / [独立核验源码](../../assets/verify_v5_brow_information_generalization.py)
