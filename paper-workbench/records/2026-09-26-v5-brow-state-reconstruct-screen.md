# R-2026-09-26-002：推理可见眉毛历史重建器的隔离片段输入筛查

关联 **E-120**，承接[E-119生成历史与训练扰动落差](2026-09-26-v5-brow-prefix-train-gap.md)。前轮显示生成的20帧眉毛历史同时有巨大慢偏移和非零动态形状误差；E-118的真值历史神谕只说明准确条件有局部收益，不能直接部署。本轮固定一个**只使用推理时可见信息**的轻量重建器，先验收其输出历史本身，不让未过门槛的校正结果进入主生成模型。

## 设计与隔离

在E-114已经归档的12条train缓存片、180个有历史窗上，只拟合一次：用上一窗生成的20帧眉毛均值、对应已知历史段20帧mel均值和说话人ID，以固定岭回归预测**同一已发生历史段**的真实眉毛五维均值；窗内去均值形状保留生成曲线，并按拟合所得的每通道非负增益调整。最后把物理系数限制在`[0,1]`。这不同于E-114预测**下一段未来眉毛均值**的标量状态实验；本轮目标是重建当前已知历史的均值与形状。没有读取未来提交音频、当前GT或sealed验证数据作为推理特征。

检查片段在读取其GT或新生成输出前，按片段元数据哈希选定：Wayne `1_wayne_0_100_100`、Scott `2_scott_0_35_35`、Solomon `3_solomon_0_34_34`、Lawrence `4_lawrence_0_32_32`。它们与本估计器12条拟合片、E-100和E-102选片不重叠。原低LR E14模型在每片16个窗口按固定种子滚动，生成历史来自上一窗原输出；总计60个有历史检查窗。**四片仍属于原FM的train缓存**，因此“隔离”只针对本重建器拟合，不是主模型独立留出。

## 检查结果

| 历史输入 | 五维物理RMSE | 20帧均值误差RMS | 去均值形状误差RMS | 匹配三阶差分误差RMS | 窗内幅度/GT |
|---|---:|---:|---:|---:|---:|
| 原生成历史 | 0.24277 | 0.22496 | 0.09128 | 0.08082 | **0.627** |
| 拟合片说话人常量 | **0.15093** | **0.12762** | 0.08058 | 0.05130 | 约0 |
| 固定重建器 | 0.16715 | 0.14648 | **0.08052** | 0.05130 | **0.00994** |

重建器相对原生成历史确实降低合并位置和匹配导数误差，3/4条片段的历史RMSE也较低；但它的总RMSE仍高于**完全不动的说话人常量**。五维窗内形状增益在拟合时仅为`0.0407, 0.0387, 0.0187, 0.00890, 0.00871`，检查片输出的时间变化幅度只有GT的**0.994%**，四条片段的幅度均比原生成历史更偏离GT。截断前有**18.0%**的历史系数超出`[0,1]`，超过预定5%上限。Solomon片段的历史RMSE还从原生成的0.22257上升到0.23377；不能把3/4片改善概括成稳定修复。

预定输入门槛同时要求：合并均值和形状误差各至少下降10%、匹配历史三阶差分误差下降、至少3/4片总误差下降、**每条片段幅度不更远离GT**、截断前越界比例不超过5%。前三类误差条件通过，幅度与范围两项失败，所以**E-120候选拒绝**。按冻结协议停在输入筛查：没有做校正前缀的FM反事实采样，没有微调系数或在四条检查片上重拟合。较低jerk在此基本伴随动态塌缩，不能视作运动质量改善。

结果说明这组固定线性均值映射加单通道形状增益**无法从现有生成历史和mel恢复可信的历史动态**。它不证明所有推理可见状态模型都不可行，也不证明主FM架构有数学缺陷；GT眉毛历史神谕在E-118下仍有残余段内误差和幅度退步。后续若提出新方案，需与本轮不同地恢复动态形状并守住逐片幅度，再在未用于设计的片段做输入门槛；只有输入过线才追加FM输出、接缝/段内抖动、手势/手指和多样性检查。正式长训练继续NO-GO。

四条新片段原模型滚动16次批量采样约258.4秒、CUDA峰值约645 MiB；一次CPU岭回归，主模型权重哈希前后相同、零参数更新。独立核验用primal公式重算岭回归和形状增益，验证片段隔离、历史/音频时序、输出回放、显式三阶差分和门槛算术，状态`COMPLETE_VERIFIED_INPUT_SCREEN`且`input_gate_passed=false`。窗口在片内重叠，未做主模型独立留出或视觉验收。

- [冻结协议与检查片](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_state_reconstruct_v1/protocol.json) / [拟合回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_state_reconstruct_v1/fit.json) / [原模型采样回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_state_reconstruct_v1/run.json)
- [逐片结果及门槛](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_state_reconstruct_v1/summary.json) / [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_state_reconstruct_v1/verification.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_state_reconstruct_v1/completion.json)
- [有界拟合与采样](../../assets/screen_v5_brow_state_reconstruct.py) / [分析](../../assets/analyze_v5_brow_state_reconstruct.py) / [独立核验源码](../../assets/verify_v5_brow_state_reconstruct.py)
