# R-2026-09-26-012：推理可见非线性眉毛状态输入筛查失败

关联 **E-127、D-072**，沿用[结果盲片段与联合门槛](2026-09-26-v5-brow-information-split.md)以及[单一候选结构/资源预算](2026-09-26-v5-brow-dynamic-candidate-freeze.md)。这次真实执行没有改变任何候选结构、训练步数或验收线：32条拟合片与8条检查片来自train缓存、按clip隔离；原FM曾用这些train片训练，因此检查片**只对小型sidecar的拟合过程隔离**，不是原FM独立验证。片内连续16窗相互重叠，不能把120个有历史检查窗说成120个独立样本。

## 执行与来源

先对32条拟合片完成16个batch的E14原模型RK4/50滚动纯输出，得到512个窗口；全部192维生成历史逐值复制、GT时间重叠、音频与人物ID维度核验通过。原模型检查点及已归档源码哈希一致，耗时**212.13秒**、显存分配峰值**680.08MiB**、零主模型更新。第一次启动在任何采样调用前被Torch的`mmap`路径类型要求拦下，错误与零调用回执已保留；只将路径对象转为字符串后重试，模型、数据和冻结协议均未改。

随后仅用480个拟合片有历史窗，对149,002参数侧边网络完成固定**400步**AdamW拟合，耗时**229.16秒**、显存峰值**132.63MiB**。独立回读权重、模型源码哈希以及只由拟合片计算的mel/HuBERT均值方差，全部一致。最后8条检查片各16窗只生成一次原模型纯输出（16个batch，128个窗口），耗时**196.71秒**、显存峰值**648.81MiB**。侧边权重没有参加原输出生成，主FM始终零更新。所有阶段在冻结时间/显存上限内。

首次评分在产生候选分数前因Windows将说话人编号转成32位整数而被候选输入断言阻止；[失败记录](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/analysis_failure_v1.json)保留。仅在评分适配器把该编号显式改为64位，未改候选网络、权重、检查数据或门槛。随后一次评分完成；独立核验用显式三阶差分与另一种平方和公式复算**189个数值字段**，候选输出逐值重放，最大差0。

## 冻结的七项输入门槛

这里只评价**已经发生的20帧历史**五维物理眉毛重建，候选输出按协议在主评分前截到`[0,1]`，同时另计截断前越界。拟合片说话人常量由拟合标签计算；检查片真值只作评分，不进入候选输入。

| 门槛 | 冻结要求 | 检查片实际 | 判定 |
|---|---|---|---|
| 合并位置MSE | 分别比原生成历史和拟合片说话人常量低≥10% | 原历史`0.03282`；常量`0.03175`；候选`0.03792`（比原历史**高15.53%**） | 失败 |
| 逐片位置 | ≥6/8片同时优于两基线 | **2/8片** | 失败 |
| 合并去均值形状误差RMS | 比原历史低≥10% | `0.07477→0.07708`（高3.08%） | 失败 |
| 合并匹配三阶差分误差RMS | 比原历史低≥10% | `0.08809→0.12728`（高44.48%） | 失败 |
| 合并去均值动态幅度/GT | `0.8–1.2` | 原历史`0.824`；候选`0.899` | **通过** |
| 逐片动态幅度 | 每片离GT不比原历史更远；极小GT用绝对幅度护栏 | **1/8片**满足 | 失败 |
| 截断前范围 | 越出`[-1e-6,1+1e-6]`的系数≤5% | **19.55%** | 失败 |

候选虽然把**合并**幅度比例拉近GT，但没有学到可靠的片段级时间形状；较低的拟合片最后一批损失`0.00777`不能代表检查片质量。检查片各人差异明显，例如Scott一条位置改善而幅度更远，Wayne另一条位置明显恶化；按片如实保留，不能通过筛掉失利片段改变结论。这一结果否决**这个固定时序卷积sidecar**作为可用眉毛历史输入，不能推出所有非线性状态模型、音频信息或Flow Matching原理错误。

**按冻结停止条件：不将候选校正历史送入FM，不在这8条检查片调层数、损失、正则、随机种子或阈值，不启动进一步训练，也不读取封存验证候选输出。** 下一步若再研究，应先提出与这次“监督重建已发生GT历史”不同的训练—推理条件一致机制或新的可见信息来源，并在新片段重新结果盲预注册；否则转做论文中可复核的负结果与局限。

- [完整片段/门槛/候选协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/protocol.json) / [输入门槛](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/evaluation_gate.json) / [候选](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/candidate_protocol.json)
- [拟合轨迹及回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/fit_run.json) / [拟合轨迹核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/fit_verification.json) / [sidecar拟合回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/sidecar_fit.json) / [sidecar核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/sidecar_verification.json)
- [检查片采样回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/check_run.json) / [逐片与合并结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/summary.json) / [189字段独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/verification.json) / [停止回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1/completion.json)
- [原模型拟合片运行器](../../assets/run_v5_brow_information_fit.py) / [sidecar拟合](../../assets/run_v5_brow_information_sidecar.py) / [检查片采样](../../assets/run_v5_brow_information_check.py) / [固定评分](../../assets/analyze_v5_brow_information_gate.py) / [独立评分核验](../../assets/verify_v5_brow_information_gate.py)
