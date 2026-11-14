# C-010 修正信号资格审查：同语音异结果反例与MotionReward表示覆盖

2026-11-07。承接[A残余定位](2026-11-07-c010-A-source-local-residual-atlas.md)，本轮先检查未用于修正的既有训练记录，再用一个固定的同条件反例审查信号角色，最后对一个此前定向检索未命中工作台的官方候选作静态筛查。不是第二轮质量评分、旧接口复查或新训练。

## 训练日志没有提供逐例纠正依据

已只读扫描本次A/B各1505条microbatch_complete记录。保存了原九项／两种总量、epoch／microbatch、累计调用／更新和RNG摘要；它们是混合batch的loss，没有逐样本损失、条件响应、隐藏状态或修正向量。

原训练数据当然有音频／HuBERT／id／sem字段；日志缺少逐例响应不等于数据没有条件。即使恢复原批次索引，只有混合均值也不能在不引入新假设或新计算的情况下唯一分解出各样本的loss贡献，更不能把它直接转成Lawrence的推理纠正标签。本轮不加载checkpoint、不重新前向补日志、不把旧字段恢复包装为新信息。

## Scott同条件对照：只看语音／人物无法逐次辨别这两个jerk方向

实际保存的Scott99两seed、E9/A四份回执的外部条件摘要均为：

`ef495fa03ded8a1845fd92c75af249639867ed08090b60ca0c5388c817ec4a07`

四份指标包的GT摘要也相同；两个seed的噪声与生成动作摘要不同。同一seed内E9/A噪声配对保持。下表是已有段内jerk能量的平方根变化展示，没有重算动作指标。

| Scott seed | A相对E9左臂jerk | 右臂jerk | 描述性方向 |
| --- | ---: | ---: | --- |
| 1234 | -34.12% | -16.85% | 双臂均降低 |
| 4321 | +3.18% | +10.25% | 双臂均增加 |

因此，只依赖这份语音／HuBERT／人物条件的确定性二元开关，会给这两次相同判断，不能同时复现上表相反的逐次jerk方向标签。它可以保守地对整段弃权，不能据此证明所有条件期望策略不可能；也不证明轨迹相关信号已经有效。

这里的“同条件”仅指外部speech/speaker摘要，不含网络当前噪声状态、生成历史或候选轨迹；完整FM输入并不相同。两条jerk方向标签也不是“完整质量通过／失败”标签，不能把1234当作已合格动作。该对照已曝光、只有两个seed，属于必要反例，非独立泛化证书。

## 一个新候选的静态角色筛查：MotionReward

仅沿官方[MotionRFT仓库](https://github.com/Xiaofeng-Tan/MotionRFT)读取源码；固定提交`84543efec6bf8c0d819bfa75665f5c820c35daae`及五份文件blob SHA，没有下载权重、安装依赖、执行模型或训练。此前工作台的定向名称检索未命中MotionRFT／MotionReward，不声称穷尽整个磁盘或领域。搜索发现的SGP等已研究路径未重开。

官方[README](https://github.com/Xiaofeng-Tan/MotionRFT/blob/84543efec6bf8c0d819bfa75665f5c820c35daae/README.md#L336)列出预训练模型链接；本轮只确认链接声明，未验证下载文件或本地原生质量。公开主表示为263、22×3、135；[critic入口](https://github.com/Xiaofeng-Tan/MotionRFT/blob/84543efec6bf8c0d819bfa75665f5c820c35daae/motionreward/models/multi_repr_retrieval.py#L325)确实编码实际动作，而非仅由语音给标签。

[135投影](https://github.com/Xiaofeng-Tan/MotionRFT/blob/84543efec6bf8c0d819bfa75665f5c820c35daae/motionreward/models/projections.py#L75)及[转换示例](https://github.com/Xiaofeng-Tan/MotionRFT/blob/84543efec6bf8c0d819bfa75665f5c820c35daae/scripts/visualize_135.py#L122)使用22个身体关节；官方[关节表](https://github.com/Xiaofeng-Tan/MotionRFT/blob/84543efec6bf8c0d819bfa75665f5c820c35daae/RFT_HY/hymotion/utils/smplh2woodfbx.py#L24)的手指从编号22开始。原生身体映射不保留独立手指及脸部通道。

这是输入覆盖推断：设P为标准22身体表示，d仅改变被省略的手指而保留身体／腕部，则`P(m+d)=P(m)`。固定评判器随机性后，任何仅看P的评分都无法区分这项变化；若模型内部有随机采样，评分分布同样不包含这项手指变化的信息。没有实际构造扰动或运行评分，不能将这条性质写成模型质量失败分数。

决定仅限定角色：**现有公开原生身体表示不适合直接充当本次手指／脸部完整修正老师；身体辅助信号仍NOT_EVALUATED，不排队运行。** 不是“没有权重”，也不否定身体任务上的作用。源码另有201分支，但未验证其发布配置／原生行为，不把分支存在当可用完整表示；不私自往既定通道塞入手指后继承原权重的身份。

## 下一候选必须满足的具体条件

1. 同时接收推理可得的外部条件及实际候选动作，保留个别手指和所需时间分辨率；来源／人物标签可以作为输入，但不能替代候选轨迹观测。
2. 先在原生表示上说明能否观察局部幅度、时序与姿态变化，再考虑已固定的Scott同条件对照和Lawrence冷窗／末段反例。仅观察到差异不等于知道正确修正方向，也不等于通过完整质量门。
3. 不从GT/E9事后标签拟合部署开关，不以较低风险、语义相似或某一身体总分取代原全部收益／退化，不对已曝光反例声称盲确认。

当前没有据此获得合格的新完整修正信号。下一只对满足上述输入角色的具体候选作必要性审查；不重新试MotionCritic／JEGAL旧接口，不重查相同语义检索器，不启动MotionReward身体支线或RFT，不扩大为无界候选搜索。仍无需人工评分。

## 工件及完成范围

[分析脚本](../../assets/assess_c010_correction_signal_eligibility_v1.py)、[训练日志信息](../../logs/c010_correction_signal_eligibility_CPU_20261107_v1/training_log_information_v1.json)、[Scott同条件反例](../../logs/c010_correction_signal_eligibility_CPU_20261107_v1/same_external_condition_counterexample_v1.json)、[官方来源绑定](../../logs/c010_correction_signal_eligibility_CPU_20261107_v1/official_motionreward_source_review_v1.json)、[角色决定](../../logs/c010_correction_signal_eligibility_CPU_20261107_v1/eligibility_decision_v1.json)、[完成回执](../../logs/c010_correction_signal_eligibility_CPU_20261107_v1/completion_v1.json)。

读取3010条既有训练事件、4份旧指标包及官方五份文本源码。0模型／VJP／更新／新生成／新运动测量／新质量评分，0权重或数组加载；原数据、评分、门槛、推理与旧失败保持。官方方法本轮未实测，没有后台执行队列。
