# C-010 C7单组单次实验：数值评价完成，末端元数据汇总STOP

2026-11-07。固定范围c010_C7_seven_term_20261107_single_v1已结束。**755次参数更新、十例生成、固定风险和完整自动质量评价均已完成；C7未通过完整质量门，五项核心均略弱于原九项A。** 最末汇总校验遗漏来源字段而STOP，原失败收据保持；已仅从绑定元数据生成派生交接，没有重训、重新采样或重算评分。

## 本次授权上下文

紧邻的助手问题明确询问是否撤销此前暂不追加训练、启动C7单组实验755次更新／6000秒上限；其消息ID为msg_090c37822bd407ee016aee15d033a487d0bbdd2ed771eec816。用户随后在消息01a1b205-3bc5-77c3-95e2-35b1aa9b7651回复原文“继续推进”。本次把该答复解释为对紧邻明确启动问题的确认，仅覆盖这一次命名实验；没有把早前无明确问题上下文的继续消息当授权，也没有将用户原文改写为“开始训练”。

[问题／答复原文及解释](../../logs/c010_C7_one_shot_activation_20261107_single_v1/contextual_confirmation_evidence_v1.json) · [授权记录](../../logs/c010_C7_one_shot_activation_20261107_single_v1/explicit_start_authorization_v1.json) · [签发收据](../../logs/c010_C7_one_shot_activation_20261107_single_v1/issuance_receipt_v1.json)。授权中的user_instruction字段明确编码为有标签的问题／答复上下文；单独保留user_reply_verbatim。本地记录不是聊天消息的密码学认证。

## 不变的执行范围

沿[此前已准备合同](2026-11-07-c010-c7-one-shot-bridge-and-contract.md)，只训练C7七项单组755次，原E9／Adam1510／布局／RNG、LR2e-5及原128微批／累积2；仍记录九项。拟调用总量9761＝训练1505＋生成8000＋固定风险256。只新生成和评分C7十例，旧E9/A/B三十例复用，三组C7完整比较及全部物理成本门保持。

独立外层总上限6000秒，原阶段与资源限制不变。任何准入、来源、形状、资源或worker失败STOP，保留失败／部分结果／干净恢复点，不自动重试、续训、扩时或追加D组。本次授权不扩展到后续实验；原数据、A/B评分、默认推理、冻结论文和v3稿保持。

## 本次入口与原始证据

- [实际active plan](../../logs/c010_C7_one_shot_activation_20261107_single_v1/active_plan_v1.json)
- [单次permit](../../logs/c010_C7_one_shot_activation_20261107_single_v1/single_attempt_permit_v1.json)
- [已消费外层claim](../../logs/c010_C7_one_shot_activation_20261107_single_v1/exclusive_launch_claim_v1.json)
- [事件流](../../logs/c010_C7_real_20261107_single_v1/events.jsonl)
- [owner控制台](../../logs/c010_C7_one_shot_activation_20261107_single_v1/owner_console_v1.txt)

## 实际完成与退出

| 项目 | 本次实际完成 |
|---|---:|
| C7参数更新／训练模型调用 | 755／1505 |
| 新C7生成 | 10例，每例60帧；8000次模型调用 |
| 固定风险 | 256次模型调用、3712行；该阶段更新0，RNG恢复 |
| 全流程模型调用 | 9761 |
| 新物理指标包／复用旧E9、A、B指标包 | 10／30 |
| 完整比较／成本差明细 | 3／8670行 |
| 外层耗时 | 1212.39秒，原上限6000秒 |

五轮干净checkpoint及RNG旁件、C7 e014端点、十份生成回执和新物理指标均已保存。[端点元数据](../../logs/c010_C7_real_20261107_single_v1/endpoints.json) · [生成完成](../../logs/c010_C7_real_20261107_single_v1/generation_complete.json) · [固定风险完成](../../logs/c010_C7_real_20261107_single_v1/fixed_risk/completion.json)。未重算旧三轨结果。

[owner原始终端收据](../../logs/c010_C7_real_20261107_single_v1/owner_result_v1.json)与[外层监督原始收据](../../logs/c010_C7_one_shot_activation_20261107_single_v1/supervisor_result_v1.json)均为STOP_NO_AUTOMATIC_RETRY，清理错误均为空；各自38／364条登记身份的最终观测均已退出，包含查询辅助进程，不能把这些数当同时存活的研究进程数。唯一claim已经消费，没有重试、恢复、追加组或后续队列。本次确认不授权下一实验。

## 自动评价与科学结论

下表直接抄录已完成JSON决策的源内种子／源间等权核心汇总。相对降幅为正表示误差或jerk降低，负值表示C7变差。

| 核心指标 | E9 | A九项 | B四项 | C7七项 | C7较E9降幅 | C7较A降幅 | C7较B降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 左臂段内jerk | 317.906627 | 286.606666 | 296.606945 | 288.820974 | 9.1491% | -0.7726% | 2.6250% |
| 左臂幅度绝对误差 | 0.146975 | 0.137436 | 0.138948 | 0.138253 | 5.9340% | -0.5949% | 0.5000% |
| 右臂段内jerk | 555.802513 | 516.203462 | 545.147980 | 523.657120 | 5.7836% | -1.4439% | 3.9422% |
| 右臂幅度绝对误差 | 0.144907 | 0.137292 | 0.138918 | 0.138256 | 4.5897% | -0.7024% | 0.4763% |
| 双臂姿态RMS | 0.531125 | 0.488970 | 0.489974 | 0.489774 | 7.7856% | -0.1645% | 0.0408% |

| 完整比较 | 核心必要收益 | 成本退化行／全部成本坐标 | 原数值门 |
|---|---|---:|---|
| C7对E9 | 五项均下降，右臂幅度4.5897%未达原5%门，四项达到 | 1056／2890 | REGRESSION_STOP |
| C7对A | 五项均略差 | 2027／2890 | REGRESSION_STOP |
| C7对B | 五项均略好，均未达5%增量 | 964／2890 | REGRESSION_STOP |

总决策NO_QUALIFIED_C7_THIS_PANEL；C7_qualified_this_panel_only=false，C7_incremental_support_over_A_this_panel_only=false。退化行是成本坐标，不是独立样本、失败片段数量或统计显著性。

令F为CFM与三项表情损失，T为三项手势时序损失，R为语义Huber与top-k：B=F，C7=F+T，A=F+T+R。在本面板与同预算下，五核心一致呈A优于C7、C7优于B。补入T的条件对照和在T存在时补入R的条件对照均显示小幅核心收益，**不支持把删除R作为当前改善方向**。这不是每项损失的单独因果分解，D=F+R未测，T与R的完整交互未识别，D也没有排队。

本轮增加了组合区分证据，但没有得到通过完整联合门的修复，不升级默认模型。相对E9的收益与所有成本退化同时保留，不能以jerk下降代替完整质量。已开放五段录音／四个身份／两个推理seed，重叠窗口和成本坐标不能当独立样本；不是盲测、独立确认或总体结论，自然度未测。仍不能据此证明训练充分、总体目标偏移或FM原理必然抖动。

## 末端STOP原因与仅元数据交接

[自动消费者状态](../../logs/c010_C7_real_20261107_single_v1/quality_decision/consumer_status.json)为JSON_DECISION_CONSUMER_COMPLETED、error=null；完整决策已经分片并回读。[原始决策index](../../logs/c010_C7_real_20261107_single_v1/quality_decision/index.json)缺少evidence_origin字段，而执行适配器最后仍断言它等于prospective_capture，因KeyError: 'evidence_origin'结束。问题是新版评价结果信封漏拷贝来源字段，属于本次接线遗漏；训练、生成和数值评分此前均已完成，不能把原始执行状态改成成功。

原[消费者manifest](../../logs/c010_C7_real_20261107_single_v1/quality_consumer_manifest.json)已有origin=prospective_capture，且其路径／大小／SHA-256与完成消费者保存的input_bindings完全相同。独立[字段交接函数](../../utils/c010_c7_quality_origin_v1.py)仅深复制旧index并增加这一字段；移除该字段后与原index逐值相等，不修改数值、来源置信程度或质量门。旧执行器、原index、active plan和STOP记录均未改动，该函数未接入任何可重启运行器。

[退出后汇总脚本](../../assets/summarize_c010_c7_single_attempt_v1.py)仅读已有有界JSON、检查实际计数／完成回执和输入哈希；本次执行0模型调用、0VJP、0更新、0新动作测量、0新质量评价。产物为：

- [汇总及原精度核心值](../../logs/c010_C7_single_attempt_summary_CPU_20261107_v1/summary_v1.json)，状态C7_NUMERICAL_EVALUATION_COMPLETE_METADATA_FINALIZATION_STOP，execution_completed=false、numerical_work_complete=true。
- [补齐来源字段的派生index](../../logs/c010_C7_single_attempt_summary_CPU_20261107_v1/quality_index_with_origin_v1.json)，原8670成本差及全部退化分片引用保留。
- [交接完成收据及输入不变检查](../../logs/c010_C7_single_attempt_summary_CPU_20261107_v1/completion_v1.json)。

本次工作收束：记录C7与A/B的结果并关闭“删Huber/top-k可改善”的当前假设；不以该负结果启动新训练、D角、旧检查或评分重跑。冻结论文、v3稿、旧A/B证据与默认推理保持。
