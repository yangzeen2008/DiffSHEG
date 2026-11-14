# C-010：当前五个评价录制未进入声明的train集，但四位说话人均已覆盖

2026-11-08。完成[冻结的来源暴露元数据审计](../../logs/c010_seen_unseen_comparability_JSON_20261108_v1/next_source_exposure_question.json)。**按本次I/AT冻结输入的来源映射，五个生成录制与416个train录制在录制ID及规范化motion路径上的交集均为空；四位说话人全部存在于train中。** 因此本面板应称“已审阅、同说话人、训练录制之外”，不能称“这些动作已被优化过”，也不是新人群/新说话人泛化测试。

这是既有来源身份的确认，不是动作质量改善或“泛化是唯一根因”的证明。原I/AT所有收益、退化及NO_QUALIFIED_RECIPE_THIS_PANEL不变。

## 一、完整来源链与本轮读取边界

只读12个来源/定义JSON，共1012055字节，和3份已绑定源码，均在事前文件数/字节上限内；没有读取NPZ原始字节或数组、LMDB、GT内容、音频、BVH motion行、模型/Adam张量或封存输出，没有远端命令或新研究worker。

1. 原[正式定义](../../logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/definition_v1.json)和[已完成risk/评分接续定义](../../logs/c010_completed_generation_scoring_CPU_20261108_v1/definition.json)绑定相同的generation_features SHA与source_registry SHA。后者还精确绑定五份缺项FK源文件，未改来源。
2. [原cases/select_conditions源码](../../utils/c010_auxiliary_bundle_prepare_v1.py)44–49、125–144行固定val cache ID、五个起点、每起点四个窗口和两个seed；[原生成源码](../../utils/c010_auxiliary_bundle_real_backend_v1.py)326–390行使用该选择器，并提交首窗0:30、后三窗各20:30，共60帧，cold_self_history。
3. [来源registry](../../logs/c010_val_fk_source_metadata_CPU_20261102/source_registry_v1.json)的clip及bvh_header.path把这些相同cache ID/索引映射到下表五个录制。[既有输入恢复元数据](../../logs/c010_e095_input_recovery_20261024/current_handoff_and_result_v1.json)绑定同一生成NPZ SHA、同一val motion manifest；所需20个索引均在其100份已恢复记录索引中。本轮只核对该来源声明和哈希链，不重做原payload恢复或认证。
4. 冻结train motion manifest的sample_count=38468、temporal_manifest_id与[train时间轴manifest](../../data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train/temporal_alignment_manifest.json)一致；后者417263字节，完整SHA `21be6786ca42277e11fa5aebb59e25a3a0406fd51a5ee78a12c910cab1061b42`，匹配先前明确冻结的期望值。416个录制ID和规范化motion路径均唯一，二者内部对应。
5. [原cold训练工厂](../../assets/c010_antithetic_pair_cold_v1.py)101–105行实例化loader_type='train'且要求38468窗；原backend192–200行把split路径指向绑定cache_root。既有正式完成记录已认证每组755更新；本轮没有重新认证payload或执行训练。

特别纠正前轮预选文件的用途：`source_00000_v1.json`等五份JSON实际是FK静态骨架/偏移元数据，不是逐窗时间轴。两个Wayne文件的SHA甚至相同，不能用它们的字节身份判断录制身份；本次用registry的录制名/路径、cache ID及索引链作判断。

## 二、五来源交集表

| 当前来源 | 生成输入val窗口索引 | 录制名 | train同录制ID/路径 | train中有同说话人 | 审阅暴露 |
|---|---|---|---|---|---|
| val_chain_00000 | 0–3 | 1_wayne_0_88_88 | 无 / 无 | 有，Wayne | 已开放、反复使用的开发来源 |
| val_chain_01000 | 1000–1003 | 1_wayne_0_99_99 | 无 / 无 | 有，Wayne | 同上 |
| val_chain_02000 | 2000–2003 | 2_scott_0_99_99 | 无 / 无 | 有，Scott | 同上 |
| val_chain_03000 | 3000–3003 | 3_solomon_0_97_97 | 无 / 无 | 有，Solomon | 同上 |
| val_chain_04000 | 4000–4003 | 4_lawrence_0_93_93 | 无 / 无 | 有，Lawrence | 同上 |

五个录制整体不在声明train集合中，因此在此规范来源映射下，无论其绝对帧起点为何，都不存在“同录制的已优化窗口”或“同录制另一时间段”的交集。无需为此打开新的val时间轴或重建绝对帧。实际提交60帧的窗内位置已由原源码明确，但其对应原BVH绝对帧区间本轮未重建，不把全局cache索引当作物理帧号。

完整机读表、12文件SHA与3源码绑定见[source_exposure_matrix.json](../../logs/c010_source_exposure_metadata_JSON_20261108_v1/source_exposure_matrix.json)。这5个录制、4个说话人和2个推理seed仍不是10个独立人群样本或多次训练重复。

## 三、这使归因改变了什么，尚不能推出什么

* **已解决的标签歧义：** 当前生成面板不是声明train中的已优化录制；“已见开发链”在这里主要表示研究者已经审阅。此前不能确认成员身份的UNKNOWN已在这个有限范围解除。不能再用“正式训练已经遍历全部train窗”推导“当前五段目标必然已被训练”。
* **泛化的适用范围收窄：** 是已覆盖说话人上的录制间迁移，尚无新人群结论。反复使用的开放val不再提供一次性独立确认。
* **不是曝光因果对照：** 未让同一目标在训练曝光开/关之间切换，仍没有隔离内容/难度、目标偏置、有限学习与自身历史条件。录制隔离不证明全部退化只来自泛化，也不使固定风险下降自动等价于生成质量。
* **身份认证不等于内容去重：** 未做不同文件名间的原始内容相似度审计；未审计所有上游预训练暴露，不能说模型谱系从未接触过任何同内容。没有扩大原数据/封存访问来追求该证书。
* **其它未知继续保留：** 旧记忆实验两条留出的完整源ID未从本轮合法小元数据得到，保持UNKNOWN，不据记忆成功排除目标或结构问题。历史neural最终RNG/flags仍UNKNOWN，自然度NOT_MEASURED、协调NOT_ESTABLISHED。

本轮的科学增量是明确当前负结果的来源支持集；没有新增优化/生成/风险/评分或动作质量观察。原数据、权重、SHA、STOP、claim、源码和默认推理均不变。

## 收束与唯一下一完整单元

来源成员身份单元已完成，不继续拆成绝对时间轴、原始内容扫描或新缓存准备。下一按[讨论v9综合问题](../../logs/c010_source_exposure_metadata_JSON_20261108_v1/next_causal_synthesis_v9_question.json)，把v8之后的E直接目标/实际曲率、三篇方法迁移缺口、Adam兼容性、已见/未见归因和本次来源支持集合并为一份因果讨论增量，明确哪些候选被削弱、哪些真实中介未测，并只选一个不重复且有判别力的下一问题。

选择前必须排重：当前I/AT已有有符号幅度读回和导数能量归因，不能重新以“统一少动”或缺方向为由重读同批结果；旧驻点/谱/梯度手术/记忆对照也不再排队。该综合只读既有工作台与绑定摘要，不运行模型、数组、旧suite或新评价，不把闭合的旧预算用于新训练。最终绑定见[final_state.json](../../logs/c010_source_exposure_metadata_JSON_20261108_v1/final_state.json)。
