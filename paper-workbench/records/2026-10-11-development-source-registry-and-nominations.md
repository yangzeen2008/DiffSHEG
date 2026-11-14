# 开发来源登记与额外连续生成覆盖提名

记录：R-2026-10-11-016；实验：E-174；决策：D-127。承接[E173六来源质量/成本汇总](2026-10-11-e9-six-source-cpu-quality-summary.md)。**本轮在本地CPU完成来源登记与独立复核，未生成新动画：全部416个原train片段已做过GT几何审计，因此旧“排除任何已消费开发支持”的规则下候选为0。另在明确修订研究范围后，按固定元数据哈希规则提名四个追加连续生成覆盖片段；它们仍是训练数据、已做GT审计，不是未检查/未训练/盲验证数据，也尚未准备条件包或执行。**

## 与论文的关系和当前结论

E173回答的是积分步数降低时的采样成本与动作质量权衡。本轮补齐其数据使用历史，防止把同一原片、同一物理帧区间或不同探针的重复使用计为新独立证据。它不提供新的质量提升结果，不改变25步仍为效率候选的结论，也没有解决VJP训练支线科学FAIL/完整0/2或打开正式训练。

按已经冻结的v2规则排除所有已消费开发支持，余量为**0**。证据是原train temporal manifest与已完成旋转分支审计的manifest_id、416/416片和396330个15fps帧精确连接；原审计遍历各片[0,target_frames)的GT。不能为了选择四片把这一消费历史改成不存在。

D-127将后续目的改为“扩大同四位说话人的训练集连续生成开发覆盖”。提名只要求在本轮有限协议目录及已记录使用中未被明确命名，保守排除既有来源、保留池和无法判明消费状态的提及；这不是恢复未检查资格。全历史仍有缺口，训练消费缺少逐窗trace，原录制会话独立性亦未建立。原封存输出仍不读取。

## 来源与物理支持

| 项目 | 本轮核验结果 |
|---|---:|
| 原train来源/说话人 | 416片；4位说话人各104片 |
| train缓存窗口 | 38468个34帧窗；stride10；15fps |
| 全量GT几何审计 | 416/416片，396330帧 |
| 冻结的旧protocol/selection JSON目录 | 128份 |
| 目录明确提及的train片 | 142片；提及不等于实际消费 |
| 补入本地小包数字索引后保守排除 | 143片 |
| 修订范围下仅元数据合格集合 | 273片；speaker0/1/2/3分别69/68/68/68 |
| 已记录实际消费子集 | 118条事件、116个不同原片；不是完整历史 |
| 全部开发消费均排除的旧规则候选 | 0 |

缓存先取整秒长度15×floor(target_frames/15)，再按floor((长度−34)/10)+1构窗。22片发生尾部整秒截断；直接用target_frames会错误得到38489，而不是实际38468。构建日志的416个源顺序、每片计数和总数均与当前manifest一致。索引必须落在同一原片，不能把跨片相邻缓存行当连续运动。

旧六片的物理评价区间均为aligned source frame15 **[100,280)**，可见GT/条件跨度为**[100,284)**。这些是15fps对齐坐标，不是原120fps BVH行号。首窗无历史时提交30帧，随后15窗各提交10帧，合计180；184帧条件包含末端4帧lookahead。普通窗口20:30标签、conditioned1..15标签和cold-start joined180分别保存，不套用同一个长度公式。条件跨度本身不能证明模型曾看到对应GT历史前缀。

118条已记录事件包括E100四链、E102的56新片、E114的12片、E127的40片和E148/E149接到E172/E169的六片。类别是112条feature/label探针与6条完整运动质量来源记录；这些类别不意味着前者从未生成运动。它们只是本轮有完整规范化证据的子集，其他已命名探针/准备/保留和未知使用仍以保守排除及范围说明保护。

同源跨事件去重后，条件帧计数由57264降为56896，标签/评分帧计数由23120降为22820。E149的两片复用了E127中对应原片及物理支持；不能把探针复用称为新的独立样本。各使用维度仍分开，几何审计覆盖、模型训练集归属、特征标签分析和连续生成质量不会相加成样本数。

消费状态按实际完成证据而非仅selection名称判断：E127的8个check原模型闭环已完成，输入门拒绝的是后续修正历史反事实（0次）；E132四个check因fit失败未消费，E144四个reserved_check未消费，两组仍保留且排除提名。prepared、合成fixture和E167资源停止后的未知完整支持不升级成已完成生成。

## 固定的四个元数据提名

先冻结上述合格元数据集合，再在每位speaker内取SHA256(UTF8(E174|clip_id))最小项，哈希相同按clip_id排序；没有查看这些提名的新预测或质量结果。

| 原片 | speaker零起始 | 缓存窗索引含两端 | 全片缓存窗数 | 状态 |
|---|---:|---:|---:|---|
| 1_wayne_0_114_114 | 0 | 1201–1216 | 81 | 提名，条件包未准备/执行未就绪 |
| 2_scott_0_104_104 | 1 | 9314–9329 | 87 | 提名，条件包未准备/执行未就绪 |
| 3_solomon_0_81_81 | 2 | 27231–27246 | 99 | 提名，条件包未准备/执行未就绪 |
| 4_lawrence_0_87_87 | 3 | 38343–38358 | 135 | 提名，条件包未准备/执行未就绪 |

四片均取片内local窗10..25，条件[100,284)，冷启动提交[100,280)。这是四条元数据提名，不是已就绪的四条推理链；没有自动替换规则，也没有赋予独立speaker/session、未训练或heldout泛化资格。

本地HuBERT训练文件名精确覆盖00000.npy..38467.npy，无缺/额外，stat均非空；提名所需64文件存在。此轮只核对文件名/stat，没有读NPY头、数组内容、LMDB内容、音频、运动或模型权重。缓存文件stat及manifest不能代替内容身份、dtype/shape/finite/GT对齐和完整条件包核验。

## 执行证据和后续

核心18项有价值合成CPU检查和独立20项检查通过。默认CLI只校验身份，不出版输出；唯一实际registry构建使用v2 adapter，父入口3.125秒，182→184输入绑定修订发生在实际构建之前。实际报告1,815,741 B；独立用整数帧集合重做区间、原日志重建索引并重做哈希排序，没有调用生产核心构造期望。190绑定前后相同，55,655整数、20元数据浮点、9,077字符串、3,411布尔字段检查通过；这些是校验数量，不是独立统计样本。另有195绑定的来源范围/保留池审阅，issues为空。

目录检查helper首轮遇到顶层list的可选experiment字段读取错误，未出版库存报告；v1与明确错误摘要保留，v2只补dict/list元数据适配。随后构建前审阅补入独立inventory的两份源码绑定及出版前源码复验，保留v1默认验证证据；实际构建唯一一次成功，未重跑模型或修改原质量结果。第一份来源inventory也保留其未出版的错误路径预检说明。

**下一项仅CPU：为四条固定提名准备有界条件缓存提取及物理GT对齐核验。** 拟核对64个train条目和64个已有HuBERT窗的身份、speaker、dtype/shape/finite、相邻重叠及共享统计，形成独占输入包和完成凭据。当前这一reader尚未实现，条件bank内容和原始物理GT未获准入；不自动跳到推理。前瞻v3保留v2的两种子、4次/seed测量顺序平衡及50先行未计时身份门；6600+8×8500=74600次、9个未来作业仍仅规划，margin和新wall成本未就绪，无自动派发。训练NO-GO、sealed/reserved保护、默认和正式正文保持。

## 证据入口

- [纯元数据核心](../../assets/development_source_registry_v1.py)、[18项检查](../../tests/regression/development_source_registry_v1_checks.py)、[绑定检查凭据](../../logs/e174_development_source_registry_20261011/core_controls_receipt_v1.json)。
- [冻结128份目录](../../logs/e174_development_source_registry_20261011/metadata_catalog_v1.json)、[目录提及库存](../../logs/e174_development_source_registry_20261011/catalog_mention_inventory_v1.json)、[58项来源历史盘点](../../logs/e174_development_source_registry_20261011/inventory_v1.json)、[独立train元数据盘点](../../logs/e174_development_source_registry_20261011/independent_train_metadata_inventory_v1.json)。
- [实际来源报告](../../bvh_output/root_motion_validation/development_source_registry_cpu_v1/development_source_registry.json)、[完成封印](../../bvh_output/root_motion_validation/development_source_registry_cpu_v1/registry_completion.json)、[唯一实际入口](../../logs/e174_development_source_registry_20261011/registry_entry_receipt_v1.json)、[默认只验证v2](../../logs/e174_development_source_registry_20261011/default_cli_receipt_v2.json)。
- [独立逐字段复核](../../logs/e174_development_source_registry_20261011/independent_registry_review_v1.json)、[来源范围和保留池审阅](../../logs/e174_development_source_registry_20261011/source_scope_review_v1.json)、[修订前瞻v3](../../logs/e174_development_source_registry_20261011/prospective_sampling_study_v3.json)。
- [旧证据保护基线](../../logs/e174_development_source_registry_20261011/preservation_baseline_v1.json)、[目录helper未出版失败记录](../../logs/e174_development_source_registry_20261011/catalog_inspector_failure_note_v1.json)。本轮开始核对3638条已有路径并保存基线，最终封存会再次核对。
