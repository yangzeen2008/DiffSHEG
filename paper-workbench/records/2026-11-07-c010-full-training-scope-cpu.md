# C-010 独立完整训练作用域与原完整循环适配：CPU准备

2026-11-07。本轮只完成上次唯一当前步骤：建立各五轮训练专用的作用域、API额度、精确epoch文件权限与绝对截止适配。原零更新和最小更新角色、已消费身份、历史STOP均保持。没有执行完整训练，没有读取模型／数组内容，没有导入Torch或查询GPU；本轮真实前向／VJP／参数更新／生成／评分均为0。

## 实现及原代码复用

新增 `assets/c010_antithetic_full_training_services_v1.py`：独立full-training schema和lease，每组固定3010根前向／3010 VJP、755次原clip和Adam、5次e010–e014保存；需要另行正式启动绑定，不接受旧零更新／最小更新grant，不把原角色扩权。Adam构造只许一次，VJP限于当前双分支，更新只许原完整累积边界，epoch保存必须干净且按顺序，保存完成才允许进入下一epoch。异常后消耗尝试，不准原地重试。

新增 `assets/c010_antithetic_full_training_port_v1.py`：使用已真实通过的 `ClosedSourceV4Factory`，只包住原 `DisabledLearningBackend._train_restored_arm`、原配对微批／clip／Adam／checkpoint；未改原抽样、数学、九项目标、顺序、尾批权重、BN或序列化。原完整loop无需重新开发或重复数值研究。

原loop在冷恢复后再次调用stage_start。新budget从角色发行时的绝对截止开始，将以后每次stage_start夹到既有截止及owner总截止，不能为恢复耗时重新加2700秒。这里只完成worker侧budget适配；完整owner监督同一发行截止的接线仍待完成。

研究载荷只可写当前stage子树 `evidence/learning/<当前组>/e010.tar` 至 `e014.tar` 及各自`.partial`。精确路径检查同时覆盖open和rename／truncate／删除／元数据变更；原独占partial发布及已发布只读保护保留。其它组、额外epoch、额外数组、生成／评分目录均拒绝。Python审计不是操作系统沙箱。

## 本轮验证范围

8组新增CPU控制检查通过，均为手工计数／假API或路径声明，不是神经网络或真实训练：

- 初始6组：独立schema／正式启动门／精确额度；5个当前epoch文件；恢复和重复stage_start不延长截止；1505微批／3010次假grad／755次假clip和Adam／5次假保存的控制节拍；未保存上epoch不得进入下epoch；已有3次完成后第4次模拟部分更新失败保持且不可重试。
- 第7组独立增量：第6次Python Adam已返回，但模拟随后CUDA同步失败。API返回6、native完成5、possible_partial_step=true；actual_updates_certified=null，不能用Python返回或完成前缀声称第6次更新安全。
- 第8组仅验证强化后的mutation路径：合法partial到当前epoch可发布，4种越权目标拒绝，已发布文件的4类变更拒绝；未安装审计钩子、未实际改变这些文件。

后两组没有重跑前面套件，mutation修改不影响先前API／截止控制；原抽样／BN／累积数值研究、v5、最小更新和旧CPU套件均未重跑。公开启动入口仍关闭，未创建正式context、grant、owner或claim，完整真实root不存在。

## 来源、资源与证据边界

51份旧运行源码和上次3份元数据绑定逐字节保持；两个新运行模块加入后为53份候选运行来源，三个fixture另存绑定。声明编译通过。这些是候选来源，不是已发行运行身份。

原总10800秒、各组2700秒、评价4200秒、RSS16 GiB、CUDA allocated10／reserved11 GiB、family32 GiB、单checkpoint3 GiB均保持。每组local budget不是跨组共享32 GiB额度证明；共享quota和完整监督必须由后续owner落实。不会把10个3 GiB文件加partial可能超32 GiB的情形算作通过，也不扩大容量。评价旧noncheckpoint2 GiB／cache512 MiB等更严子限和48 GiB启动可用空间候选门保持。

原科学设计仍为I／AT各5轮／755更新、训练6020根前向和VJP／1510更新，完整评价24768根前向、五核心及2890成本门。8组控制通过仅减少完整训练作用域、epoch权限、截止和更新认证语义的不确定性，**没有新增关于AT是否改善抖动／幅度／姿态／表情／协调的质量证据**。

下一只接独立评价context／manifest／all30解锁／CPU评分子入口：隔离评价IO子树及只读端点，在CPU评分等待期间刷新真实主worker遥测，各子段夹到原评价4200秒与owner截止；随后接完整owner／共享quota／完成绑定。只验证新增必要交接，不重跑本轮8组或旧接口，不加模型smoke或新短质量面板。具体工件与必要准入齐全后，正式10800秒完整对照仍须明确启动授权。用户的按证据有条件训练许可保持，不恢复永久禁训。

证据：[未激活作用域合同](../../logs/c010_antithetic_full_training_scope_CPU_20261107_v1/scope_contract_v1.json) · [53候选来源及原来源保持](../../logs/c010_antithetic_full_training_scope_CPU_20261107_v1/preserved_bindings_v1.json) · [初始6组](../../logs/c010_antithetic_full_training_scope_CPU_20261107_v1/result_v1.json) · [异步完成差异](../../logs/c010_antithetic_full_training_scope_CPU_20261107_v1/async_completion_delta_v1.json) · [精确mutation增量](../../logs/c010_antithetic_full_training_scope_CPU_20261107_v1/mutation_delta_v1.json) · [准备范围](../../logs/c010_antithetic_full_training_scope_CPU_20261107_v1/plan_v1.json)
