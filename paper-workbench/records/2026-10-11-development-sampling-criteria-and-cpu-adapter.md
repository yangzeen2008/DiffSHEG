# 新四来源采样对照的预声明判据与CPU执行适配器

记录：R-2026-10-11-018；实验：E-176；决策：D-129。本轮本地CPU，模型/GPU/优化器调用均为0。

承接[E175输入包](2026-10-11-four-source-condition-bank-and-gt-alignment.md)，本轮把下一次“50步减为25步，节省多少采样时间、付出哪些动作细节代价”的对照变成了固定指标、调度和CPU适配代码。四来源仍为Wayne114、Scott104、Solomon81、Lawrence87；两种子144123/244123，16窗、184可见帧与180提交帧，原batch4、自身生成历史、无后处理。

## 完成与仍待完成

| 项目 | 当前证据 |
|---|---|
| 多指标评分与工程判据 | 纯NumPy实现及17组合成控制通过；尚无新模型质量结果 |
| 参考与计时调度 | 合成适配器及41项控制通过；参考6600调用/33批量窗/2批量链，单计时8500/51/3 |
| 输入绑定与实际CPU加载 | 22项契约控制、默认无数组导入、真实执行拒绝；修正后所属CPU加载0.953秒，观测所属树峰值72,388,608 B（69.0MiB），清理确认 |
| 真实GPU准入验证器 | v1明确未实现；执行标志在读协议/导入runtime/写输出前拒绝 |
| 新来源GPU成本、停止证明、双50参考 | 尚未产生，v6 execution_ready=false；9个假想作业未派发 |
| 正式感知或统计非劣界限 | NOT_SET；工程零容许退化不替代该界限 |

## 为什么固定这些判据

评分保留姿态all/arm/finger/左右手指的SO(3) RMS、严格PCK(theta<0.5rad)、p95与max；脸部全51/上脸/嘴颌/jawOpen/眉毛原系数误差；旋转和脸部速度、jerk代理、局部幅度，以及接缝/段内动态。角速度为局部SO(3)旋转增量，jerk为其二阶差分代理，不是协变物理jerk。逐源、逐种子、full/first30/later150分别计算，跨来源差分stencil为0。RMS按真实平方和与支持重建，p95从当前原值计算，不能平均单片p95或合并分段导数当全序列。

**formal margin保持NOT_SET。** 本轮预声明的STRICT_ZERO_OBSERVED_COMPONENT_DEGRADATION是一个保守的有限来源工程规则：未承诺容许任何已观察到的指标退化，不从E173六片结果或E175输入身份容差拟合数值阈值。支持充分的误差/动态匹配误差/绝对GT活动偏离要求25不高于50，PCK不降低；每个来源的固定双种子距离不能收缩。它是描述性收缩护栏，不能说距离更大就更自然，或代表总体多样性。raw speed/jerk/amplitude没有单独的“越小越好”方向。

工程筛选必须显式调用，不写回默认报告、不自动晋升模型或推理默认；全部逐源种子阶段检查保留，池化平均改善不能抵消一项失败。数值比较不加让步epsilon，nextafter一级退化也会拒绝，因此FAIL只表示这套严格工程检查有观察到退化，不等于感知显著性。GT或基线分母接近0只让描述性ratio为null，绝对活动偏离仍受保护；首30帧无接缝为NOT_APPLICABLE，正支持缺值为错误。质量核心有90个面板、45个配对及12个GT控制，双种子响应仅逐来源描述；这些数量不是独立样本数。合成负控验证低jerk的动作塌缩、单来源退化、错误history、符号零、SO(3)非交换/Pi、真实支持和未设置正式界限。

## 调度、来源与停止边界

新runtime不能调用旧E172固定旧来源/旧archive/9900调用入口；本地调度使用新来源而不改旧全局shape。参考模式只有50暖场和两种子完整50链。计时模式先做本seed的50暖场+完整参考位级重放门（3400），通过前不允许25暖场；随后每个被测solver先自己的cold暖场，再自己的16窗链。被测50在AB和BA顺序中均再次对照参考，防止25之后的状态漂移。

冷启动没有GT前缀；后窗仅取同solver、同seed、同chain前窗10:30作为20帧history，当前0:20须bitwise保留。首窗提交0:30，后窗20:30，末4lookahead弃用。每窗重新seed_base+wi，不把暖场输出复用成链首。模型参数与buffer前后全state必须保持，backend清理结束仍不代表父进程所属树清理或科学完成。

v6保留ABBA/BAAB测量顺序和重复交错种子、6600+8×8500=74600算术。3400门调用永远先50，平衡测量顺序不能消除热状态和机器漂移。每次重复与失败都需保留，不能挑最快或成功重复；未来相同seed/solver跨重复的位级一致性须另外核验。900秒/10000调用/2GiB allocated/8GiB所属RSS/32MiB导出仍为提案上限，尚未证明新来源可在该预算内完成。

默认CLI只读JSON与流式文件摘要，不导入NumPy/Torch、不解码输入或输出。显式CPU加载使用已审核E175 NPZ，16个数组schema和physical audit与E175内容卡精确一致；不读取新的预测或权重。父监督采用E175已经验证的所属进程控制，结合nonce/PID、输入/源码/协议前后绑定、完成与资源退出证明，独占发布sibling CPU completion。60秒从入口元数据阶段起计，1GiB RSS是所属worker树轮询停止范围，不能称父metadata进程或OS硬分配上限；32MiB包括所属导出与父完成封存。输入和GT加载不是新动画生成或质量评估。

旧训练数据已受GT开发审计，四片不获得未训练、盲验证、heldout或独立会话资格；旧cache保存时facial身份与全LMDB摘要缺口保留。VJP科学FAIL/完整0/2与训练NO-GO保持，正式论文正文和所有旧实验记录受3,760项起始保护。

本轮实际CPU加载共两次，每次仅一个所属作业且没有自动重试：第一次worker成功、所属树清理确认，但父入口把Windows虚拟环境启动器PID当作实际Python worker PID，完成发布前保守拒绝。首次原始日志、协议、源码精确快照和20项先行控制保留；修正为nonce加所属PID/create-time清单身份核验并增加两个负控后，protocol v2与第二次CPU入口完整通过。质量核心、调度、E175输入与工程判据未调整，未按数据结果降门或择最快采样；上述秒数只描述修正后的CPU输入加载，不能当模型采样加速结果。见[首次问题与保留](../../logs/e176_development_sampling_preparation_20261011/first_entry_failure_note_v1.json)。

## D-129和下一项

完成的是CPU指标、显式工程判据、参考/计时调度、实际输入适配及负控。下一项实现当前目标与来源成本的准入验证器并先做CPU负控，再取得有界的当前GPU设备/所属停止/新来源成本证据；完整双种子50参考独立封存后才能计时对照。当前真实GPU verifier仍未实现，服务器此轮无需开启，不自动训练、派发9作业或读取封存/保留输出。

证据：[冻结协议](../../logs/e176_development_sampling_preparation_20261011/protocol_v2.json)、[判据与依据](../../logs/e176_development_sampling_preparation_20261011/quality_criteria_v2.json)、[前瞻v6](../../logs/e176_development_sampling_preparation_20261011/prospective_sampling_study_v6.json)、[契约控制](../../logs/e176_development_sampling_preparation_20261011/contract_controls_receipt_v2.json)、[质量控制](../../logs/e176_development_sampling_preparation_20261011/quality_controls_receipt_v1.json)、[调度控制](../../logs/e176_development_sampling_preparation_20261011/runtime_controls_receipt_v1.json)、[独立源审阅](../../logs/e176_development_sampling_preparation_20261011/source_review_v1.json)、[实际CPU入口](../../logs/e176_development_sampling_preparation_20261011/actual_cpu_adapter_entry_receipt_v2.json)、[父完成与清理封存](../../logs/e176_development_sampling_preparation_20261011/cpu_adapter_completion_v2.json)。
