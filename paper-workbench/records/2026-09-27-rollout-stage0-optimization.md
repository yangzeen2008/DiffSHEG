# E155：阶段0诊断开销优化与完整CPU等价检查

- 记录：R-2026-09-27-012；决策：D-102。
- 状态：`CPU_IMPLEMENTATION_VERIFIED_REMOTE_NOT_ADMITTED`。
- 本轮交付三个实现文件、三组回归测试和可回读证据。没有连接服务器、加载研究权重或运行GPU；优化器更新为0。
- E154真实覆盖仍为3/8。本轮八格是CPU合成网络测试，不能补记成另外五例真实执行。

## 已落实的改动

1. [优化滚动与实际拼接归属检查](../../utils/rollout_stage0_optimized.py)：完整保留原RK4/50、随机种子、自身历史反馈和checkpoint方式，只暴露实际送入`torch.cat`的四个片段。把原检查拆为“实际提交片段→实际cat输入”和“实际cat输入→所属完整输出”两段Jacobian检查，每例额外网络重算从1200降到0。错切、重排、detach和仅数值相同的假片段仍被拒绝。
2. [梯度缓存与阶段日志](../../utils/rollout_stage0_optimized_runtime.py)：存梯度时缓存每个参数的float64平方范数；45组比较保留原点积、累加顺序、None/连接零语义和存储上限。阶段JSONL逐条flush，绑定协议、案例、累计调用数与哈希链；写入失败立即退出，截断/篡改被拒绝，最终head必须另存才能检测完整尾行删除。
3. [完整案例评估组件](../../assets/evaluate_v5_rollout_stage0_optimized.py)：保留原CFM两项、八项独立终点梯度、历史反传探针及普通/可微输出对照；新增阶段耗时、实际入口历史保存、完整Adam与执行状态核验。报告复制案例字典，并绑定生成数组内容、协议和日志head，保存时拒绝身份错配、覆盖和路径越界。只有状态核验成功才有有效案例报告。

它是供后续执行器接入的组件，没有检查点加载器、远程启动CLI或训练步。未把候选替换进原冻结执行器；E154原68份源码、输入/配置/统计及协议仍通过原验证器。

## 等价性与失败路径验证

使用Python 3.9.13、PyTorch 2.1.0+cu121、NumPy 1.26.4，强制CPU单线程；仅读取配置文本。网络是带BN/dropout与历史依赖的四个标量参数合成网络，数据全合成。

完整比较2个合成来源×2种子×冷启动/自身历史共8格。每格实际执行完整RK4/50，旧版与新版：

- 提交输出逐元素相同；自身历史入口20帧与对应冷启动首窗10:30逐元素相同，共同物理30帧亦相同。
- 十项参数梯度逐值相同，共直接比较320个标量梯度元素；十项分量报告、45组对比、loss、支持区域、指标和历史梯度报告完全相同。
- 模型/Adam/BN、模式、Python/NumPy/Torch随机状态及参数`.grad`保持；每例20条阶段记录可按最终head回读。
- 四例自身历史的真实生成入口已保存并绑定hash，后续可据此独立复算完整接缝指标。此改动不会追补E154旧报告未保存的历史。

| 分支 | 原版field calls | 新版field calls | 每例减少 |
|---|---:|---:|---:|
| 冷启动 | 9800 | 8600 | 1200 |
| 自身历史 | 10200 | 9000 | 1200 |
| 完整8格合计 | 80000 | 70400 | 9600（12%） |

以上计数不含每例一次batch4的CFM前向，CFM分支未删减。**12%是网络调用量降幅，不是GPU墙钟加速结论。** 范数缓存减少了CPU归约，实际收益尚需独立计时。

共42个不同测试方法通过：新增27个，原冻结协议15个。分批运行如下，不能把单测内8个组合另当8个方法计数：

```powershell
.\.venv\Scripts\python.exe -m unittest tests.regression.rollout_stage0_optimized_checks tests.regression.rollout_stage0_optimized_runtime_checks tests.regression.rollout_stage0_protocol_checks -v
# 35项，11.521秒

.\.venv\Scripts\python.exe -m tests.regression.rollout_stage0_optimized_executor_checks --evidence-out <一个尚不存在的新目录> -v
# 首次完整集成6项，188.683秒；源码快照随证据保存

.\.venv\Scripts\python.exe -m unittest tests.regression.rollout_stage0_optimized_executor_checks.OptimizedExecutorChecks.test_filtered_or_duplicate_case_evidence_cannot_claim_full_coverage -v
# 随后新增的覆盖状态判定1项，0.038秒；未重跑模型
```

审查发现并已修复：协议与日志可能错配、同形状数组可能误存、案例字典别名可改变报告身份，以及过滤运行可能误报完整PASS。现在过滤/重复/缺格运行只报`PARTIAL_SYNTHETIC_COVERAGE`。最后这项仅修改证据状态判定及其测试，完整模型差分所用评估器未再改变；当前整组集成包含7个方法。

失败路径还覆盖：缺Adam状态、非整数step、参数组不完整、已有`.grad`、状态意外改变、日志写入失败、错历史、已有文件、目录越界及数组写到一半。失败不产生有效完成报告。

## 可复核证据及边界

- [完整CPU差分摘要](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_optimization_v1/cpu_equivalence.json)。
- [源码/证据清单与回读结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_optimization_v1/candidate_manifest.json)：绑定6个新源码文件及合成输出、基线、日志、执行时测试快照；8份保存结果、4份入口历史与160条日志回读通过。原协议SHA仍为`646343905eaf343b20d3934925417fdcb1ed3f071da01cd5c48e2cd8bc6f2309`，68份旧源码保持。
- [回读封装脚本](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_optimization_v1/seal_cpu_evidence.py)：不加载模型；生成清单时拒绝覆盖已有清单。
- [原始GPU执行结果](2026-09-27-rollout-stage0-remote.md)：仍为3/8、3600秒停止、0更新。

合成网络只有四个参数，不能证明真实CUDA大模型的全部参数梯度、吞吐或显存。原始梯度在测试时直接比较，但未归档为可独立重放向量；保存后的回读只核验报告与数组。状态hash不能替代独立恢复未保存的模型/Adam张量。`whole_case`不含外围状态hash和落盘时间，未来必须同时报告worker/parent端到端耗时。CUDA峰值字段属于进程累计观测，不能默认为每个案例独立峰值。

## 下一项：先做小预算真实成本对照

已写成[机器可读的GPU成本对照提案](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_optimization_v1/gpu_cost_probe_proposal.json)，状态明确为提案，尚无可执行远程协议或启动器。

最小对照选已有Scott/144123/self-history：只构建一次完整checkpoint图（1000 calls），同一保留图上测新探针（0）和旧探针（1200），总上限2200 calls、600秒父进程硬上限，沿用旧内存界限、单进程、0更新。对照已存输出、精确局部梯度mask、模型/完整Adam/RNG身份，并保存实际入口历史和日志head。它不含CFM与八项终点VJP，也不计为完整阶段0案例。

先把这个提案落实为有身份校验、硬停止及独立复核的隔离执行包；通过局部真实对照后，再设计一例完整新执行器对照，测包括hash/保存的全程成本。v1没保存原始参数梯度，真实复跑只能对照旧输出和梯度摘要，不能写成旧新原始梯度逐值相同。之后才按实测审查完整8例的排程与聚合预算。

旧三例八项终点反向占整例约76%–77%，新版8例仍有51200次终点梯度重算。现阶段没有证据承诺8例可在1小时完成；不自动复制进程扩大8GiB梯度bank/32GiB RSS，也不采用尚未通过等价门槛的batched VJP。科学目标、训练权重与辅助频率均未改变，训练质量准入仍未获得。
