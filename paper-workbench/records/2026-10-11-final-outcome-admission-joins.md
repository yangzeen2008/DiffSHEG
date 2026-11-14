# 最终监督结果与采样准入关联

记录：R-2026-10-11-025；实验：E-183；决策：D-136。承接[E182生产时钟接入](2026-10-11-production-qpc-clock-integration.md)，完成外层最终监督结果与生产者、复核器及文件准入的关联。**8组349项新CPU检查一次全部通过，44份冻结来源前后不变，完整生产集群严格包含29份源码。真实原生执行、GPU查询、模型调用和参数更新均为0。**

## 解决的具体问题

生产者先写出PASS证明，外层随后可能因截止时间、退出码、残留进程或发布失败而拒绝。如果撤销文件又失败，目录里仍可能留下PASS字节。后续采样现在必须先验证外层最终监督结果，再读取请求或证明；返回许可或发布复核前再次复核。外层缺失、失败或变化都使当前链失效。

最终结果绑定原始暂停子进程的PID、出生时间、父进程、实际exe和首次原始时钟样本；生产证明的owner必须是该原始子进程，不能替换成内部worker。独立复核记录同样关联原始复核进程。生产者和复核器从独占创建时的fstat保留文件身份，外层核对原始inode及当前字节；同字节外来替换也被拒绝。

完整源码清单不接受删项、子集、乱序或额外来源。清单由调用者传入冻结字节绑定并沿所属环境继承；入口、完成及发布前都复核。纯结构验证保持其用途，文件准入另要求实际最终回执。CPU夹具的PASS不能成为实际采样许可。

## 与论文主题的关系

论文需要在共同物理帧和关闭后处理的条件下，比较纯模型质量与实际计算成本。本轮使下一次成本测量能够证明：输入与代码未漂移，计算在原预算内完成，原进程及全部Job成员已经退出，记录确实来自该次执行。它提供执行可信性，尚未增加模型质量或加速比证据。

当前没有新采样耗时、质量指标或梯度等价结果。旧VJP数值失败、完整参考0/2、formal margin `NOT_SET`和训练`NO-GO`保持。后续优先取得一次受限cold200真实成本，再决定完整RK4/50参考是否可执行；不能把此次349项工程检查作为论文模型收益。

## 当前实现与有效检查

| 模块与新控制 | 检查数 | 关键内容 |
|---|---:|---|
| [最终结果契约v1](../../assets/development_sampling_final_outcome_v1.py) | 38 | 闭集seal、原生六API事实、原始进程与原始文件身份、完整29来源、残留PASS拒绝 |
| [外层执行器v3](../../assets/development_sampling_qpc_dispatch_v3.py) | 33 | 原句柄/Job、退出码、最终回执、完整清单、校验编码耗时进入原deadline |
| [停止生产者v7](../../assets/probe_development_sampling_owned_stop_v7.py) | 44 | target最终结果先于请求/证明读取，原异常与次级撤销错误保留 |
| [目标生产者v7](../../assets/probe_development_sampling_target_v7.py) | 16 | 原始创建身份导出，设备查询之前继承所属Guard与完整清单 |
| [成本生产者v7](../../assets/probe_development_sampling_source_cost_v7.py) | 67 | 请求读取推迟至前门权威验证，受限200成本协议与发布身份关联 |
| [完整准入v7](../../assets/development_sampling_admission_v7.py) | 82 | 四生产结果与完整独立复核结果关联，读取前拒绝、返回前复核 |
| [受限前门v7](../../assets/development_sampling_preprobe_v7.py) | 39 | 三生产结果及前门复核结果关联，仅导出回执字节绑定以控制体积 |
| [独立复核器v7](../../assets/review_development_sampling_proofs_v7.py) | 30 | 原始文件身份、原异常保留、同字节替换拒绝与最终结果导出 |
| 合计 | **349** | **本轮8个新控制进程，未累加历史检查** |

[一次CPU执行回执](../../logs/e183_final_outcome_admission_20261011/cpu_controls_receipt_v1.json)绑定八组原始stdout/stderr、测试及前后冻结来源。[完整29源码集群](../../logs/e183_final_outcome_admission_20261011/source_cluster_manifest_v1.json)包含当前生产模块、冻结时钟/Job/共享元数据、基础条件协议和模型源码白名单；只核对源码字节，没有导入真实推理包或读取权重/数组。

CPU工作器阻止真实子进程、原生QPC/Job符号及真实推理包导入。允许的两份临时class/pass字节夹具仍仅用于私有源码加载检查。fixture最终结果采用独立状态，实际文件准入必须拒绝它。

## 独立审阅与计时边界

独立审阅在消费控制前发现原生身份tuple与JSON list的比较差异，以及最终计时样本早于纯校验/编码的缺口。两处在未消费的新版本中修复，随后一次运行349项全部通过。[独立源码与原始控制复核](../../logs/e183_final_outcome_admission_20261011/source_independent_review_v1.json)核对当前来源、全部原始结果、4830个受保护历史路径及正文哈希。

回执准备的JSON编码、闭集校验和大小检查受原Guard约束，之后取得最后原生样本。最终seal自身的有界序列化、写入、flush/fsync明确排除在该最后观测之外，其固定256KiB额度提前计入聚合导出上限；写入失败没有可用最终seal，后续不能放行。关键原生样本最多256行；成功热循环样本核验并计数，不能声称全部导出。

原cold200预算保持900秒、200次fieldcall、2GiB CUDA allocated、8GiB host RSS和32MiB导出；UTC300秒TTL独立验证。wall门仍为delta≥2F且100delta≤201F，执行与清理总门为100delta≤401F；清理固定实际stop+2F。不续期、不放宽、不重试已消费链。

## 下一次实际执行前置条件

[实际入口要求](../../logs/e183_final_outcome_admission_20261011/fresh_actual_entry_requirements_v1.json)保存六阶段依赖和固定资源门，`execution_ready=false`、实际链未验证。下一次必须新鲜现场请求、目标与TTL，使用未消费的所属输出和严格原生QPC/Job事实；在target、wall、RSS及前门独立复核成功后，才能安排一次cold200；完整准入还要求source_cost和完整独立复核的最终结果。

本轮canonical GPU证明目录保持空，E180原拒绝和E182原失败历史不改。正式正文仍为88504字节，SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`。封存输出、默认推理和训练状态未改变。
