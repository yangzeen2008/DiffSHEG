# 完整自身历史采样对照执行器的 CPU 准备

记录：R-2026-10-11-027；实验：E-185；决策：D-138。承接[E184真实 cold200成本](2026-10-11-development-sampling-cold200-actual-cost.md)，完成单作业reference/timing调度、完整自身历史后端接口、durable journal与准入/执行期限的**CPU准备**。当前有效4组108项控制全部通过、独立源码复核通过；真实GPU、原生API、模型调用与参数更新均为0。**源码和夹具准备不等于实际执行器就绪，真实factory保持拒绝，actual entry尚未接通。**

## 实际 CPU 覆盖与失败保留

| 当前检查组 | 实际案例数 | 本轮执行来源 |
|---|---:|---|
| `development_sampling_job_support_v1_checks.py` | 35 | v3已通过，原回执复用 |
| `development_sampling_full_backend_v1_checks.py` | 11 | v3已通过，原回执复用 |
| `development_sampling_single_job_v1_checks.py` | 9 | v3已通过，原回执复用 |
| `development_sampling_job_admission_v2_checks.py` | 53 | fresh v2一次执行通过 |

当前有效覆盖为55项先前通过且源码未变的控制，加上53项新v2准入控制；没有把未改的检查组重新执行。之前两次CPU driver在标准库导入阶段失败，各进入0个unittest案例，记录保持；之后v3实际进入100项、1项FAIL，其余通过。删除来源文件custody仍被接受的负控缺口，已在新admission v2明确source_file_bindings及原QPC floor检查后一次重新验证；旧v1失败和旧回执均保留，未覆盖为PASS。

[当前控制回执](../../logs/e185_full_sampling_executor_preparation_20261011/cpu_controls_receipt_v4.json)、[当前源码集群](../../logs/e185_full_sampling_executor_preparation_20261011/source_cluster_manifest_v4.json)、[CPU协议](../../logs/e185_full_sampling_executor_preparation_20261011/protocol_v4.json)与[独立源码复核](../../logs/e185_full_sampling_executor_preparation_20261011/source_independent_review_v1.json)分别绑定实际覆盖和当前43个来源。当前回执SHA256为`78dfcc8cc6fc000cd0d0cc68d27ed6da5019654219dcf9190047187ba1f8d91c`，集群SHA256为`fb991f048e1bc46c7bf4f11f02c48c958b6b1eb3ed0a78a069e50c5dcad57b2f`。保留[第一次driver导入失败](../../logs/e185_full_sampling_executor_preparation_20261011/cpu_driver_import_failure_v1.json)、[第二次driver导入失败](../../logs/e185_full_sampling_executor_preparation_20261011/cpu_driver_import_failure_v2.json)与[v3失败回执](../../logs/e185_full_sampling_executor_preparation_20261011/cpu_controls_receipt_v3.json)。

## 已补齐的接口及执行边界

冻结runtime调度不改：reference为双种子RK4/50、33窗/2完整链/6600次synthetic forward；每个timing job为51窗/3链/8500次synthetic forward，完整16窗50位级参考门先于任何25调用。35项support控制中的完整33/51窗夹具只生成私有临时目录内的合成float32数组，逐窗started/output/complete与最终数组文件SHA及编码字节绑定通过；这些不是模型预测或真实采样时间。两种步数分别继承自身生成历史，无GT前缀或后处理。

每作业固定原900秒、10000次field calls、2GiB CUDA allocated、8GiB所属树RSS、32MiB累计导出，后者包含256KiB父最终seal保留。Monitor未来以原模型forward prehook观测调用；worker资源遥测仅是观测，不能冒充OS硬RSS控制。Journal只用独占创建和原handle写入/fsync；已完成窗保留，下一started未完成窗明确unknown。允许的共享冲突处理只重试同一I/O操作/原offset，不重新执行模型、窗口或任务，不续预算。primary错误与后续close/cleanup错误分别保留，不因清理失败覆盖原gate拒绝/STOP。

300秒目标证据新鲜度只用于新作业入口，不续E184的TTL、不复用归档PASS。未来完整作业需独立建立新的原900秒owner descriptor、原PID/birth/nonce和共同host/boot/frequency域；该作业截止时间不会由STOP、I/O等待或清理重置。新metadata准备的PreparedJobEntry没有GPU能力，bool、callback、mapping或伪造token不能替代具体可信gate。

当前源码仅有CPU请求/来源custody与单次consume控制、后端接口及拒绝入口。原owned7只支持cold200等旧精确caps，未取得full10000调用原生Job dispatch authority；reference数组也尚无独立完整真实文件authority。因此本轮实际full reference与timing均0，未加载checkpoint，未解码旧输出数组或sealed holdout，默认推理未改。历史数组仅用于完整性流式SHA，未解析或评分。

## 与论文主线及下一项

这些接口使后续能公平地比较25/50各自完整生成历史的联合质量与真实计算成本，并在硬停止时明确哪些窗口可复核。它们是取得可用实验数据的准备；本轮没有证明减抖、自然度、加速或泛化，没有新增质量图。E184的14.619秒单冷首窗仍仅是历史成本，482/621秒仅是原线性容量规划。

下一项补独立full10000caps原生父Job supervisor与STOP/原handle清理、fresh完整source/proof/material闭包和最终seal，随后建立完整50真实reference的独立文件authority；全部CPU负控与独立入口审阅通过后，再准备新鲜一次性受限reference任务。训练仍NO-GO，旧VJP数值FAIL与梯度完整0/2保留；质量NOT_EVALUATED、formal margin NOT_SET，不因executor准备晋升25候选或改默认。

本轮独立流式SHA复验确认5130个受保护历史路径保持，发布helper另核正式正文与E184 record身份；正文仍88504B、SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`。E184 record、旧失败协议与证据不改。DASHBOARD与最终receipt单独生成；封存时再核验发布后的历史哈希及全部来源、原始控制输出和文档绑定。
