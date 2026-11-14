# 生产 QPC 时钟契约接入与 CPU 集成复核

记录：R-2026-10-11-024；实验：E-182；决策：D-135。承接[E181原生时钟组件](2026-10-11-owned-qpc-clock-and-cpu-stop.md)，已把原始 tick、固定截止时间、所属停止与清理记录接入生产消费者。当前有效 CPU 覆盖 **321 项、9 组**，其中新消费者 274 项，源码未变的两个组件组 47 项。**本轮真实原生执行、GPU 查询、模型调用、参数更新均为 0；尚无新的采样耗时或生成质量结果。**

## 与论文实验的关系

论文仍需在共同物理帧、固定输入与关闭后处理的条件下比较模型质量和实际成本。E180 的生产停止实测为 2.015 秒，超过原 2.010 秒门；E181 仅证明独立 CPU 时钟夹具能通过原门。此次接入让生产 target、停止、cold200、准入和独立复核使用同一份原始计时契约，避免后续把不同起点或不同截止时间的记录拼成成本证据。

这属于实验执行与证据机制的准备。它没有增加纯模型质量、加速或泛化证据，也没有改变旧 VJP 数值失败、完整参考 0/2、formal margin `NOT_SET` 或训练 `NO-GO`。下一步应优先闭合一次真实受限成本链，再决定完整 RK4/50 参考和正式比较能否在预算内执行。

## 当前生产版本

逻辑上的十项契约由以下九个模块与已冻结的 E181 QPC 组件共同实现。新消费者使用 v6，行政执行器使用 v2；共同契约 v1 与共享元数据 v6 保持原字节。

| 模块 | 当前内容 |
|---|---|
| [共同契约](../../assets/development_sampling_qpc_contract_v1.py) | 严格整数 descriptor/sample、域关联、固定清理、私有冻结源码加载 |
| [行政执行器](../../assets/development_sampling_qpc_dispatch_v2.py) | 首次原始样本起算、原进程句柄与 Job 保存、直接 STOP、发布后的权威最终 seal |
| [共享元数据](../../assets/development_sampling_shared_metadata_v6.py) | 同一 I/O 内至多五次有界重试；每一步沿用原 deadline 与所属 STOP |
| [停止监督器](../../assets/probe_development_sampling_owned_stop_v6.py) | 全部原生成员的 birth/exe/ppid/首次样本、父进程直接 STOP、固定 stop+2F 清理 |
| [目标探测](../../assets/probe_development_sampling_target_v6.py) | 独立物理设备身份、原时钟和原异常保留；本轮仅假对象检查 |
| [成本探测](../../assets/probe_development_sampling_source_cost_v6.py) | 哈希、加载、CUDA 传输、种子、采样与发布的逐操作检查；已进入/返回事实保留 |
| [完整准入](../../assets/development_sampling_admission_v6.py) | 原始 tick 闭集复核、成员与原生 API 事实关联、独立 UTC TTL；默认不执行模型 |
| [受限前门](../../assets/development_sampling_preprobe_v6.py) | 三证明受限许可与完整准入分别验证，不能相互替代 |
| [独立复核生产器](../../assets/review_development_sampling_proofs_v6.py) | 原始文件、来源、时钟与出生身份关联；撤销失败保留原中断对象与次级错误 |

cold200 的原门保持 900 秒、200 次 fieldcall、2GiB CUDA allocated、8GiB host RSS、32MiB 导出。清理固定为实际 stop_tick+2F。wall 门仍以整数判断 delta≥2F 且 100delta≤201F，执行加清理总门仍为 100delta≤401F；显示秒数不参与放行。UTC 300 秒 TTL 单独验证，禁止续期、扩预算或时钟回退。

原生 API 回执只覆盖关键端点和每个成员的首次归属，最多 64 行；成功的热循环样本继续核验并计数，但不宣称导出每个热样本的全部 API 事实。

## 当前有效检查与失败历史

[当前混合回执](../../logs/e182_production_qpc_integration_20261011/cpu_current_controls_v1.json)逐组绑定测试、工作器、冻结源码、原始 stdout/stderr 和来源版本；没有把不同版本累计运行次数充作当前覆盖。

| 当前组 | 有效检查数 | 来源 |
|---|---:|---|
| 共同契约 v1 | 14 | 原 v2 控制已通过，源码未变，未重跑 |
| 行政执行器 v2 | 13 | 新 v4 控制一次通过 |
| 共享元数据 v6 | 33 | 原 v2 控制已通过，源码未变，未重跑 |
| 停止监督器 v6 | 42 | 新 v4 控制一次通过 |
| 目标探测 v6 | 15 | 新 v4 控制一次通过 |
| 成本探测 v6 | 66 | 新 v4 控制一次通过 |
| 完整准入 v6 | 77 | 新 v4 控制一次通过 |
| 受限前门 v6 | 35 | 新 v4 控制一次通过 |
| 独立复核生产器 v6 | 26 | 新 v4 控制一次通过 |
| 当前覆盖合计 | **321** | **274 新消费者 + 47 未变组件** |

[最终执行回执](../../logs/e182_production_qpc_integration_20261011/cpu_controls_receipt_v4.json)绑定 55 份前后字节一致的来源；其中当前生产模块 9 份，其他包括冻结依赖、控制、检查器和已消费历史版本。CPU 工作器主动阻止真实子进程启动、原生 QPC/Job 符号与真实推理包导入；仅允许两个逐字节匹配的临时 `class/pass` 模块验证私有包加载。准入 CLI 的新检查在当前 CPU 解释器内进行，不声称新解释器验证。

以下失败全部保留，未改为 PASS：

- [v1 负审](../../logs/e182_production_qpc_integration_20261011/source_independent_bootstrap_review_v1.json)：Popen 函数拦截器与 Windows asyncio 的子类导入不兼容，九组均在测试入口前失败，测试执行 0。
- [v2 负审](../../logs/e182_production_qpc_integration_20261011/source_independent_control_failure_review_v2.json)：319 次测试进入、82 项原整组通过；夹具的 deadline/birth 时间错误、Windows 开放写句柄替换、临时假包拦截及 stdout 解析问题导致该轮整体 FAIL。独立复核组原始 25 项 OK 被解析器拒绝，未转移到已变的新消费者。
- [v3 负审](../../logs/e182_production_qpc_integration_20261011/source_independent_control_failure_review_v3.json)：212 次测试进入、55 项原整组通过。文件替换发生后，目标生产器的撤销错误遮住原 KeyboardInterrupt，暴露真实缺口；独立复核生产器有同类静态缺口。新 v6 保留原异常对象，附撤销错误及跳过外来文件的事实，新增成本/复核撤销失败负控。
- [汇总器解析错误](../../logs/e182_production_qpc_integration_20261011/collector_parse_failure_v1.txt)：只读汇总 helper 多一个括号，语句未进入；保留原 helper，使用新 v2 汇总，不重跑控制或原生工作。

[独立最终源码与控制复核](../../logs/e182_production_qpc_integration_20261011/source_independent_review_v4.json)重新关联当前覆盖、原始失败、冻结集群与 4511 个历史受保护路径。正文仍为 88,504B，SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`。

## 下一步实际链的前置条件

当前 GPU 证明目录为空，E182 没有实际生产尝试。未来实际链必须使用新的 namespace、冻结协议和新的目标/TTL，不复用 E180/E181 的现场记录。

次级撤销 rename 失败时，原 canonical PASS 文件可能残留。未来实际准入必须联合核验行政执行器的权威最终 seal、生产/复核进程的原出生身份和退出结果、完整冻结集群，以及 canonical 文件的精确绑定；任何外来替换、撤销失败或外层失败都拒绝整个已消费 namespace。不能仅因 JSON 中有 PASS 就继续采样。

[下一轮实际链准备要求](../../logs/e182_production_qpc_integration_20261011/fresh_actual_entry_requirements_v1.json)只记录这些前置条件，`execution_ready=false`。应先完成关联与 CPU 负控，再进行新版本生产停止机制的实际验证；达到原门后才考虑 target、受限 cold200 和后续完整参考。此次未授权或启动正式长训练，默认推理与 sealed holdout 保持。
