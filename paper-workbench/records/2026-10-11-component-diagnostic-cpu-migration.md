# E163：轻量CPU分析工作包迁入westb并完成受限摘要核验

记录：R-2026-10-11-004；关联E-163及D-115后续CPU设计范围。**CPU_WESTB_LIGHTWEIGHT_ANALYSIS_READY**：当前JSON摘要、冻结源码文本审查与CPU/协议设计所需轻量材料已迁入westb，并完成一次受OS资源限制的纯stdlib摘要核验。此记录只补充执行位置与轻量成本，不更改[R003真实GPU负结果](2026-10-11-component-diagnostic-target-execution.md)或110冻结资产；不是重新分析552份raw参数、迁入全部原始数据、GPU运行或训练。原科学门仍FAIL、accepted/scientific_passed=false、optimizer_updates=0、quality NOT_EVALUATED、training未授权，旧完整两例仍0/2。

## 目标CPU环境与轻量工作范围

[目标预检回执](../../logs/e163_cpu_westb_20261011/preflight_1791656662833298500_result.json)为CPU_WESTB_LIGHTWEIGHT_WORKSPACE_ADMITTED/exit0，目标westb:13352，独立新目录`/root/autodl-tmp/diffsheg_cpu_e163_20261011`。预检观察如下。

| 项目 | 当前事实 |
|---|---|
| CPU cgroup限制 | cpu.max=`50000 100000`，相当于0.5 CPU；affinity可见208逻辑CPU不代表可使用208核 |
| 内存cgroup限制/预检占用 | memory.max=2147483648字节；memory.current=355864576字节 |
| 预检空闲磁盘 | 261461532672字节 |
| GPU设备 | `/dev/nvidia*`设备节点列表为空；本轮不使用GPU |
| 执行工具 | Python3.10.8；`/usr/bin/timeout`可用 |

本轮实际阳性运行确认当前轻量工作包可在此规格执行。可继续做已完成review的JSON汇总、冻结源码的文本审查和VJP路径差异CPU/协议设计；不能据此推断完整raw数组重算、模型执行或训练任务已在0.5CPU/2GiB环境验证。

## 实际迁移、资料身份与保留位置

[轻包清单](../../logs/e163_cpu_westb_20261011/cpu_packet_manifest_v1.json)记录15个外层成员，压缩packet10068384字节，SHA256 `d358effbe11c6ddc6c70af6f9fc4c8104e66f8ca0dff163df812010018832c4c`。[实际部署与检查原始回执](../../logs/e163_cpu_westb_20261011/deploy_and_check_1791656857745168200_result.json)与[下载的就绪回执](../../logs/e163_cpu_westb_20261011/cpu_ready_receipt_v1.json)均为CPU_WESTB_LIGHTWEIGHT_ANALYSIS_READY：15成员全部SHA核验，内层源码/最小开放输入bundle的229文件身份全部核验，review与既有完整回收归档身份关联通过。

轻包包括9125997字节的独立review、既有摘要、分量manifest、worker诊断报告、E163协议、collection/join/archive回执、R002/R003记录、纯stdlib摘要helper/worker，以及冻结源码与最小输入的内部bundle。源review SHA256为`54893f704196a40cc7ea43eea6feef2e1b5db6fe0f86284188f3ed72e7f867f4`；R002与R003保持原SHA，协议仍为`2b651b181f1b9988dae8a5960345e0f7f437c9452b16325de820dc00c496101c`。没有安装或导入Torch/NumPy来运行本次摘要，也没有加载E9。

轻包明确**不含raw梯度数组、E9 checkpoint或完整训练LMDB**。7539589120字节、6689成员的[完整raw归档](../../logs/rollout_component_diagnostic_remote_20261011/component_results_openssh_v1.tar.part)继续保留在本地；R003已有全归档/成员SHA与review关联核验，本次本地stat仍为7539589120字节、LastWriteTime2026-10-11 01:28:01。此处保留检查没有再次全量读取7.55GB归档，不能宣称全部数据已迁到westb。完整原始资料的已验证落地目录仍是[本地collected_v1](../../logs/rollout_component_diagnostic_remote_20261011/collected_v1)。

## 一次OS受限纯stdlib摘要核验

| 范围 | 实际回执 |
|---|---|
| 摘要worker | PASS_CPU_JSON_SUMMARY_REPLAY_ONLY；0.569730秒，peak RSS46686208字节 |
| worker地址空间限制 | RLIMIT_AS soft/hard均536870912字节（512MiB），不是RSS上限测量 |
| worker CPU时间限制 | RLIMIT_CPU soft20秒/hard21秒；CPU时间与wall time分开 |
| wall监督配置 | GNU timeout45秒、TERM后KILL宽限2秒；父fallback deadline50秒 |
| 运行及退出检查 | 0.718689秒，exit0、fallback_used=false；所属group1639、remaining_running_pids=[] |
| 完整部署加检查 | 1.233312秒；不包括此前本地raw数组复核或GPU检查 |
| 执行副作用 | 无GPU、raw读取、checkpoint反序列化、研究/数组框架导入或权重更新；scientific_passed=false |

[当前目标摘要](../../logs/e163_cpu_westb_20261011/cpu_summary_v1.json)除elapsed字段外与原reference摘要语义完全一致，目标文件SHA256 `82c5d2f16ed82be332b21d6f0465211c41b38d5ca908790a7646e0f9b49454ee`。摘要继承既有review的552参数/156042224坐标覆盖与数值负结果，不读取这些原始数组，0.569730秒只代表本轮JSON摘要成本。它不是重新完成全坐标科学复核的成本，既有全raw CPU复核仍是R003记录的92.332720秒含清理。

[本地迁移与执行关联回执](../../logs/e163_cpu_westb_20261011/cpu_transfer_integrity_v1.json)为CPU_WESTB_TRANSFER_EXECUTION_AND_LOCAL_EVIDENCE_JOIN_VERIFIED：下载的cpu_ready与远端exec stdout逐字段一致，下载CPU摘要SHA匹配worker记录，除elapsed字段外与既有reference摘要严格语义相等；source review身份与原完整raw归档成员一致。它再确认本地原始归档当前存在且大小保持，没有重复hash7.55GB。迁移SSH连接已正常退出，摘要所属组退出且无remaining运行进程；未对无关任务作检查。

这次是配置OS限制下的轻量阳性执行与退出检查；没有触发资源硬限的负控制，不是pidfd监督器或强停机制新验收。既有远端GPU/全raw CPU review/archive的外层硬deadline证据继续归R003，不与本次GNU timeout/RLIMIT/fallback范围混用。

## 下一步与其它服务器范围

下一项VJP路径差异的CPU/协议设计可在westb此目录继续：依据已保存review和冻结源码文本提出可区分假设、全坐标对照指标、覆盖与资源门，未知operator归因仍保持未知。该执行位置迁移没有选择科学lambda、修改原容差/累加顺序或启动新GPU/训练。

**就当前DiffSHEG分析而言，可关闭其它GPU实例并保留相关数据盘，保留westb继续轻量工作。** 依据是当前任务不依赖GPU持续运行、所需轻包已在westb验证、完整原始证据已在本地保留。此建议只覆盖本项目当前摘要/源码审查/CPU协议设计，没有检查其它项目、个人任务或服务，不宣称整台机器没有其它用途，也未代为关闭任何服务器。
