# 新四来源执行器、实际所属停止与启动身份拒绝

记录：R-2026-10-11-020；实验：E-178；决策：D-131。本轮实现现场证据生产链，完成两次真实CPU停止复演和一次本地GPU设备查询。设备查询后，生产停止前门拒绝主机启动身份；没有启动模型、读取权重或解码输入数组，没有新采样质量或成本结果。

本轮承接[E177证据校验器](2026-10-11-development-sampling-admission-verifier.md)，推进的是论文“50步减少为25步，能否保持联合质量并降低成本”的真实实验前提。新四来源仍是Wayne114、Scott104、Solomon81、Lawrence87的train开发片段；输入、E9权重预期身份、关闭后处理和E176多指标判据均不改变。它们不能改称未训练、盲验证或独立泛化样本。

## 实现与验证

| 内容 | 本轮完成范围 |
|---|---|
| 当前设备producer | 显式准备、原生所属worker、物理GPU UUID选择、当前软件/确定性设置、实际worker PID与创建时间、清理后的父进程封存 |
| 所属停止producer | 原生Windows Job/Linux session；实际Python子进程身份；墙钟/RSS/编码预算；固定清理期限；独立CPU复演与继承当前目标的生产证明入口 |
| 冷首窗cost后端 | 新独立loader，当前模型材料SHA和全encoder状态复验；固定batch4、FP32、RK4/50、seed144123、window0、无GT前缀/history/暖场/后处理；实际forward hook最多200调用，模型状态及梯度/优化器零更新检查 |
| 成本资源与回执 | 整个worker的CUDA allocator峰值，所属树RSS和输出预算；返回回执与落盘owned capture、原始日志、worker report/resources、当前源码逐项关联 |
| 分阶段准入 | 启动成本探针只要求target、wall、RSS、独立preprobe review与材料准备元数据；取得成本后再做四证据独立review，消除“先有成本才可测成本”的循环 |
| 失败发布保护 | 写入、fsync、终验或中断失败，撤销本次规范文件并保留rejected原文；按文件身份保护原有或被替换的文件 |

启动身份修复前的当前版本共158项CPU控制通过：target/preprobe50、owned42、cost48、reviewer18。合成正控只验证结构，不提供真实GPU许可。各源码修订分别留存验证记录，不能合并表述为一次全通过：cost包含最初测试语法失败及后续行政helper失败记录；root reviewer、target与owned分别补过发布失败/中断/文件身份负控。旧控制、失败、源码快照和实际复演记录均保留。

现场预算继续固定：stop执行2秒、所属RSS64MiB、输出1MiB、10ms轮询、清理最多2秒；target60秒/1GiB/1MiB；cold200为900秒、200次实际forward、allocated2GiB、所属RSS8GiB、输出32MiB。RSS轮询是监督机制，不宣称操作系统硬内存限。采样时间、加载/材料复验、完整所属作业和清理时间分开记录；单窗不推定6600/8500调用的完整链能完成。

## 两次实际CPU停止

| 一次性复演 | 执行时间 | 清理时间 | 所属树RSS峰值 | 终态 |
|---|---:|---:|---:|---|
| wall | 2.000秒 | 0.015秒 | 32,317,440B | WALL_DEADLINE，Job空、所属退出 |
| RSS | 0.266秒 | 0.015秒 | 116,252,672B | OWNED_RSS_LIMIT，Job空、所属退出 |

两次均为fixture_only的真实CPU复演，各运行一次；独立复核核对日志、原native helper、当时producer精确快照、nonce/PID/create-time，并确认六个所属身份不再活跃。此后只修生产封存逻辑，没有重跑复演或把旧复演改标为当前GPU停止证明。

## 一次现场链及启动身份根因

已消费的[producer协议v1](../../logs/e178_development_sampling_producers_20261011/producer_protocol_v1.json)只允许一个target作业、两种生产停止和一次cold200，重试与预算扩展均为0。本地RTX4070 SUPER的唯一target查询完成；所属作业含清理2.437秒，树RSS峰值426,430,464B，模型调用0、权重/归档读取和数组解码均为false。实际worker属于同一native ledger，Job空；独立终态复核确认所属PID不活跃，额外只读NVML查询无所属PID，不推断整个设备空闲或WDDM显存数值。

随后的production wall调用在任何停止worker启动前拒绝：`Inherited target must be current local host and boot`。行政命令保存returncode2和原始错误；所属输出目录尚未创建。RSS生产作业、preprobe review、cold200、四证据review、完整50参考及25计时均没有启动。本链终止后没有GPU或目标查询重试。

[CPU根因诊断](../../logs/e178_development_sampling_producers_20261011/boot_identity_diagnosis_v1.json)以4个新Python进程各读5次，机器身份始终1个，`psutil.boot_time()`小数却有4个表示，因旧实现直接对其repr生成UUID而产生4个boot标识。独立[诊断补充复核](../../logs/e178_development_sampling_producers_20261011/actual_boot_diagnosis_addendum_v1.json)核对了原始日志与当时target源码快照；这是CPU复现的身份漂移，不是质量或GPU数值失败。

旧target、dispatch、请求、首次拒绝和对应源码版本原样保留。启动身份修复须使用原生精确启动时间并做跨进程CPU验证，不以舍入、时间容差或修改旧证据兜底；旧现场目录已消费，未来现场尝试必须采用新版本协议与证据目录。

修复后的target从原生`NtQuerySystemInformation`读取精确BootTime FILETIME整数，严格检查返回状态、48字节长度与数值范围；不再使用估算的小数。[Microsoft文档](https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntquerysysteminformation)将该结构成员按opaque描述，当前实现依赖明确的48字节ABI并在不匹配时拒绝，不能宣称整个布局官方公开或覆盖所有Windows版本。Linux身份路径及tuple接口保持。

[修复后CPU稳定性实测](../../logs/e178_development_sampling_producers_20261011/native_boot_stability_receipt_v1.json)使用8个新Python进程各读8次，共64次；host、boot UUID、native FILETIME均严格只有1个值。target/preprobe当前58控制通过，叠加owned42、cost48、reviewer18，当前版本合计**166项CPU控制通过**。[独立修复复核](../../logs/e178_development_sampling_producers_20261011/boot_identity_repair_review_v1.json)确认源码/控制/原始读取及旧目标关联；这证明本机该读取序列稳定，不推定系统时钟调整或所有Windows布局都稳定。这些CPU元数据子进程不导入NumPy/Torch/psutil、不查GPU；新源码摘要改变使旧target显式失效，没有改标、倒补证据或重新执行GPU链。

## 论文与下一步边界

本轮把证据校验接到实际生产程序，并发现了真实前门会拒绝的跨进程身份问题。当前没有新四来源的采样秒数、200-call模型实测或25/50质量结论；已有六来源开发统计仍保留约一半采样成本节省和手指动态代价的限定结论。正式非劣margin仍NOT_SET、E176 strict0仍仅工程筛选；训练NO-GO、旧VJP科学FAIL/完整0/2和sealed保护保持。

下一项建立新版本现场证据目录，再取得当前target/stop/200-call冷成本；通过后才准备独立封存双完整50参考。没有自动9作业、默认推理变更或训练。正式论文正文保持原SHA。

证据：[target修复后当前控制](../../logs/e178_development_sampling_producers_20261011/preprobe_controls_receipt_v3.json)、[owned当前控制](../../logs/e178_development_sampling_producers_20261011/owned_stop_controls_v2/receipt.json)、[cost当前控制](../../logs/e178_development_sampling_producers_20261011/source_cost_controls_receipt_v4.json)、[reviewer当前控制](../../logs/e178_development_sampling_producers_20261011/review_controls_v4.json)、[独立owned/cost审查](../../logs/e178_development_sampling_producers_20261011/owned_cost_source_review_v1.json)、[独立root桥审查](../../logs/e178_development_sampling_producers_20261011/source_review_root_bridge_v1.json)、[实际终态与清理](../../logs/e178_development_sampling_producers_20261011/actual_target_terminal_review_v1.json)。
