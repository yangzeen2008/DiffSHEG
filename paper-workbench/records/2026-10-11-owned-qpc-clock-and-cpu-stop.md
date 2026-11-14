# 原生QPC时钟与一次CPU停止实测

记录：R-2026-10-11-023；实验：E-181；决策：D-134。承接[E180停止计时拒绝](2026-10-11-development-sampling-metadata-integration-and-wall-timing.md)，本轮实现共同高精度时钟组件及CPU夹具。当前113项CPU检查通过；唯一一次原生夹具在2.0035759秒停止，原2.000–2.010秒门保持。生产执行器尚未接入，模型0，无新GPU采样成本或质量结果。

## 时钟组件与当前检查

[时钟组件v1](../../assets/development_sampling_owned_clock_v1.py)默认导入及构造无原生API、文件或进程I/O，显式调用才加载私有Windows QPC API。使用有符号64位原始tick和整数frequency、当前host/boot身份，11键owner descriptor与5键sample闭集；拒绝bool冒充整数、域漂移、计数回退、出生身份或nonce不匹配。沿用当前target的MachineGuid哈希与严格48字节BootTime算法，不借用Python3.9 perf_counter起点或UTC差值，也不提供epoch回退。

每次sample复核当前身份与频率，最后counter包含前面的核验耗时，保留6项API进入/返回事实。Guard固定原start/deadline，直接检查所属STOP；取消保留原异常类型以及已经进入或返回的原生/I/O事实。CleanupGuard固定实际stop_tick加2×frequency，不在terminate/kill后续期。同一元数据操作最多5次Windows 5/32/33尝试与5/10/20/40ms请求等待；UTC300秒TTL独立于执行deadline。

| 当前组 | 一次检查数 | 范围 |
|---|---:|---|
| clock v1 | 55 | 原生API模拟、身份/整数边界、原deadline、STOP、中断事实与固定清理 |
| fixture runner v2 / worker v1 | 40 | 握手、闭集数据、原生调用事实、失败组合与进程清理 |
| outer dispatcher v2 | 18 | 默认无I/O、15秒整数边界、未挂接进程、出生查询失败、取消与原handle清理 |
| 当前覆盖合计 | 113 | 各组原始日志与源前后SHA一致 |

[独立源码审查v2](../../logs/e181_owned_qpc_clock_cpu_20261011/source_independent_review_v2.json)通过，绑定16份源码；[CPU与设计封存](../../logs/e181_owned_qpc_clock_cpu_20261011/cpu_source_freeze_v2.json)检查4439个历史路径及正文SHA。没有把旧检查按新版本重计。

## 保留的独审拒绝与新版本修复

第一版fixture32项及outer9项虽然通过，总审查发现：进程已CREATE_SUSPENDED，但AssignProcessToJobObject失败时，仅停止空Job不能清理未挂入的进程。时钟异常与挂接失败组合也需要独立清理。[原独审v1](../../logs/e181_owned_qpc_clock_cpu_20261011/source_independent_review_v1.json)状态为`FAIL_OUTER_UNASSIGNED_SUSPENDED_BIRTH_NOT_SIGNALLED`。此时实际原生夹具尚未启动，原版源码、32+9=41项历史检查和FAIL全部保留。

新outer v2与fixture runner v2同时使用精确PID/create_time、创建时持有的原Windows进程handle和所属Job。出生观测前后确认原handle仍活动，未确认身份的候选不进入可发信号台账；时钟失败仍执行所属清理，但实际tick缺失保持null、timing未验证，不伪造deadline。相关组合负控纳入新40/18项。当前113与历史41分别列出，154只表示本轮各版本累计通过次数，不表示当前版本154项覆盖。

终态只读审查助手v1在核验实际计时、API、握手和出生身份后，误把初始基线中的可变索引旧绑定也要求当前字节相等，因claims台账已按本轮结果更新而退出。[错误原文](../../logs/e181_owned_qpc_clock_cpu_20261011/actual_terminal_review_helper_failure_v1.txt)与helper保持。新helper v2只对4439个受保护历史路径流式核验原字节，当前文档另行复核；这次修复没有重跑原生夹具或改变其PASS结果。

## 唯一原生CPU实测

[原始夹具回执](../../logs/e181_owned_qpc_clock_cpu_20261011/native_cpu_fixture_receipt_v2.json)状态为`PASS_NATIVE_QPC_CPU_HANDSHAKE_AND_WALL_STOP`。实际尝试1，无自动重试或扩预算。原始`frequency_hz=10000000`，`execution_elapsed_ticks=20035759`；整数准入同时检查delta≥2×frequency与100×delta≤201×frequency，显示秒数不决定通过。

| 实测项目 | 值 | 原边界 / 解释 |
|---|---:|---|
| 停止执行时间 | 2.0035759秒 | 原2.000–2.010秒内；WALL_DEADLINE |
| 内层清理时间 | 0.0264771秒 | 固定stop_tick+2×frequency；Job成员0 |
| 内层观测总时间 | 2.0301594秒 | 执行与清理分别保留 |
| 内层所属树RSS峰值 | 60,645,376B | 128MiB上限 |
| 外层所属树RSS峰值 | 94,859,264B | 同一128MiB上限 |
| 外层发布后观测时间 | 2.3254413秒 | 原15秒总门内；最终小seal自身写入除外并显式记录 |
| 两组跨进程挑战握手 | 2 / 2通过 | 实际child tick均在父before/after精确区间内 |

时钟频率、host、boot、nonce及进程出生身份严格关联。跨进程最多1tick的排序不确定性仅用于排序验证，不扩展停止或清理deadline；本次两个握手不需要这1tick容差。最后10ms的受限轮询方案已固定最多100000次/25ms CPU，本次没有进入该分支，不能宣称其实际成本已验证。

内层台账记录4个所属出生身份，直接worker与grandchild占其中2个；另2个Job内出生身份没有exe/argv/ppid记录，无法在退出后确定其类型。它们全部计入RSS及清理，不称为已确认的Python或系统helper。外层另外记录自己的所属树。后续新生产版本应为每个原生Job成员保留exe/ppid与首次归属事实。

[外层回执](../../logs/e181_owned_qpc_clock_cpu_20261011/native_dispatch_receipt_v2.json)及[发布后整数门复核](../../logs/e181_owned_qpc_clock_cpu_20261011/native_dispatch_postpublication_seal_v2.json)通过，runner返回0。外层是独立13秒执行/15秒总观测与2秒清理保护，不能替代内层2.010秒准入。发布后门明确排除最终seal自身写入，不声称整个Python进程具备硬实时结束保证。[独立终态复核](../../logs/e181_owned_qpc_clock_cpu_20261011/actual_terminal_review_v1.json)核验原始字节、API与时钟域、固定预算、Job空和全部记录出生身份退出；不重放夹具或查询GPU。

独立复核确认10份成功原生API sample、两组握手及7个唯一记录出生身份退出，内外捕获的Job成员均0。整套原生导出81,588B，未超过原1MiB门；4439个历史路径及正式正文SHA全部相等。

## 对论文的作用与下一项

本轮消除了取得四来源真实采样成本之前的一个执行与计时缺口。2.0035759秒是CPU停止检查时间，不能填入RK4/50采样耗时、模型加速比或联合质量表。E180原2.015秒超过2.010秒的FAIL保持，不因本次CPU通过变成生产通过。

下一项依据[10消费者迁移差异](../../logs/e181_owned_qpc_clock_cpu_20261011/migration_delta_v1.json)，在新版本同步接入owner、worker、target/stop/cost、逐forward检查、元数据发布、清理/封存、admission、preprobe、独立review与外层guard；新增闭集raw-tick receipt/env，拒绝旧monotonic字段混用。先完成CPU集成及独审，再准备未来新namespace完整准入与一次受限cold200，旧链不重试或续期。

生产原900秒/200calls、2GiB allocated、8GiB RSS、32MiB导出、2秒清理及300秒TTL保持。模型调用0、GPU查询/执行0、优化器更新0；无数组解码、权重读取、新质量评价或完整50参考。formal margin仍NOT_SET、训练NO-GO、默认不晋升、sealed holdout未读，旧VJP科学FAIL和完整参考0/2保持，正式正文原字节不变。
