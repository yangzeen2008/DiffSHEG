# 完整任务原生监督器的 CPU 准备与一次拒绝归档

记录：R-2026-10-11-028；实验：E-186；决策：D-139。承接[E185完整采样接口CPU准备](2026-10-11-full-sampling-executor-preparation.md)，新增完整10000calls预算的原生父Job监督器、专用CPU worker与完整结果关联检查。**3组72项新CPU控制一次通过，但唯一原生CPU演练在启动身份检查阶段被拒绝，预期2秒STOP没有完成。** 原生QPC/Windows Job实际调用及失败后的清理已独立复核；真实GPU、模型调用、完整reference/timing、参数更新与数组解码均0，真实入口未接通。

## 已完成的 CPU 接口及实际检查

| 新检查组 | 实际案例数 | 本轮执行 |
|---|---:|---|
| `development_sampling_full_supervisor_v1_checks.py` | 23 | 一次全通过 |
| `development_sampling_full_outcome_v1_checks.py` | 37 | 一次全通过 |
| `development_sampling_full_cpu_worker_v1_checks.py` | 12 | 一次全通过 |

当前[CPU控制回执](../../logs/e186_full_native_supervisor_20261011/cpu_controls_receipt_v1.json)实际72项全部PASS，未重跑E185旧108项控制或旧生产检查。[原冻结协议](../../logs/e186_full_native_supervisor_20261011/protocol_v1.json)和[源码闭包](../../logs/e186_full_native_supervisor_20261011/source_cluster_manifest_v1.json)绑定51个来源；[独立源码与负终态审阅](../../logs/e186_full_native_supervisor_20261011/source_independent_review_v1.json)关联所有当前原始证据。完整结果检查的33/51窗、6600/8500计数正控仅为私有合成元数据/原始字节文件，不是实际采样或质量输出。

新接口检查原始owner PID/birth/nonce、完整来源和文件inode/mtime/SHA、原暂停launcher与venv实际worker的精确出生/父进程/命令角色、窗口started/output/complete和每链16窗的独立关联。reference固定双种子50步；timing完整50参考门必须先于任何25调用，包括暖场。模型完整state_dict/持久BN buffers前后哈希和0更新需关联，主错误及次级清理错误不能清除成PASS。当前验证函数只能审阅CPU结构与原始文件；真实reference issuing路径无条件拒绝，不能用候选JSON、bool、callback、fixture或单独NPZ binding取得实际权威。

## 唯一原生 CPU 演练的实际负终态

新原生Job实际发现venv launcher、base Python及Windows console host。原严格“所有CPU后代必须为原launch/base可执行路径对”规则拒绝`conhost.exe`，保留primary `SupervisorError` / `supervision` / `Every CPU descendant uses the exact original launch/base pair`。实际worker握手尚未完成，`worker=None`、完整worker/child角色和资源报告未核实。随后结果审阅又报`FullOutcomeError: Closed original worker fields required`，这是缺失worker身份的后续拒绝，不替代原生primary。

| 捕获的所属PID | 原birth | 父PID | 观察到的可执行路径 |
|---:|---|---:|---|
| 26728 | `1791695147.0262308` | 5484 | `F:\study\DiffSHEG\.venv\Scripts\python.exe` |
| 23384 | `1791695147.0840347` | 26728 | `C:\Windows\System32\conhost.exe` |
| 25440 | `1791695147.0994961` | 26728 | `C:\Users\yangz\AppData\Local\Programs\Python\Python39\python.exe` |

可执行身份核验只包含实际路径、出生、父PID及已取得的命令行角色；**没有读取或哈希绑定exe二进制**。console host与base worker的命令行在拒绝时尚未取得，不把这次失败补成完整2/4角色通过。原[失败回执](../../logs/e186_full_native_supervisor_20261011/cpu_native_failure_v1.json)、[native capture](../../logs/e186_full_native_supervisor_20261011/cpu_native_rehearsal_v1/native_capture.json)及[独立outer seal](../../logs/e186_full_native_supervisor_20261011/cpu_native_rehearsal_v1/native_outer_seal.json)保持失败，未产生成功native结果、未重试或启动修订版。

原QPC频率10000000Hz，启动/执行2244850ticks=0.2244850秒，清理358656ticks=0.0358656秒，执行加清理2603506ticks=0.2603506秒；独立outer seal的最后原生样本相对原start为0.4952085秒，该样本在其自身独占seal写入前取得，未把seal写入当成已计时。capture/outer累计原生QPC样本分别为81/83，原生API调用总数没有逐项计数。该时间是启动拒绝/清理，不是采样成本或2秒deadline实测。

Job原所属成员最终0、remaining running/zombie为空、原Job CloseHandle返回成功；原Popen handle退出码15、清理verified、secondary failures为空，3个原捕获birth均由独审确认已不活跃。原Popen进程已不活跃，但其物理WinHandle CloseHandle没有单独证明；不写成所有handle均已关闭。树RSS观测峰值23584768B，8GiB上限仍是轮询观测与所属树停止条件，未证明OS硬RSS限制。这些清理事实说明失败已收束，不证明预期CPU STOP或full native实际准入通过。

## 固定预算、科学边界与下一项

固定原900秒、10000 field calls、2GiB CUDA allocated、8GiB所属树RSS、32MiB累计导出含256KiB父seal保留；原QPC start/deadline和固定stop后2秒清理均未续期。300秒目标新鲜度只用于未来新入口，与新的原900秒job生命周期分开；不复用或续E184已消费TTL/历史PASS。本次未运行模型、不加载checkpoint、不解码旧数组或sealed holdout、默认推理不变。

下一项先以CPU准备审阅Windows console host的明确所属角色/策略、原launcher/worker/child全身份及拒绝/清理协议，补齐空stdout/stderr日志绑定与非空source/window文件的上下文规则及正负控，保留本次失败，不自动重新运行原生演练。之后仍需fresh具体real capability、source/proof/material复验与最终seal issuing、真实完整50 reference的独立文件authority，才可准备新鲜一次性有界reference任务。原生CPU模块实现和负控完成不等实际full native接通；本轮未新增质量、加速、自然度、泛化或训练梯度结论。

质量NOT_EVALUATED、formal margin NOT_SET、旧VJP数值FAIL/梯度完整0/2、训练NO-GO保持，25仍为开发候选不改默认。发布前复核5176个保护历史路径、E185 record/final receipt及正式正文保持；正文88504B、SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`。DASHBOARD与最终回执由root另行生成。
