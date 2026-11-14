# E163：真实GPU端点资料、原数值门失败与独立CPU分量复核

记录：R-2026-10-11-003；实验E-163；决策D-115。承接[已冻结CPU准备](2026-10-11-component-diagnostic-preparation.md)，本轮实际执行一次Scott/144123/cold_start完整RK4/50零更新检查。**REAL_GPU_COMPLETE_NUMERICAL_GATE_FAILED_COMPONENT_REVIEW_VALID_RECOVERY_VERIFIED**：GPU计算与失败资料保存已到终态，原数值等价门失败；独立CPU复核的资料身份及全552参数分析有效。远端归档、本地完整回收、归档SHA及6689成员验证全部完成，单独下载的review与整包资料已逐项关联核验。accepted=false、scientific_passed=false、optimizer_updates=0，质量NOT_EVALUATED、训练未授权；未GPU重试、自续self、放宽容差或扩时。E161/E162原完整两例任务仍0/2，不能用本次单cold资料复核补成成功。

## 目标部署、冻结身份与一次实际执行

[目标部署回执](../../logs/rollout_component_diagnostic_remote_20261011/target_deployment_v1.json)记录229文件部署包，archive SHA256 `8d89c9b94873c02ab0d7b1cd77905170a0e1127e9fa78970e00a5e6ff4202d2e`；E9复用经核验同inode的硬链接，SHA256 `7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9`。目标Linux CPU192项中191通过、1项Windows占用句柄原子改名测试按平台跳过，89.204707秒；CUDA初始化前后均false、checkpoint加载禁止、研究模型未加载。独立Linux外层监督10/10通过，1.444118秒，无torch/GPU研究执行。两组均是执行前CPU证据。

冻结protocol SHA256 `2b651b181f1b9988dae8a5960345e0f7f437c9452b16325de820dc00c496101c`。R002统一92/92及110份绑定的准备阶段事实保持；本记录单独保存随后真实执行。[实际启动回执](../../logs/rollout_component_diagnostic_remote_20261011/launch_execute_1791651408215006200_result.json)确认显式执行参数、max_cases=1、1800秒、9600次场调用上限、0更新与automatic_retry=false。目标目录为`/root/autodl-tmp/diffsheg_e163_component_diagnostic_20261011`，外层PID12909/start_ticks1971705077；不把仅校验入口的VALIDATED_NOT_EXECUTED当成启动。

## 真实负终态与资源退出

[实际终态poll原始回执](../../logs/rollout_component_diagnostic_remote_20261011/poll_1791652623231441500_result.json)保存外层process_completion、内层parent/acceptance/stopped/export_complete及GPU观察。GPU外层1177.631907秒含清理，未触发1800秒硬deadline；outer_timeout=false、interrupted=false、error=null。外层状态OUTER_STOP_INCOMPLETE/exit2，内层STOP_INCOMPLETE/WORKER_EXIT_NONZERO，首因是stage=compare的原fresh参数坐标/None/output/B1联合等价RuntimeError，包装为ComponentDiagnosticFailure；secondary_errors为空、resource_stopped=false。此通用报错不能直接指认为original梯度失败，具体分项见独立资料复核。

| 范围 | 当前已验证观察 |
|---|---|
| 实际科学接受 | accepted=false、scientific_passed=false；case_timings为空，不能宣称成功检查成本 |
| 更新与续跑 | optimizer_updates=0、automatic_retries=0、budget_extension=false；只启动cold，self未启动 |
| 实际调用计数 | guard内场调用9600；另有guard外CFM forward2次；参数VJP为CFM2次+combined rollout1次+reference rollout8次，共11次 |
| 外层所属进程RSS峰值 | 10141597696字节；内层父采样峰值10080518144字节，两种采样范围分别保留 |
| 外层所属GPU物理进程显存峰值 | 3374317568字节；不是CUDA allocator或CPU梯度存储 |
| 内层CUDA allocator/reserved峰值 | 2678218240 / 2757754880字节 |
| 内层CPU梯度存储峰值 | 3828899456字节；在原8GiB梯度存储预算内 |
| 所属进程清理 | cleanup_verified=true、remaining_running_pids=[]、remaining_zombie_pids=[]、identity_changes=[] |
| 终态GPU | 利用率0%、已用0MiB、空闲48509MiB、进程列表空；无所属存活进程 |

资料导出状态COMPLETE_OBSERVATIONS_SCIENTIFIC_RESULT_UNCHANGED，manifest SHA256 `20d78d7af9d5ba59a860822a0a31392dcbc0691aee94363f58566faff200a988`。八个端点各观察552份参数；12物理map包含八端点及两路径original/weighted，两份total从raw按float32派生再核worker摘要。资料完整观察不改变联合门FAIL，也不把派生total称为保存的raw total。

实际调用数来自已完整回收的[worker诊断报告](../../logs/rollout_component_diagnostic_remote_20261011/collected_v1/run/component_evidence/diagnostic_report.json)的counts_actual；它们是worker观察且未新增VJP，不是CPU重跑结果。9600只计guard内场调用，不包含另两次CFM forward，不能称全模型forward总数或训练步成本。

## 全布局独立CPU复核

[模型外独立复核JSON](../../logs/rollout_component_diagnostic_remote_20261011/component_independent_review_v1.json)有artifact_integrity_valid=true、passed_scope=COMPONENT_ARTIFACT_AND_CPU_ANALYSIS_ONLY、passed=true，而observed_equivalence=FAILED、accepted/scientific_passed均false。两路径派生total字节摘要都与worker匹配，claim_disagreements为空。generated及entry两路径bitwise匹配；标量、state、B1、normal checkpoint parity与field_counts保持是已核worker metadata观察，未独立重跑GPU计算。

[CPU外层监督回执](../../logs/rollout_component_diagnostic_remote_20261011/review_components_1791652731901904700_result.json)记录一次总300秒/8GiB复核，92.332720秒含清理、所属RSS峰值341630976字节、GPU物理占用0、未timeout、清理确认。独立复核CLI内部报告91.517532秒/RSS343842816字节，包含资料身份核验与分量分析；采样方式与外层不同，不能互相覆盖。复核没有模型加载、新增参数VJP/场调用或更新，资源deadline覆盖完整552参数过程。

[纯JSON全布局摘要](../../logs/rollout_component_diagnostic_remote_20261011/component_review_summary_v1.json)读取已复核JSON，源review SHA256 `54893f704196a40cc7ea43eea6feef2e1b5db6fe0f86284188f3ed72e7f867f4`、9125997字节。该摘要不重读raw或checkpoint；原始内容SHA核验来自独立复核。完整numeric覆盖552参数、156042224坐标，None拓扑与connected-zero不匹配均0、无算术非有限坐标。

| 原冻结梯度门 | 已比较坐标 | 超原容差坐标 | 失败参数 |
|---|---:|---:|---:|
| original_total | 156042224 | 0 | 0 |
| rollout_weighted | 156042224 | 154961 | 416 |
| 派生total | 156042224 | 154469 | 417 |

本次weighted/total超门计数与E162相同只是两轮观测相同，不是跨轮逐数组bitwise核验。原门仍为float32、reference=fresh、atol1e-6/rtol1e-4，不以其他累加顺序代替。

| 描述性CPU算术比较 | 覆盖坐标 | bitwise不同坐标 | 超原门坐标 / 失败参数 |
|---|---:|---:|---:|
| fresh vs combined | 156042224 | 146397928 | 154961 / 416 |
| fresh vs固定顺序split-float32 | 156042224 | 0 | 0 / 0 |
| fresh vs one-round alpha-add | 156042224 | 0 | 0 / 0 |
| fresh vs reverse split-float32 | 156042224 | 52125074 | 0 / 0 |
| fresh vs pairwise split-float32 | 156042224 | 39804997 | 6 / 4 |
| fresh vs float64和再cast-float32 | 156042224 | 2437617 | 3 / 3 |
| fresh vs certified exact_sum32 | 133682783 | 1812400 | 3 / 3，局部覆盖 |
| certified exact_sum32 vs固定顺序split-float32 | 133682783 | 1812400 | 3 / 3，局部覆盖 |
| certified exact_sum32 vs combined | 133682783 | 125890591 | 154489 / 416，局部覆盖 |

固定顺序split与one-round两种重放都在全部156042224坐标bitwise复现fresh；这证明保存端点资料的参考累加可复现，不能区分两种算术实现。逆序仍在原门内但有bitwise变化；pairwise与float64在少量坐标对fresh超门，因此更高精度或换顺序不能自动替代原等价门。

certified exact_sum32仅覆盖133682783坐标（85.6709034%），另22359441坐标精确性未评估；整数oracle=0，不能声称完整156M坐标精确和已计算或未认证坐标已证明不精确。全坐标float64向外舍入误差上界最大`2.5911954935791263e-11`，以fresh原允许差构建的区间结果如下。

| 相对八端点数学和的区间 | 确定超fresh原允许差 | 确定在允许差内 | uncertain | 覆盖 |
|---|---:|---:|---:|---:|
| combined-to-sum | 154943 | 155887281 | 0 | 156042224 |
| fresh-to-sum | 3 | 156042221 | 0 | 156042224 |

这些区间是保留误差界的比较，不是无条件全坐标exact_sum32计算。它们与fresh-vs-combined的154961失败数比较的是不同对象，不能相减当作一一对应的坐标归因。forward舍入误差界最大0.013911380682361476，观察违反数0、区间uncertain0。

global maxabs与失败坐标maxabs分别报告：fresh-vs-combined全局最大差0.0205078125，位于`encoder_ges.temporal_decoder_blocks.4.sa_block.proj_out.out_layers.2.weight`扁平索引7401；超原门坐标最大差0.003158092498779297，位于`encoder_ges.temporal_decoder_blocks.2.ffn.proj_out.out_layers.2.weight`索引117350。不能将全局maxabs直接当作失败严重度；完整各方法top10见摘要。

## 归档回收与结论边界

[远端归档监督回执](../../logs/rollout_component_diagnostic_remote_20261011/archive_results_1791652792810479700_result.json)确认归档6689文件、7539589120字节，SHA256 `1c58b8c646228fe1cec47bbabbd560eb15b7f8e409a20064a80134ef92d38b52`；原110绑定资产及E9均保持。归档总600秒/8GiB预算，实际22.645221秒含清理/RSS73428992字节/GPU0，无timeout/重试，GPU进程空及0MiB再次确认。

[本地完整回收回执](../../logs/rollout_component_diagnostic_remote_20261011/collection_integrity_receipt_v1.json)为FULL_TERMINAL_ARCHIVE_AND_ALL_MEMBERS_VERIFIED：Windows OpenSSH传输exit0，从记录start到观察exit0的耗时上界327.534秒；1800秒是独立传输预算，不是Windows硬监督器实测证明。本地7539589120字节归档SHA与远端相同；6689个成员的大小/SHA全部核验，并核当前110份本地绑定源码。31.563秒成员验证采用verify_collection.py逐块检查的600秒协作式CPU/IO预算，不是Linux pidfd独立硬终止验证；远端GPU、CPU复核和CPU归档各自的外层硬deadline证据另见前文。完整资料在[本地collected_v1目录](../../logs/rollout_component_diagnostic_remote_20261011/collected_v1)落地。原归档文件仍按回收时命名为`component_results_openssh_v1.tar.part`，其完整性由当前字节/SHA及成员回执确认，不按后缀推断。

[终态证据关联回执](../../logs/rollout_component_diagnostic_remote_20261011/final_evidence_join_receipt_v1.json)为FULL_E163_TERMINAL_EVIDENCE_JOINED_AND_VERIFIED：单独下载的9125997字节review与整包`run/component_independent_review_v1.json`逐字节同SHA `54893f704196a40cc7ea43eea6feef2e1b5db6fe0f86284188f3ed72e7f867f4`；manifest SHA、摘要源review身份、归档外层监督/单独archive receipt与原执行payload各项匹配。R002/R001/R006/R007和E161/E162原协议SHA全部保持。该关联不重复GPU或完整数组CPU分析，不将资料完整性PASS转成数值等价PASS。

当前可量化的是：CPU固定顺序参考累加完全复现fresh；combined VJP相对既有八端点VJP加权和存在显著剩余数值差异。八端点VJP本身也是GPU数值观察，资料不能唯一定位具体GPU operator、证明某一kernel为根因或保证真实数学梯度。替代顺序和float64描述性结果不升级科学接受，不改变原阈值；检查成本是失败运行成本，不是训练吞吐或质量提升。

本次单cold负结果、完整CPU分量复核与资料回收已闭合。下一项仅基于既有资料与冻结源码，在CPU/协议设计中列出combined与八端点VJP路径数值差异的可区分假设、对照指标和资源门；当前资料不能回答的operator归因继续保持未知，不以新假设当事实。本次不会自动再GPU运行、修改冻结源码或选择训练lambda。R002 CPU冻结阶段、R001/R006/R007及D113历史字节保持，旧完整两例成功任务仍开放，quality NOT_EVALUATED、training NO-GO/未授权。
