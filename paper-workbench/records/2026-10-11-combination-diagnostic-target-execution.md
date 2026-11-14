# E162：真实GPU组合检查失败，原始梯度资料复核有效

记录：R-2026-10-11-001；实验E-162；决策D-113。承接[R007的CPU准备与冻结新协议](2026-10-10-combination-failure-diagnostic-preparation.md)，保留[R006的E161原始负终态](2026-10-10-gpu-combination-target-execution.md)。真实GPU、完整资料回收及原始梯度CPU分析均已结束；本记录的工程终态为 **TERMINAL_GPU_RUN_REJECTED**，失败资料复核状态为`DIAGNOSTIC_EVIDENCE_VALID`。CPU复算排除了已保存total合成的额外不一致，但六张最终map不足以唯一定位GPU端点VJP与八项累加中的差异来源。

用户明确要求把材料传到有GPU的服务器并继续推进后，执行了当前E162冻结范围内的零更新检查。Scott/144123/cold_start联合等价门失败，self_history未启动，完整通过案例0/2、更新0。失败分项及已有六张原始梯度map、两路径生成/入口资料得到保存；远端独立NumPy复核确认资料有效，并确认加权rollout与total梯度坐标仍未通过原容差。没有第二次GPU重试，质量仍`NOT_EVALUATED`，训练未授权。

## 材料传输与目标CPU入口

westb无卡实例中8份所需小文件已转到westc新独占根`/root/autodl-tmp/diffsheg_e162_diagnostic_20261010/incoming`，总1895972字节，包括开放inputs/config、E154原协议及5份统计。见[材料清单](../../logs/rollout_combination_diagnostic_remote_20261010/material_transfer_manifest.json)与[传输回执](../../logs/rollout_combination_diagnostic_remote_20261010/material_relay_1791646100043371800.json)。目标已有同SHA E9被复用，未传输或重建全训练缓存；此次诊断只使用协议绑定的开放输入。

目标查询报告NVIDIA GeForce RTX4090、总49140MiB/空闲48509MiB，执行前无GPU计算进程；cgroup内存上限98784247808字节、CPU配额25。E9为1878148394字节，SHA保持`7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9`。按实际查询记录环境，不外推标准硬件规格。见[目标清单](../../logs/rollout_combination_diagnostic_remote_20261010/target_inventory_1791646034144390600_result.json)。

部署包v2包含184份文件，SHA为`e7e619b360403878e9182721912b2111e35644e5b1e3c1ae64f43eca187548e4`。首次目标CPU运行缺少夹具固定路径的local_config.json，100项中13条加载错误、1项Windows专属跳过，未进入研究GPU执行；[原回执](../../logs/rollout_combination_diagnostic_remote_20261010/target_cpu_receipt_v1.json)与[失败日志](../../logs/rollout_combination_diagnostic_remote_20261010/target_cpu_v1.log)保留。补足同SHA、同7268字节配置路径后，[目标预检v2](../../logs/rollout_combination_diagnostic_remote_20261010/complete_target_preflight_v2_1791646443756926600_result.json)记录100项中99通过/1 Windows专属跳过、外层6项通过，CPU全程46.115982秒；8份传输材料与E9身份通过。该路径补充不改97份绑定源码、协议或科学容差；[v3单配置增量审计](../../logs/rollout_combination_diagnostic_remote_20261010/bundle_delta_audit_v3.json)另保留原184成员不变的185文件候选包。

执行协议SHA保持`a5eeeb7766b7b7138f4579269e64dbcb1346d635fcfeeb633ecd0f5e6b3f4ce9`，绑定86份原源码和11份追加文件；cold/self仍完整RK4/50、每例1800秒、合计3600秒、场调用预算9600/10200、更新0。用户此次推进没有授权容差放宽、预算扩展或训练。

## 真实GPU停止与资源证据

[启动回执](../../logs/rollout_combination_diagnostic_remote_20261010/launch_1791646494565951500_result.json)与[终态轮询](../../logs/rollout_combination_diagnostic_remote_20261010/poll_1791647621921735300_result.json)登记本次独立执行。外层为`OUTER_STOP_INCOMPLETE`、exit2，GPU父监督为`STOP_INCOMPLETE`、worker exit1、`WORKER_EXIT_NONZERO`；接受回执`accepted=false`。主异常为`CombinationDiagnosticFailure`，stage=`compare`，原联合等价错误保留，secondary_errors为空、resource_stopped=false。

| 项目 | 已观察结果 |
|---|---|
| 完整案例 | cold失败、self未开始；完整0/2、更新0 |
| 外层时间 | 含清理1121.287177秒；outer_timeout=false、interrupted=false |
| worker案例观测 | diagnostic cost约1087.730秒，范围以worker记录为准 |
| 父监督峰值 | 进程树RSS10086932480字节，CUDA allocated遥测2680240128字节，CPU梯度3828899456字节 |
| 案例guard峰值 | CUDA allocated2686640640字节；与父监督定时遥测属于不同采样，不能混为同一指标 |
| 清理 | 外层与GPU父监督cleanup verified=true，所属运行/僵尸进程为空，无身份变化或延期 |
| GPU退出 | 终态查询利用率0、显存占用0MiB、空闲48509MiB；归档时再次查询0/0、无计算进程 |

时间包含本次失败诊断、导出或监督范围，不能作为成功两例成本、self成本或训练step吞吐。停止发生在数值等价门，不是资源上限；在原预算内保存失败资料没有把案例改为通过。

## 六map模型外复核与分项定位

首次独立CPU复核v1被系统文件描述符上限1024阻断，结果为`REJECT_DIAGNOSTIC_EVIDENCE`、observed_equivalence=`UNAVAILABLE`；[原返回](../../logs/rollout_combination_diagnostic_remote_20261010/review_failure_1791647649273202400_result.json)保留。其`too many open files`不是新的GPU等价结果。仅为新的独立CPU复核进程将nofile soft调整至16384，在同300秒/8GiB复核范围内重读已有文件；没有GPU重跑、容差或原始资料修改。

[独立NumPy复核v2](../../logs/rollout_combination_diagnostic_remote_20261010/review_failure_v2_1791647715530269200_result.json)为`DIAGNOSTIC_EVIDENCE_VALID`，passed_scope=`MODEL_FREE_DIAGNOSTIC_ARTIFACTS_ONLY`，完整六map及两路径输出可复核，0errors、0claim disagreements；耗时18.370543秒、RSS峰值3844317184字节，torch_imported=false。`passed=true`仅表示资料与观察一致，`observed_equivalence=FAILED`、`accepted=false`、`scientific_passed=false`继续保持。

| 联合门分项 | 本次结果与证据范围 |
|---|---|
| original_total梯度 | 552份参数map全部匹配 |
| rollout_weighted梯度 | 416份参数有超原容差坐标，不匹配 |
| total梯度 | 417份参数有超原容差坐标，不匹配 |
| None/连接零/非有限 | 未发现拓扑或连接零不一致，已保存梯度均finite；不能用它们解释坐标失败 |
| generated/entry | 两路径bitwise相同，模型外读取保存数组复核 |
| 原CFM与八终点标量 | 两路径逐值exact相同；是保存标量的模型外核对 |
| B1、前后状态、normal parity、实际调用 | worker观察相符；cold实际计数9600及阶段计数通过，复核不重载模型重建状态或重算场调用 |

11项分项中2项梯度门失败、其余9项匹配。上述证据将本次失败定位到加权rollout梯度与其合成total的逐坐标等价，但尚不确证底层数值机制、具体网络算子或科学配方根因。原E161没有可复算raw，不能把本次分项定位补写为旧E161实际根因。对比同一开放片段的两条反向路径也不代表独立质量样本。

## 完整归档回收与后续边界

[远端归档回执](../../logs/rollout_combination_diagnostic_remote_20261010/archive_receipt_v1.json)记录3357份文件、3768504320字节，SHA256为`90dfb21dab2664e6dd0506ebc85cb8fe45d2d44f3c18f5325e1e6cb991785bc5`；97份绑定源码与E9执行后身份不变，GPU为空。[OpenSSH回收回执v2](../../logs/rollout_combination_diagnostic_remote_20261010/collection_openssh_receipt_v2.json)记录native scp exit0，完整字节数与SHA匹配；[本地全成员核验](../../logs/rollout_combination_diagnostic_remote_20261010/collection_integrity_receipt_v1.json)确认解包到collected_v1的3357份成员全部字节/SHA匹配，解包与核验11.563秒。资料回收完成，不改变科学拒绝。

[小JSON终态核对v2](../../logs/rollout_combination_diagnostic_remote_20261010/terminal_small_json_audit_v2.json)及[回执](../../logs/rollout_combination_diagnostic_remote_20261010/terminal_small_json_audit_v2_receipt.json)为exit0、0issues，范围是JSON语义及观察一致性；v1原文件保持。它与完整归档成员哈希及远端全raw NumPy复核分别支持对应证据层，不能互相替代。[坐标观察摘要](../../logs/rollout_combination_diagnostic_remote_20261010/small_json_coordinate_observations_v1.json)记录每stage共156042224个坐标；rollout_weighted超容差154961个、total154469个。全部坐标global maxabs为0.0205078125，该最大值不等于“超容差坐标中的最大值”，不得互换统计口径。

[最终终态完整性审计](../../logs/rollout_combination_diagnostic_remote_20261010/final_terminal_integrity_audit_v1.json)为`PASS_TERMINAL_INTEGRITY_ONLY`：97份绑定源码、旧113份operations文件、R006/R007及旧协议/失败tar身份保持，8份传输材料和目标CPU106项入口范围一致，完整3357成员核验、负终态、更新0及所属清理/GPU空闲全部对齐。审计明确`observed_equivalence=FAILED`、`scientific_passed=false`；完整性PASS不代表科学或质量通过。

## 已回收六map的独立CPU数值分析

[分析输出](../../logs/rollout_combination_diagnostic_remote_20261010/raw_gradient_rounding_output_v1.json)及[执行回执](../../logs/rollout_combination_diagnostic_remote_20261010/raw_gradient_rounding_run_v1_receipt.json)确认在300秒/8GiB限制内exit0、未超时；全程68.765秒，发布前分析67.938秒，RSS峰值272592896字节。3312个raw文件重新逐文件SHA核对，六map各552份参数、每stage156042224个坐标；最多同时打开6个mmap，每块1MiB。输出绑定协议、manifest/report、独立review、collection及脚本身份，parameter_vjps=0、field_calls=0、更新0，没有GPU或模型加载。

[CPU分析完整性回执](../../logs/rollout_combination_diagnostic_remote_20261010/final_cpu_analysis_integrity_v1.json)为`PASS_ARTIFACT_AND_READONLY_ANALYSIS_INTEGRITY_ONLY`，核对输出、脚本、manifest/report、collection与协议绑定及以下数值摘要，科学状态仍FAILED、完整0/2、更新0；只读分析完整性通过不构成新的等价或质量准入。

原损失梯度两路径全坐标bitwise相同。两路径各自的total与`float32(original_total + rollout_weighted)`全坐标bitwise相同，0差异。令Δ为combined−reference，ε为float32合成与float64精确和之间的舍入残差，则`Δtotal − Δweighted = Δoriginal + εcombined − εreference`的float64恒等残差为0；Δoriginal全零，Δtotal−Δweighted的最大绝对值0.00048828125。已有weighted差异被total继承，已保存total合成没有额外不一致；这是算术复核，不是放宽原float32等价容差。

| 复算指标 | rollout_weighted | total |
|---|---:|---:|
| 不匹配参数 / 552 | 416 | 417 |
| 超原容差坐标 / 156042224 | 154961 | 154469 |
| 全部坐标global maxabs | 0.0205078125 | 0.0205078125 |
| 超容差坐标中的最大绝对差 | 0.003158092498779297 | 0.0031585693359375 |
| 最大误差/原允许差比值 | 466.955138 | 493.246532 |

最大失败绝对差的两stage坐标相同，为`encoder_ges.temporal_decoder_blocks.2.ffn.proj_out.out_layers.2.weight`的flat_index117350。global maxabs0.0205078125发生在另一坐标，参考梯度约8896.8、原允许差约0.88968，该坐标没有超门；不能用global maxabs代替失败坐标统计。weighted的154961个超门坐标中，115388个在参考绝对值[0.01,1)、4422个在[1,100)、222个在(0,1e-6)，因此现有失败不能只归为接近零参考值问题。保存梯度均finite，None/连接零拓扑不一致为0。

现有资料没有八个独立端点的原始分量梯度，六张最终map只能确认差异已存在于weighted，不能区分GPU VJP算术与八项CPU累加各自贡献，更不能确定具体算子根因。下一项收窄为区分端点VJP与累加差异的版本化证据协议、资源成本和CPU准备；不自动启动新的GPU运行。完整两例GPU工程任务仍开放，不改阈值/预算、不进行优化器更新、pilot或长训练。质量维持`NOT_EVALUATED`、训练NO-GO/未授权，R006/R007原历史保持。归档索引和使用边界见[本次证据README](../../logs/rollout_combination_diagnostic_remote_20261010/README.md)。

## 工作台同步与操作层复核

[静态工程复核v2](../../logs/rollout_combination_diagnostic_remote_20261010/static_engineering_review_v2.json)为`NO_CURRENT_BLOCKER_NORMAL_PYTHON_ONLY`，覆盖操作脚本和CPU算术分析，科学FAIL保持；该状态不替代真实GPU等价结果。

工作台同步时Python3.9.13的native脚本入口曾报Non-UTF-8，但同一文件的UTF-8字节解码、bytes compile、AST.parse及tokenize编码检测均通过。保留[原失败回执](../../logs/rollout_combination_diagnostic_remote_20261010/workbench_encoding_failure_v1.json)与原字节快照，仅在workbench.py第二行补显式UTF-8声明解决入口编码识别问题；[修复回执](../../logs/rollout_combination_diagnostic_remote_20261010/workbench_utf8_cookie_repair_v1.json)验证除此ASCII声明外所有原字节保持，没有整文件转码或中文改写。修复后native status/check/update均exit0，生成后DASHBOARD回读推荐与本记录一致。

工作台当前26项开放/130项完成，0本地断链、正文24749单位、7/8组成部分、14引文；check仍列既有致谢缺失及开放项目任务。完整GPU检查任务继续开放，已完成纯CPU六map分析，下一任务仅版本化证据协议与CPU准备。97份绑定资产及R006/R007字节保持，工作台同步未触发新的研究执行。
