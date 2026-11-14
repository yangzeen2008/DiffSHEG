# E161：目标主机零更新GPU检查的联合等价门失败

记录：R-2026-10-10-006；实验E-161；决策D-111。承接[R005本地Linux预检与旧入口阻断历史](2026-10-10-gpu-combination-execution.md)及[R004冻结范围](2026-10-10-gpu-combination-executor-preparation.md)。真实执行、失败归档回收及模型外终态审计均已结束，正式状态为 **TERMINAL_GPU_RUN_REJECTED**；该状态表示已确认运行未接受。

本次真实GPU执行在Scott/144123/cold_start的联合等价门抛出异常，worker非零退出；self_history未开始，完整案例为0/2，最终`accepted=false`。外层及GPU父监督均确认所属进程清理完成。当前只能确认该冻结工程检查未接受，不能定位梯度坐标、None拓扑、生成/入口输出、B1、原CFM标量或八终点值中的具体失败分项。质量仍`NOT_EVALUATED`，训练未授权，优化器更新0。

## 目标身份与执行前证据

用户提供当前目标入口后完成认证，凭据不写入本记录、材料包或命令参数。[只读目标清单](../../logs/rollout_combination_remote_20261010/target_inventory_1791635615925579800_result.json)的`nvidia-smi`报告为NVIDIA GeForce RTX4090、总显存49140MiB、空闲48509MiB，无GPU计算进程；Python3.9.25、Torch2.1.0+cu121、NumPy1.26.4、SciPy1.13.1。此处按目标实际查询记录环境，不外推标准硬件规格。

目标原E9/E140相关目录未找到已绑定E9，故在新独占根`/root/autodl-tmp/diffsheg_e161_combination_20261010`传入本地冻结E9。[完整目标环境预检](../../logs/rollout_combination_remote_20261010/complete_target_preflight_1791635981499218800_result.json)确认传入文件1878148394字节、SHA256为`7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9`，空闲GPU、目标运行环境及根路径符合入口要求；该预检未反序列化研究模型或初始化CUDA。

首次部署默认材料、86份源码及检查点校验已通过，但最小包缺`tests/__init__.py`与`tests/regression/__init__.py`，安装环境中的同名`tests`遮蔽本地测试包，发生一条测试模块加载错误。[初次部署返回](../../logs/rollout_combination_remote_20261010/deploy_1791636013327933600_result.json)及[原失败Linux回执](../../logs/rollout_combination_remote_20261010/collected_v1/linux_preflight_receipt.json)保留；该次未启动研究GPU检查。

操作层只补上传本地既有包标记，62/69字节及固定SHA另记清单，不修改86份冻结研究源码或协议。`tests/__init__.py`SHA为`a950d84986278f80833716273ea105a002b9be84dd64146369ff66e1777f3ce5`，`tests/regression/__init__.py`SHA为`e00199e9c7c11353e11d8b732251bf6ad01f3cf21a85e75d8e225afe8789a4ab`。

| 目标端门 | 实际结果 | 原始证据 |
|---|---|---|
| 默认协议与材料验证 | `VALIDATED_NOT_EXECUTED`；同协议SHA、根内E9硬链接及包标记身份保持 | [CPU预检v2返回](../../logs/rollout_combination_remote_20261010/target_cpu_preflight_v2_1791636206102526400_result.json) |
| 目标Linux监督器 | 18项，17通过/1 Windows专属跳过，0失败/错误，6.112076秒；torch未导入、研究模型未反序列化 | 同上，原失败保留，成功回执使用`linux_preflight_v2_receipt.json` |
| 目标外层监督 | 6项全部通过，1.472165秒；CUDA未初始化、真实GPU`NOT_RUN` | 同上，`outer_linux_preflight` |
| 目标合成runtime | 8项全部通过，18.010397秒；禁止torch.load、CUDA未初始化、研究模型未反序列化 | [runtime CPU返回](../../logs/rollout_combination_remote_20261010/target_runtime_preflight_1791636263937534700_result.json) |

上述目标CPU结果只关闭执行前环境与合成契约门，不预告实际E9 GPU的逐坐标等价结果。R005的WSL本地结果与operations_v1快照继续保留原历史，不替换成目标主机已通过。

## 真实执行与负终态

[启动回执](../../logs/rollout_combination_remote_20261010/launch_1791636548652502300_result.json)为`E161_TWO_ZERO_UPDATE_CASES_STARTED`，outer PID4170、start_ticks1970219109、启动unix1791636549.0283577。协议SHA256保持`ca716ee4ad7b847f6f404b0b936559ae3a71930ca41b4383483c7f4c2ab12da2`；预定两例、19800场调用、每例1800秒/全程3600秒、0更新、无自动重试或扩时。

[最后终态轮询](../../logs/rollout_combination_remote_20261010/poll_1791637683408175300_result.json)同时包含外层、GPU父监督、最终心跳、拒绝回执、停止原因、日志尾与GPU退出检查：

| 证据层 | 已观察终态 |
|---|---|
| 外层进程 | `OUTER_STOP_INCOMPLETE`，exit2；有效执行1134.393020秒，含清理1134.396304秒；timeout=false、interrupted=false；cleanup.verified=true、remaining_running_pids=[]、identity_changes=[] |
| GPU父监督 | `STOP_INCOMPLETE`，completed=false、worker exit1、`WORKER_EXIT_NONZERO`；elapsed1134.206171秒；cleanup_verified=true，无剩余运行/僵尸进程，budget_extension=false |
| 最后心跳 | cold_start、stage=`state_after`；CPU梯度存储3745013376字节、CUDA allocated1967758848字节，optimizer_updates=0 |
| 最终接受 | `accepted=false`、stage=`gpu_worker`，reason=`WORKER_EXIT_NONZERO` |
| 停止原因 | `RuntimeError: Fresh parameter-coordinate/None/output/B1 equivalence failed; tolerances are unchanged` |
| 案例与GPU清理 | completed_case_ids=[]；GPU查询利用率0/显存占用0、空闲48509MiB，无GPU计算进程 |

父监督观察到进程树RSS峰值10078924800字节、worker报告CUDA allocated峰值2678290432字节、CPU梯度存储峰值3745013376字节。它们是本次失败执行中的资源观测；墙钟包含启动、哈希、加载、执行与监督，不能作为成功cold案例成本、self成本、训练更新吞吐或生成效率实测。

异常发生在runtime返回报告与原始向量之前。回收的[run目录](../../logs/rollout_combination_remote_20261010/collected_v1/run)严格只有7个文件：acceptance_receipt、heartbeat、parent_receipt、stop_requested、stopped、supervisor_receipt六个JSON及worker.log；没有result、cases、raw、report、review或worker_finish。完整场调用计数验证为`NOT_REACHED`，9600/10200及19800只是冻结预算，不能声称本次cold已验证9600次调用或完整fresh参照计数。最后的`state_after`阶段或0更新心跳不能代替独立模型/Adam/RNG状态与逐坐标复算。

## 失败归档、独立终态审计与封存

[远端归档回执](../../logs/rollout_combination_remote_20261010/archive_results_1791637759978852800_result.json)确认30个文件、tar133120字节，SHA256为`70142b7885fffeb0b455be61029a56b58cc4a8667665e34665d1c213e90c8d1c`；86份绑定源码与检查点磁盘字节保持，执行后GPU计算进程为空。[本地收集回执](../../logs/rollout_combination_remote_20261010/collected_v1/collection_receipt.json)逐成员哈希全部通过，状态`PASS_TRANSFER_ARCHIVE_ONLY`，不加载模型，也不接受GPU或梯度结论。

[最终模型外终态审计v2](../../logs/rollout_combination_remote_20261010/collected_v1/final_acceptance_audit_v2.json)为`terminal=true`、`passed=false`、`TERMINAL_GPU_RUN_REJECTED`。7项证据检查全部通过：传输及成员身份、旧v1审计保留、外层终态与所属清理、冻结本地协议、86源码/E9/协议身份、明确接受回执、明确拒绝与阶段监督。唯一失败为`gpu_run_accepted / RunRejected`，确认此次未显式接受；7项证据核对通过不构成GPU等价通过。审计`coordinate_verifier_ran=false`、`model_loaded=false`，没有原始梯度可供独立坐标复核。

[独立终态链复核v2](../../logs/rollout_combination_remote_20261010/independent_terminal_review_v2.json)再次确认0/2、0更新、明确拒绝与完整清理，并将[后续退出轮询](../../logs/rollout_combination_remote_20261010/poll_1791637879484175100_result.json)中的关键终态对象与归档一致性核对；GPU利用率0、占用0MiB、空闲48509MiB，无计算进程。该复核明确`raw_coordinate_review=NOT_RUN_NO_RAW_ARTIFACTS`、`independent_review_supervision=NOT_STARTED`及`field_call_count_validation=NOT_REACHED`，只确认负终态证据链，不进行模型加载、梯度复算或GPU重跑。

保留[原审计源码v1](../../logs/rollout_combination_remote_20261010/final_acceptance_audit_v1.py)与[原审计回执](../../logs/rollout_combination_remote_20261010/collected_v1/final_acceptance_audit.json)：v1将协议sidecar按裸SHA比较，对真实`<SHA>  protocol.json`格式误报身份不符。v2只修正模型外审计的完整sidecar格式及本地/归档字节一致检查，不修改研究源码、科学阈值或运行结果，也没有GPU重跑。

[最终接受器CPU契约回执v3](../../logs/rollout_combination_remote_20261010/final_acceptance_cpu_v3_receipt.json)及[日志](../../logs/rollout_combination_remote_20261010/final_acceptance_cpu_v3.log)记录21/21通过：unittest35.191秒、回执全程35.203秒。测试使用明确的坐标验收器stub、未导入torch、未读取真实collected_v1；它只验证运维终态接受规则，不代表真实原始梯度已通过，也不是新增GPU执行。

两SSH操作会话均已quit并exit0；执行后归档检查与后续GPU回读仍为空。本轮操作与证据由[operations_v2封存清单](../../logs/rollout_combination_remote_20261010/operations_manifest_v2.json)绑定，包身份以该清单为准；R005与operations_v1原历史保持。

## 结论与下一步范围

本次按冻结容差失败退出，不接受两例工程检查，也不关闭完整两例GPU实测任务。联合门除梯度/None、生成与入口输出、B1之外，还比较两路径原CFM标量及八终点值；失败分项和原始向量均未保存，不能把报错定位到其中任何一项，也不能声称某个模型层错误或科学训练配方无效。目标CPU8项通过与实际GPU联合门失败分别保留。

后续仅准备失败证据分项可观测的新协议：记录联合门各布尔分项、逐参数坐标/None/连接零与非有限分类、输出/入口历史/B1及原损失/终点值的身份，并在预算内保留可独立复算的失败证据。任何绑定研究源码变更须另建协议版本；不得修改旧协议sidecar使旧实验继续。

当前不GPU重试、不放宽`rtol=1e-4, atol=1e-6`或输出门、不选择科学lambda或自动进入单步更新、pilot、长训练。质量维持`NOT_EVALUATED`、training_authorized=false。D111与台账登记本次已确认的负终态；下一项限于准备分项可观测的新协议，不关闭完整两例GPU工程检查任务。
