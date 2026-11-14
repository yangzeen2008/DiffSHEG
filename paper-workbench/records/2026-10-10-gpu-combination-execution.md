# E161：Linux预检与GPU执行入口阻断

记录：R-2026-10-10-005；实验E-161；决策D-110。承接[R004执行准备与冻结范围](2026-10-10-gpu-combination-executor-preparation.md)。本轮完成本地WSL Ubuntu的Linux CPU监督器预检及外层进程监督检查；已知SSH入口探测未获得SSH banner，未认证、未执行远端命令。当前状态为 **WAITING_TARGET_SSH_GPU_NOT_RUN**。

## SSH入口与实际执行状态

[只读入口探测回执](../../logs/rollout_combination_remote_20261010/endpoint_probe.json)覆盖历史westb端口13352和仓库配置westd端口22722，两者均为`ssh_available=false`、空SSH banner；`credentials_sent=false`、`remote_commands_executed=false`。该结果只说明本次探测未取得可用SSH入口，不判定远端主机故障原因。

本轮未登录目标服务器，未部署、启动研究模型、计算真实GPU梯度、保存研究候选权重或执行优化器更新。两例GPU执行为`NOT_RUN`，没有真实GPU成本或逐参数等价结论。下一步等待当前有效SSH入口；目标Linux主机的CPU预检仍未完成。

## 本地Linux CPU预检证据

在本地WSL2 Ubuntu、Python3.8.2环境运行冻结版本的监督器回归，仅使用CPU合成子进程。冻结监督器与测试源码前后哈希相同，未导入torch或CUDA。

| 检查范围 | 实际结果 | 时间与证据 |
|---|---|---|
| 冻结Linux监督器回归 | 18项，17通过、1项Windows专属共享句柄检查跳过；0失败、0错误 | [完整stderr](../../logs/rollout_combination_remote_20261010/linux_preflight_wsl_ubuntu_v1_stderr.txt)：unittest6.469秒；[预检回执](../../logs/rollout_combination_remote_20261010/linux_preflight_wsl_ubuntu_v1_receipt.json)：预检全程6.532756秒 |
| 实际监督调用清理 | 19份supervisor回执均`cleanup_verified=true`；无剩余运行或僵尸进程 | 上述回执包含逐次调用、停止原因及所属PID观测 |
| 原WSL入口退出复核 | 原命令exit0，所属子进程数0，单次执行、无重试 | [root_exit复核](../../logs/rollout_combination_remote_20261010/linux_preflight_wsl_ubuntu_v1_root_exit.json) |
| 外层Linux进程监督v5 | 6项通过，0失败、0错误；torch未导入、CUDA未初始化、真实GPU`NOT_RUN` | [最终回执](../../logs/rollout_combination_remote_20261010/outer_linux_cpu_v5_receipt.json)：1.365884967秒；[日志](../../logs/rollout_combination_remote_20261010/outer_linux_cpu_v5.log) |
| 最小包本地真实部署演练 | `PASS_CPU_DEPLOYMENT_SHADOW`；解包321个文件，86份冻结源码及公开材料验证通过；E9独占硬链接、根路径约束及完整哈希通过，暂存目录清理通过 | [部署演练回执](../../logs/rollout_combination_remote_20261010/deployment_shadow_receipt.json)：约2.156秒；不反序列化研究模型、不导入torch、真实GPU`NOT_RUN`、更新0 |

18项测试包含正常两例完成、主进程退出但后代仍活跃、已观察逃逸后代清理、失效或畸形心跳、伪造完成身份、进程树RSS及墙钟停止等负控制。测试中预期的`STOP_INCOMPLETE`表示成功拦截合成异常，不能当作研究模型执行记录；19次监督调用不是19个独立研究案例，也不与R004的87项Windows相关检查相加宣称全仓回归规模。

原始[WSL后检查](../../logs/rollout_combination_remote_20261010/linux_preflight_wsl_ubuntu_v1_postcheck.json)保留了退出root与新检查进程数值PID相同的观测；[后检查评估](../../logs/rollout_combination_remote_20261010/linux_preflight_wsl_ubuntu_v1_postcheck_assessment.json)解释该PID已被新检查进程使用。最终root_exit回执使用明确空数组记录无所属子进程，避免将旧评估中PowerShell空投影`[null]`解释成残留子进程。

WSL结果只支持本地Linux进程监督路径的CPU检查，不代替目标GPU主机的内核、权限、`/proc`、pidfd和清理行为预检；它也不提供父进程死亡时的内核级自动收容保证。

## 已准备操作入口与冻结身份

已准备[目标事实预检](../../logs/rollout_combination_remote_20261010/preflight.py)、[部署](../../logs/rollout_combination_remote_20261010/deploy.py)、[启动](../../logs/rollout_combination_remote_20261010/launch.py)、[轮询](../../logs/rollout_combination_remote_20261010/poll.py)及[归档](../../logs/rollout_combination_remote_20261010/archive_results.py)脚本，本轮均未远端执行。[操作与完整接受说明](../../logs/rollout_combination_remote_20261010/README.md)列出逐步入口、目标端18+6项CPU预检、归档回收及最终接受条件；入口需先核验目标主机空闲GPU、冻结身份和CPU监督器预检，再允许显式GPU执行。

本地部署演练实际在独立暂存根目录解包既有最小材料包，核对321个解包文件、86份冻结源码、协议与公开材料；将已有E9以独占硬链接置于该根内，验证根路径约束和完整检查点哈希，没有复制或反序列化权重。回执的`checkpoint_materialization=EXCLUSIVE_HARDLINK_NO_DATA_COPY`、`checkpoint_digest_validated=true`、`root_confinement_passed=true`、`materials_validated=true`及`scratch_cleanup_verified=true`均通过。该结果只证明本地材料包与部署身份验证流程，不证明目标主机已部署、具备运行环境或通过18+6项现场CPU预检。

[外层监督器](../../logs/rollout_combination_remote_20261010/outer_supervise.py)先启动bootstrap Python并通过SIGSTOP暂停，确认pidfd及进程开始时间所绑定的所属身份后，才通过SIGCONT恢复并exec实际命令；所属身份初始化失败时不执行科学命令。pidfd与开始时间检查防止PID复用后把无关新进程组纳入所有权或误发信号。最终6项CPU检查覆盖正常退出、挂起并忽略TERM的后代、主进程退出后逃逸后代、超预算完成、初始化失败不执行请求命令，以及复用leader PID时不得治理或信号无关进程组。外层总有效执行时限固定3600秒，不自动重跑案例或扩时；固定清理宽限不构成有效计算预算延长。该层是进程生命周期保护，不替代冻结worker内的每例1800秒和资源门。

保留早期[v3四项通过回执](../../logs/rollout_combination_remote_20261010/outer_linux_cpu_v3_receipt.json)及[v4开发回执](../../logs/rollout_combination_remote_20261010/outer_linux_cpu_v4_receipt.json)、[v4日志](../../logs/rollout_combination_remote_20261010/outer_linux_cpu_v4.log)。v4的5项检查中，超预算完成夹具有一次时序失败；v5将夹具等待bootstrap恢复后再延迟，并新增PID复用负控制，最终6项全部通过。该开发迭代均为本地CPU合成进程检查，不是研究GPU案例重跑，也未改变冻结科学案例、容差或预算。

[冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_combination_v1/protocol.json)SHA256保持`ca716ee4ad7b847f6f404b0b936559ae3a71930ca41b4383483c7f4c2ab12da2`；本轮只读复核86项绑定源码全部与冻结哈希相同。Scott/144123 cold/self、完整RK4/50、9600/10200场调用、E9完整Adam及1/8工程系数均保持原范围，未修改协议、源绑定或容差。

## 当前准入结论

当前仅关闭本地WSL Linux监督器、外层CPU检查及本地最小包部署演练项。目标主机18+6项CPU预检、两例真实GPU执行、原始六组梯度坐标复核、真实时间/内存成本及最终`acceptance_receipt.json`仍未取得，因此不能给出`PASS_GPU_ZERO_UPDATE_COMBINATION_ENGINEERING_ONLY`。

质量维持`NOT_EVALUATED`，`training_authorized=false`，真实GPU为`NOT_RUN`。正式科学lambda、稀疏频率、联合质量门槛仍未选择，不自动启动单步更新、pilot或长训练。该记录不填入论文正式主结果、消融或同条件效率表。

取得有效SSH入口后，先核验目标事实并在目标Linux主机重新运行CPU预检；通过后才可按原协议串行执行两例。完整通过必须同时满足552参数全部坐标、None/精确零及状态门、预算、GPU与独立CPU监督回执、清理及最终`accepted=true`。任一步失败按实际阶段停止并保留原始证据，不通过重试、扩时或放宽阈值升级结论。
