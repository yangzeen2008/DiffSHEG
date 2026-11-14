# C-010 结果与讨论 v73：前向中介单元在远端总账命令入口STOP，未启动模型

2026-11-09，续接[v72](2026-11-09-c010-results-discussion-draft-v72.md)唯一完整工作单元。**在准备223.844/480秒时因总账命令远端入口失败STOP；没有grant、模型/数组/权重读取或科学结果。** 不重试、修补候选、换版本、换解释器或转入下一批。诊断worker、Windows Job/watchdog和恢复闭包尚未完整实现，因此不能声称“实现完成”或“只差运行”。

证据根为[本次准备目录](../../logs/c010_mel_gain_forward_mediation_execution_CPU_20261109_v1/final_state.json)。旧v45/v63候选、所有STOP/claim/SHA/未知保持；默认推理和用户代码不改，无Git提交推送。

## 实际完成与减少的不确定性

固定两份v72合同及连接器、pin模块、纯组件的字节/SHA通过；本机现有`.venv`能发现paramiko与psutil，没有安装、下载或解释器回退。新增三个仅来源/元数据的准备脚本，未实现或执行研究worker。[依赖门](../../logs/c010_mel_gain_forward_mediation_execution_CPU_20261109_v1/source_and_dependency_gate.json)。

通过原固定连接器连接192.168.50.158，主机返回WIN-V3J7UIJ7742 / Administrator，远端元数据命令原生退出0；有PID与创建FILETIME回执。当前声明的三个同名prep/run/work根均不存在，Python进程清单为空，所以没有重复启动现有研究。这个结论只适用于当时的一次快照。[实际主机元数据](../../logs/c010_mel_gain_forward_mediation_execution_CPU_20261109_v1/metadata_probe_result.json)。

启动资源快照为free RAM 55,031,357,440字节、F盘free 295,028,813,824字节、CUDA:0报告RTX5080 / GPU-60228ff9-bfaa-52b8-512c-b51de6936c81 / free15,253MiB，超过合同启动门。该GPU身份来自本次主机读取，不复制旧GPU常数；未据此认证持续资源、模型加载峰值或CUDA运行。

因此本轮排除了“本机缺固定连接依赖”“当时目标主机不可达/身份不符”“当时启动空闲资源不足”和“已有同名研究在跑”四个候选阻塞；并未减少E9实际Mel响应或动作质量的不确定性。

## 实际失败与证据边界

第二个只读命令拟按106个来源根、当前c010目录和新根进行元数据去重总账，再读取三个主输入的文件大小。远端命令原生退出1、stdout为空，没有PowerShell角色身份或任何总账行；故**总账和输入footprint均UNKNOWN，不是超额已证，也不是通过**。没有打开旧封存文件内容，也没有传输研究文件。[失败结果](../../logs/c010_mel_gain_forward_mediation_execution_CPU_20261109_v1/quota_probe_result.json)、[原始STOP记录](../../logs/c010_mel_gain_forward_mediation_execution_CPU_20261109_v1/STOP.json)。

保存在JSON中的源可重新计算：第一次EncodedCommand总长3,270字符，第二次10,786字符；实现只检查了小于32,000，未对较短shell边界设门。Microsoft文档明确cmd.exe命令行上限为8,191字符。第二次长度超过该上限，**与命令运输层拒绝相容，是推断；当前证据没有读取远端SSH DefaultShell，不能把具体shell归因记作已证**。[Microsoft原始文档](https://learn.microsoft.com/en-US/troubleshoot/windows-client/shell-experience/command-line-string-limitation)。

错误流被实现直接按UTF-8 replacement解码，原始字节未落盘，部分中文已损失；不补造精确报错文本。两次命令均没有再次发送。停止后仅做本地已保存源/元数据及官方文档核验，未再访问服务器。

## 成本、退出与退化

准备时钟从首次单元动作起连续计，STOP在223.844秒；没有把剩余256.156秒当后续授权。完整准备设计上限480秒、420秒后不新启动、传输60秒子上限和研究360秒上限保持，研究grant未发、研究计时0。两个远端元数据往返在本地分别计1.875秒和0.359秒；这是包含连接的墙钟，不是远端CPU或纯网络时间。文件传输0；命令文本确经SSH发送，其UTF-16载荷分别2,402与8,040字节，wire字节与单独网络时间未测，不能宣称全部网络传输成本为0。

本机准备/探测helper已观察峰值18,374,656、39,968,768、40,005,632字节，均低于512MiB；没有持续全树资源证书。完整AD/更新/optimizer/joint/E/G/shared/九项/质量producer均0。未启动远端研究owner/worker/watchdog、无研究claim或新远端根；第二命令的预期PowerShell角色是否创建仍UNKNOWN。

退出收据有局限，保留而不宽免：工具观察的外层PowerShell退出分别0/0/1，未另存三个Python子进程原生exit；探测脚本调用共享identity函数时其source字段指向prepare_once.py，而非探测入口。退出时已知PID不再运行只证明当前存活状态，不能替代缺失的原生exit证书。bootstrap是内联源、没有预先文件SHA。本次关闭为STOP且这些门未通过，不伪记PASS或补旧neural未知。[执行与运输边界](../../logs/c010_mel_gain_forward_mediation_execution_CPU_20261109_v1/transport_and_exit_audit.json)。

收益仅是基础门的实测信息；代价为223.844秒准备、两次控制面往返和不完整实现。本轮没有任何动作质量收益，自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags及IO11/observer UNKNOWN、旧32MiB/180秒NOT_CERTIFIED、旧helper身份NOT_RECORDED保持。I/AT各755更新、v5回退1115/1039/1268及六比较17340成本/30核心保持。

## 解除条件与唯一下一

该once单元已关闭，不留下“继续实现/缩短命令/v2重试”的准备队列。未来若有新独立数值方案，必须在它自己的完整合同内证明控制命令长度/字节保留、真实入口源与PID创建身份、所有原生exit、总账和完整worker/Job/watchdog/恢复闭包；这些是解除条件，不是当前重启许可。本次传输入口真实失败计1次，与旧源码SHA或超准备时钟STOP分开，不虚增为三次同一阻塞。

唯一下一为**ONE_FROZEN_SOLVER_MIDPOINT_GAIN_IDENTIFIABILITY_SCREEN**：只读冻结FlowMatching采样器源码，手工核验实际60步节点与前缀夹持，检验“一个τ=0.5桥点的非零/零Mel响应足以判定完整rollout的增益敏感度、抖动或幅度失配”这一命题，构造或排除符合该数值求解器的抵消/漏检反例。仅来源与手工数学，不读取载荷、不模拟数值或访问远端；不把本次STOP当停止发现假说的理由。[下一单元](../../logs/c010_mel_gain_forward_mediation_execution_CPU_20261109_v1/next_single_unit.json)。
