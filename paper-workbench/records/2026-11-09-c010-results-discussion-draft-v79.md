# C-010 结果与讨论 v79：原生E残差执行在元数据回执失败后STOP

2026-11-09，续接[v78完整设计](2026-11-09-c010-results-discussion-draft-v78.md)的一次实现单元。**准备时钟340.300/480秒时，远端元数据脚本在finally写子进程回执失败，原生退出1；没有grant，原生E残差的有限case零假说未检验。** 实际只完成元数据入口及运输部分，完整LAN owner/Job/watchdog/neural worker尚未实现，不将它称为完整实验或动作质量进展。[执行判决](../../logs/c010_native_E_residual_time_execution_CPU_20261109_v1/execution_verdict.json)。

## 实测证据与解释边界

五份冻结合同与固定连接器/传递依赖/pin摘要在连接前核验。只访问授权192.168.50.158及固定ED25519 pin，远端实际入口回执为WIN-V3J7UIJ7742上的独占新工作根；未碰其它服务器或旧封存载荷。准备期的scope说明把“声明但未创建的总账候选根”明确记ABSENT/0，必需输入缺失/不可访问/reparse仍STOP；该说明在探测前落盘，没有覆写五份合同或扩大预算。

三份长文件经独占SFTP与逐字节回读，实际短命令249字符，远低于6000上限。原始远端stdout为0字节、stderr405字节，均保留，远端PowerShell原生退出1。stderr明确指向metadata.ps1第66行finally中的`NewJson 'metadata_children.json' @($children)`，参数类型不匹配。metadata_result.json及metadata_children.json均未取得；finally错误会掩盖原try/catch结果，因此**此前总账扫描究竟成功还是另有错误仍UNKNOWN**，不能将失败全归因于运输、数据、模型或资源不足，也不能声称配额通过。[原始stderr](../../logs/c010_native_E_residual_time_execution_CPU_20261109_v1/remote_metadata.stderr.bin)。

runtime元数据实际读回Python3.9.13、Torch2.7.1+cu128、NumPy1.26.4、SciPy1.13.1、lmdb2.2.0、psutil7.2.2、wandb0.24.2，未import Torch或执行研究计算。GPU0快照UUID为GPU-60228ff9-bfaa-52b8-512c-b51de6936c81，free15266/total16303MiB；这不能认证完整启动门、运行时资源或GPU无冲突。缺少完整总账，family32GiB/input40GiB和RAM/disk门均未获认证。原生API文档版本不能代替实际安装版本。[runtime原始JSON](../../logs/c010_native_E_residual_time_execution_CPU_20261109_v1/runtime.stdout.bin)。

## 真实角色、代价与未闭合部分

本机supervisor记录启动器PID38924/创建FILETIME134386899820234525，捕获其退出21；实际controller自报PID27644/FILETIME134386899821120329，两者同入口SHA却不是同一进程。不能把启动器退出21当实际Python原生退出；后者仍UNKNOWN。远端PowerShell实际PID283172/FILETIME134386899866669987及入口SHA已记录，退出1来自SSH原生通道。runtime元数据实际PID277324可读回，但其创建/原生退出以及两次nvidia-smi子进程身份/退出因回执失败未认证。没有把PID消失、外层工具退出1或stdout成功当作完整退出证明。

准备从首次源写入09:20:51UTC连续计时，controller记录STOP时340.2997775秒；元数据连接/执行区间6.687秒。三文件上传加readback的计时子段约0.015秒、20124字节，**排除stage manifest、连接和下载，不能冒称全部传输耗时或认证60秒子cap**。controller自报峰RSS40435712字节；supervisor启动器峰RSS字段为null，不补0。所有原始流、STOP、claim、SHA与时钟保持。[时间和资源边界](../../logs/c010_native_E_residual_time_execution_CPU_20261109_v1/time_and_resources.json)。

实际模型/数组/父权重读取、joint/E/G/shared/HubERT前向、原九项标量、AD、optimizer、更新、完整采样、质量评分均0。360秒研究预算没有激活。没有恢复一个从未创建的研究模型；不能据此补齐原neural最终RNG/flags或其它旧未知。STOP后不重试、改v2、regrant、改容差、补装依赖或延长准备，不留接口实现队列。

## 收益、退化、未知与唯一下一

本轮消除了两个工程不确定性：249字符文件入口确已执行并取得当前runtime元数据；实际venv启动器与Python PID不同，旧式只监督启动器不能满足真角色退出门。新增明确失败是回执序列化及身份闭合缺口。它们不支持任何FM抖动/幅度因果结论，当前E9残差的均值、跨time差异、原九项和全部动作质量仍未测。

没有动作收益或退化新观测。I/AT各755更新、v5回退1115/1039/1268、六比较17340成本/30核心、全部REGRESSION_STOP与H_P_DEFICIT_ONLY=false保持；自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN、IO11/observer UNKNOWN、旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED及所有null保持。294条前序源/文档/结构化摘要绑定全数复核保留；没有读取封存输出，默认推理、用户代码、权重与Git不改。

本单元一次失败已经收束，无需再等第三次或重复探测。解除本次执行路线需要新的直接证据及完整新合同，不能把剩余139.7秒或旧3小时余额续作预算。唯一下一转**ONE_NATIVE_E_RESIDUAL_REPLAY_INTERVENTION_IDENTIFIABILITY_REVIEW**：只读冻结源并手工分析“同case原生R加回干净E”的残差重放是否真的构成新G条件干预，以及跨case置换改变了哪些联合依赖/标签与context关系。v77给残差来源恒等式，v76给原文增强证据；此处单独审查候选干预是否等价于现有条件，不重做其分布或论文结论。无载荷/模型/远端/模拟/训练/新预算或准备队列。[唯一下一](../../logs/c010_native_E_residual_time_execution_CPU_20261109_v1/next_single_unit.json)。
