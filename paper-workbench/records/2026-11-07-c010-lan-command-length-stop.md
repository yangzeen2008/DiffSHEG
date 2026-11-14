# C-010 远端命令长度 STOP 与完整传输修复

2026-11-07。按当前队列真实执行一次 `Prepare-Lan-v3.py`，未重跑旧模块或并发启动研究任务。**0.453 秒 STOP**，预检命令退出 1、标准输出为空，原始 stderr 按目标代码页解码为“命令行太长。”。本次传入 Windows 默认 shell 的命令为 **13900 字符**，超过 [微软说明的 cmd.exe 8191 字符限制](https://learn.microsoft.com/en-us/troubleshoot/windows-client/shell-experience/command-line-string-limitation)。PowerShell 预检体未执行，远端 bootstrap_v3 未建立，安装、迁移及模型都未继续。

保留 v3 本地合同、源码、STOP 和原始字节，不原样重试。原 v1/v2、已安装并核验的 Python 均保持，不重装 Python。

## 本轮完整修复及验证

交付独立本地 `Prepare-Lan-v4.py` / `Prepare-Environment-v4.ps1`，没有激活 v4 部署。只更换新连接上的控制脚本传输：

- 使用已验证的 SFTP 在当前用户 Temp 中独占创建随机名、最大 256KiB 的控制脚本；仅传代码/控制元数据，无模型、数组或标签内容。
- 命令行只含文件路径绑定与 SHA 的短引导，固定不超过 4096 字符。脚本体不再放进 Windows 命令行，也不依赖 stdin EOF。
- 执行前用 .NET 读取文件并验证 SHA；UTF-8 BOM 适配 Windows PowerShell 5.1，0/非零退出码明确传播。命令退出后仅在文件 SHA 仍与本次创建值一致时删除该临时文件；改变或未确认退出的文件保留并记录。
- 原进程级策略、私有 Python 复用、创建身份/退出回读、旧文件 SHA、独立工作目录及科学/预算/资源门不改。

这次没有把每种保护或控制拆成研究里程碑；已连续完成整个传输缺口的实现与最少受影响集成，结果如下：

1. 最初 stdin EOF 原型在真实 SSH 上 20 秒超时，保留原型和 STOP。四个本地控制到达 traceback 前的完成只是控制流推导，没有完整 PASS 回执；没有声称远端传输通过。该 CPU 原型遗留 PowerShell PID 288168，经精确命令及创建时间核对后强制清理并回读无匹配存活身份；其强制退出不冒充自然退出。
2. 改为文件传输后的首次 CPU 控制因本机子 PowerShell 无法自动载入 Get-FileHash，在第一个控制停止；旧源码、stdout/stderr 和 STOP 保留。短引导改为仅依赖 .NET 的 SHA256 后，只验证受影响的新传输，不重跑旧研究套件。
3. 最终实际通过本机真实 cmd.exe 的长脚本返回 0、长脚本返回 7、中文/空格/引号文本、SHA 不匹配拒绝四项。所用短命令约 2196–2208 字符。
4. 同一最终文件传输函数经固定指纹 SSH 实际传输并**只解析**完整 5002 字符的真实 v4 预检源码，远端回读 SHA 与本地一致；短命令为 2132 字符。没有执行预检体或建立 v4 根。解析命令 PID 285808 与创建时间已核对退出；两份随机临时文件退出后均经 SHA 核对删除。只读验证还确认远端 v3/v4 根均不存在。

这只证明受影响的命令传输与源码绑定已通，不是软件安装完成、完整神经通路或质量验收。已有私有 Python 是上一轮的真实安装收益，本轮没有重跑其安装或旧退出码/策略套件。

## 唯一后续及累计预算

`READY_AUTONOMOUS_LAN_PREPARATION_V4`。下轮直接执行 `.venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Prepare-Lan-v4.py`，继续同一个完整环境/最小白名单输入迁移单元，不问用户、不重复控制、不增加其它准备项目。原 v3 失败身份不复用，v4 当前未激活。

累计执行：0.125 + 2.875 + 17.938 + 0.453 = **21.391 秒**；总余额 **10778.609 秒**，原准备余额 **878.734 秒**，不重授 900 秒或 3 小时。上述 CPU/只读排障单列证据，不是新正式 owner/claim。原 59 研究来源、I/AT各755步、完整原自动评价、门控标签/封存输出及全部资源和质量门不变。

本轮训练/生成/评分/新增质量证据均 **0**。直接阻塞已定位并完成最少必要实际传输验证；没有把技术通过当成动作质量改善。

证据：[v3 实际 STOP](../../logs/c010_lan_environment_migration_20261107_v3/preparation_result.json) · [长度与错误原文](../../logs/c010_lan_environment_migration_20261107_v3/transport_diagnosis.json) · [CPU 原型强制清理](../../logs/c010_lan_environment_migration_20261107_v3/cpu_eof_cleanup.json) · [最终 CPU/SSH 传输结果](../../logs/c010_lan_environment_migration_20261107_v3/file_transport_cpu_and_ssh.json)。
