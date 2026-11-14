# C-010 远端部署首次 STOP、直接修复及同预算续接

2026-11-07。用户明确要求“开始按计划推进吧”。已通过 automation_update 将同一 automation-2 从 PAUSED 恢复为 ACTIVE，保留目标聊天、周期与既定授权，不再等待人工口令。

## 真实执行结果

已实际执行一次独立的软件环境/合法输入迁移入口 `tools/lan-training-setup/Prepare-Lan.py`，本次记录目录 `logs/c010_lan_environment_migration_20261107_v1/`。固定指纹 SSH 登录和远端新根预检成功，显存当时空闲 15082 MiB；远端只建立 `F:\study\DiffSHEG\.lan-runtime\bootstrap_v1` 并传入四个小型配置/脚本文件。原正式 v1 root/claim/STOP 未触碰，没有复制旧 .venv 或覆盖用户文件。

2.875 秒后入口 STOP，安装命令退出码 1。直接原因是远端 PowerShell 五个执行策略作用域均为 Undefined，默认 Restricted，而新部署入口没有传入进程级脚本策略参数。PowerShell 在进入 `Prepare-Environment.ps1` 之前拒绝执行，报 UnauthorizedAccess / 系统禁止运行脚本。不是 GPU、网络下载或模型失败。

停止后真实只读复核确认：目标私有 Python 不存在，.venv 不存在，预检 PID 265760 已不在运行，目标新根只有上传的四个文件且 SHA 已保存。没有执行 Python 安装器、pip、Torch、模型、训练、生成或评分。安装命令外层 SSH 退出码已知，但该被拒绝外层 PowerShell 当时没有登记 PID/创建时间，因此不能补称此身份经过创建时间退出认证；“安装子进程 0”来自脚本体未执行的直接停点证据。后续入口补存命令身份，已有证据不改写。

## 已完成的定向修复

保留全部 v1 源码、远端目录和 STOP，未原样重启。新增独立本地 `Prepare-Lan-v2.py` 与 `Prepare-Environment-v2.ps1`：

- 远端 PowerShell 仅本进程使用 `-ExecutionPolicy RemoteSigned`，不改机器或用户全局策略；如果 MachinePolicy/UserPolicy 受管理则拒绝部署，不覆盖组织策略。
- v2 使用独立日志根和远端 bootstrap_v2；进入已有项目根前，只允许前次已核对的四个 v1 文件及其精确 SHA，保留旧文件；私有 Python/.venv 必须仍不存在，未知内容/路径重定向或已使用的 v2 身份均 STOP。
- 引用本次累计预算，未重授 900 秒准备或 3 小时总额：正式旧尝试 0.125 秒，加本次准备 2.875 秒，剩余总执行预算 **10797.0 秒**，准备余额 **897.125 秒**。本轮其余只读诊断及针对启动参数的 CPU 校验单列为排障证据，没有新正式 owner/claim。
- 新版本冻结软件引导源码 SHA，命令创建身份落盘；软件子进程的初始/后续创建时间均使用 CIM 表达，退出回读与终止只匹配这些已记录身份。仅修受新连接影响的部署缺口，不改 59 个研究来源或原损失/评价数学。

必要定向 CPU 验证已实际通过：本地小型 PowerShell 文件在进程 Restricted 策略下退出 1，在进程 RemoteSigned 下退出 0 并打印唯一控制文本；没有修改任何全局/远端策略。v2 Python/PowerShell 语法与累计预算绑定检查通过。首次生成脚本使用 Python 3.9 不支持的 write_text(newline=...) 参数失败于写入前，改为 write_bytes 后生成成功；这是工程错误，不是远端尝试或研究结果。原模型验收和旧 CPU 套件未重跑。

v2 目前**只在本地交付，未激活、未建立远端 v2 身份、未开始安装或新模型尝试**。按“真实失败后只能在后续轮独立有界续接”的规则，下一次循环直接执行这一已修复版本，不需用户再发开始口令，不再重复策略核查/语法/旧模块验证。

## 当前唯一后续

`READY_AUTONOMOUS_LAN_PREPARATION_V2`。续接同一个远端环境/最小白名单输入迁移工作单元，命令：`.venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Prepare-Lan-v2.py`。阶段余额 897.125 秒，全部执行余额 10797.0 秒；冻结的 I/AT 各755步、完整评价、RSS16GiB/CUDA10/11GiB/family32GiB/单检查点3GiB及停止规则不变。新版本如果失败，继续保留 STOP 并先定位具体日志，不原样重试或批量准备版本。

本轮训练/生成/评分/新增质量证据均为 **0**。真实增量是首次远端部署执行、明确失败原因与可执行的定向修复；不是模型改进证据。

证据：[本次 STOP](../../logs/c010_lan_environment_migration_20261107_v1/preparation_result.json) · [远端诊断及四文件 SHA](../../logs/c010_lan_environment_migration_20261107_v1/stop_diagnosis.json) · [定向 CPU 结果](../../logs/c010_lan_environment_migration_20261107_v1/execution_policy_cpu_fix.json)。
