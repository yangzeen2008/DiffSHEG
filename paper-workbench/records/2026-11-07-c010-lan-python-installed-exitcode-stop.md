# C-010 远端 Python 已安装、退出码空值 STOP 与定向修复

2026-11-07。按唯一当前队列真实执行 `Prepare-Lan-v2.py`，没有重跑旧策略/源码/CPU检查，也没有并发启动其它研究任务。固定主机指纹与原资源预检通过，远端空闲显存 15082 MiB。

## 实际结果与直接原因

本次耗时 **17.938 秒**，整体结论仍为 STOP。Python 官方安装器已下载，SHA256 `fb3d0466f3754752ca7fd839a09ffe53375ff2c981279fd4bc23a005458f7f5d`，Authenticode 为 Valid、签名者 Python Software Foundation。安装日志逐项报告 core/exe/lib/pip 成功、最终 `exit code: 0x0` 且不要求重启。

包装器在安装进程退出后读取 `.ExitCode` 得到 **null**，因此保守 STOP；原 null 保留，不能改写成已认证的原生安装器退出码 0。直接问题是 Windows PowerShell 的 Start-Process/重定向进程对象没有提前保留句柄，退出后可能无法读取退出码。[PowerShell 官方仓库问题与句柄缓存方法](https://github.com/PowerShell/PowerShell/issues/5421)与本次现象一致；不能因此宣称安装器本身失败。

停止后的只读实测进一步确认：

- 私有 Python `F:\study\DiffSHEG\.lan-runtime\python3913\python.exe` 已存在，签名 Valid、Python Software Foundation；可执行文件 SHA256 `07c96337729e3c4c986e8f5660a97cb475c4c04842606be2654b37892af57de9`。
- 该可执行文件在隔离/禁字节码模式下实际返回 Python 3.9.13、pip 22.0.4，executable/base_prefix 均指向本次私有目录，metadata 命令退出 0。检查了 venv/ensurepip/pip 可导入，没有导入 Torch 或研究模块。
- .venv 尚不存在，PyTorch/CUDA 栈没有开始安装，项目输入尚未迁移。没有模型读取、前向、整网VJP、优化器、生成、评分或新增质量证据。
- 已登记的安装器 PID 284084、其子进程 264484，以及外层 PowerShell 281400，均按各自记录的创建时间复核无匹配存活身份。原进程退出、安装日志和软件文件完整保留，未结束用户进程。

## 完成的必要修复

仅新增独立本地 `Prepare-Lan-v3.py` / `Prepare-Environment-v3.ps1`，不修改或复用 v1/v2 记录和身份：

1. 原生进程启动后立即缓存 `.Handle`，再等待；空退出码仍是 STOP，绝不通过类型转换将 null 当成 0。
2. 不重新安装已实测可用的 Python。v3 只在私有 Python 精确 SHA、签名和原版本核验通过后复用，从创建虚拟环境继续。
3. 新独立 bootstrap_v3 进入前精确核对前两次保留文件的冻结 SHA，并拒绝未知目录、重定向、已存在 .venv 或已使用 v3 根。迁移、版本、原科学数学与全部资源/质量门不变。

必要 CPU 验证实际提取 v2/v3 的原 Run-Process 函数运行小型子进程：旧函数在真实退出 0 时再次得到 null 并 STOP；新函数正确读取退出 0 并 PASS、读取退出 7 并 STOP。资源检查在该局部控制中替换为空操作，因此本项只验证原生退出码通路，不能冒充资源、安装或神经验收。v3 实际嵌入的预检脚本与环境脚本也只做了语法检查，未激活远端 v3。

## 唯一当前后续

`READY_AUTONOMOUS_LAN_PREPARATION_V3`。下轮执行 `.venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Prepare-Lan-v3.py`，继续同一个完整环境/合法白名单输入迁移工作单元，不重新安装 Python、不重跑已通过的检查、不需要用户口令。

累计余额：原正式 0.125 秒 + 首次准备 2.875 秒 + 本次 17.938 秒 = **20.938 秒**；总执行余额 **10779.062 秒**，原 900 秒准备余额 **879.187 秒**。不靠换身份重授阶段/总时间。保留所有 STOP；v3 如果真实失败，先读其具体日志定位，在确定修复与受影响必要验证后才可于后续轮独立有界续接。

本轮真实增量是 **Python 已在目标机器安装并可执行**，不是训练或动作质量结果。训练/生成/评分/质量增量均为 **0**。59 个原研究来源、755 步/完整评价范围、门控标签及封存输出边界未改变。

证据：[v2 整体 STOP](../../logs/c010_lan_environment_migration_20261107_v2/preparation_result.json) · [原生退出码 null 与已退出账本](../../logs/c010_lan_environment_migration_20261107_v2/remote_environment_state.json) · [软件与创建身份实测](../../logs/c010_lan_environment_migration_20261107_v2/installer_diagnosis.json) · [定向 CPU 结果](../../logs/c010_lan_environment_migration_20261107_v2/cpu_exit_control/result.json)。
