# C-010 虚拟环境已就绪、CUDA 包 DNS STOP 与确定路径修复

2026-11-07。按唯一队列真实执行一次 `Prepare-Lan-v4.py`，保留所有早期 STOP，没有重跑旧策略/退出码/传输/模型检查或重复启动。当前文件传输、命令长度和原生退出码通路实际通过，资源预检空闲显存 15177 MiB。

## 实际运行增量

本次耗时 **20.422 秒**，整体仍为 STOP。已完成并取得真实原生退出码 0：私有 Python 核验、创建 `.venv`、安装 pip25.1.1/setuptools60.2.0/wheel0.45.1。随后 `cuda_stack` 的 pip 进程退出 1；直接日志为请求 `download-r2.pytorch.org/...torch-2.7.1...whl.metadata` 时 `getaddrinfo failed / Errno 11001`。不是模型或 CUDA 算子失败，也没有依据将其解释为 wheel 不支持新显卡。

停止后实际核查确认：

- `.venv` 可执行 Python 3.9.13，base_prefix 精确指向本次私有 Python；已安装分发只有上述三个打包工具，没有 Torch/NumPy 或其它研究包。
- venv python.exe 签名 Valid、Python Software Foundation，SHA256 `3515e307cf21fe8f37112b3a6e79c3c3b50aa202cc000df4bbf3343f083a2f70`。pyvenv.cfg 为 106 字节，SHA256 `222e7439aeb3b2f39ee84cc0569373f3ffc61dc751aa41eed337c8b38f1f5154`，隔离系统 site-packages，指向正确私有 base。
- 12 个已登记软件进程与外层 PowerShell 共 13 个身份均按创建时间复核无匹配存活。原生软件账本同时保留“极短 Python 核验在 CIM 观察前已退出”的单独事实，不把该 PID 补称 CIM 登记。
- 本次两份随机控制脚本都在命令退出且 SHA 匹配后清理。原 v4 目录、原始 stdout/stderr 和 STOP 保留。

模型读取、前向、整网VJP、优化器、输入迁移、训练、生成、评分及新增质量证据全部 **0**。当前收益仅为目标机器已有可复用的独立虚拟环境和打包工具。

## 直接原因复核和修复依据

原 pip 失败瞬间的 DNS 错误保持，不用随后网络读数改写历史。只读复核时目标机已能解析该 R2 域名，并从 R2 和 `download.pytorch.org` 的同一 torch wheel 地址取到 HTTPS 206 与 ZIP 头；这是外部条件确实改变的新证据。

为避免继续依赖索引跨域的 metadata URL，选择**同版本官方主站直链**，不改 DNS、代理、防火墙、证书验证或软件版本。三个精确 Windows/cp39/CUDA12.8 wheel 的发布 SHA 已从官方索引提取并冻结：

- torch2.7.1：`9eadb0a49ae383b2d20e059b8614485cf216f3ebd13c4f401daa917e9979254b`
- torchvision0.22.1：`d44d8bc41162167aa7b9eba0587362d007e84b7ecab5774972ad78eb4d30c004`
- torchaudio2.7.1：`456f3f3db40aa3dcdd1e19a4367a62452c30b46ede3a5ddfd316a034e383d63c`

目标机已实际验证三个主站地址均 HTTPS 206、不跳转、256字节 ZIP 开头，尺寸分别 3272956917 / 7638291 / 4648324 字节；诊断只读取小范围，不是完整 wheel 哈希认证。下一次 pip 必须在完整下载后通过 URL 中固定的发布 SHA，失败仍 STOP，不能以范围探查替代。torch wheel 大于3GiB，但它是部署软件包，不是检查点；原**单检查点3GiB**和16GiB软件暂存总限都不变。

## 独立本地 v5 完整续接已交付

`Prepare-Lan-v5.py` / `Prepare-Environment-v5.ps1` 与 `Check-Existing-Venv.py`：

- 精确绑定旧 v1/v2/v4 的保留文件、base Python、venv 可执行文件与配置，拒绝未知根、重定向或已使用的新身份。
- 复用已完成的 Python/venv/打包工具，不重装也不重新创建。新角色先核验仅存在三项预期软件分发和正确版本/路径，再从 CUDA 栈继续。
- 使用带发布 SHA256 的三个官方主站 wheel URL；普通依赖使用官方 PyPI，不取消 TLS 或哈希验证。其余原版本、数学、标签屏障、完整评价和资源门保持。

针对这一新连接只做了必要真实网络范围验证、旧进程退出回读及新脚本语法/绑定核对；没有重跑已解决模块或创建更多质量面板。v5 只在本地交付，**尚未激活或开始新的安装尝试**。

## 唯一后续和预算

`READY_AUTONOMOUS_LAN_PREPARATION_V5`。后续循环直接执行 `.venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Prepare-Lan-v5.py`，继续同一个完整环境/白名单迁移单元，不再重复本轮诊断或已通过阶段，不需人工口令。

累计 0.125 + 2.875 + 17.938 + 0.453 + 20.422 = **41.813 秒**；总执行余额 **10758.187 秒**，原 900 秒准备余额 **858.312 秒**。本轮 CPU/只读诊断另列，没有新正式 owner/claim。原 59 来源、各755步及完整评价、RSS16GiB/CUDA10/11GiB/family32GiB和所有停止/质量代价门保持，不按新身份清零。

证据：[v4 STOP](../../logs/c010_lan_environment_migration_20261107_v4/preparation_result.json) · [原生阶段账](../../logs/c010_lan_environment_migration_20261107_v4/remote_environment_state.json) · [实时环境和 DNS/torch 地址](../../logs/c010_lan_environment_migration_20261107_v4/remote_network_diagnosis.json) · [venv、退出身份和另两地址](../../logs/c010_lan_environment_migration_20261107_v4/reuse_and_route_diagnosis.json) · [官方版本/URL/SHA绑定](../../logs/c010_lan_environment_migration_20261107_v4/canonical_wheel_bindings.json)。
