# C-010：独立 v2 零更新尝试的依赖 STOP 与字节路径修复

本轮按“继续推进”执行上一轮明确提出的独立 v2 单次验收，仍限总 4 次根前向／4 次整网 VJP／0 更新。**实际未完成验收：I 组在依赖导入时 STOP，AT 未启动。** 该尝试已结束，没有后台重试、训练或后续运行队列。

## 实际停止与计数边界

Owner 用时 4.609 秒，记录 3 个进程身份全部退出，清理错误为空；本轮再次按 PID 与创建时间核对，无匹配身份存活。监督层原失败为 `Worker exit and current measured telemetry required`，worker 已落盘的直接异常为 `TypeError: argument should be a str object or an os.PathLike object returning str, not <class 'bytes'>`。两者原样保留，不以清理完成升级为 PASS。

路径为冷恢复工厂的 `_install_archive` → 归档 trainer／dataset 模块导入 → sklearn → SciPy stats → UNURAN MessageStream → `tempfile.mkstemp` → 文件守卫 `Path(bytes)`。SciPy 使用字节路径创建临时文件，`pathlib.Path` 不接受 bytes；原基础守卫的 mutation resolver 已使用 `os.fsdecode`，新 probe 的 open 分支没有复用该转换。因此这是**新增运行守卫的路径兼容缺陷**，没有形成新的 FM 科学观测。

归档源码已解包，`cold` 根存在，NumPy／Torch 导入及 CUDA 配置已到达。异常发生于实际 Dataset 构造和 `_restore_parent` 之前，尚未创建研究模型、恢复原权重或原 Adam。因此模型构造／前向／VJP 为 0 是依据源码和 traceback 的派生判断；worker 原生计数与 API 计数仍为 `null`，owner 的 `[null]` 不改写成原生零计数证书。更新／生成／质量评分为 0，诊断快照为 0。

全进程树最大实测 RSS 为 555,831,296 字节。仅有最初 worker 遥测：RSS 29,327,360 字节、CUDA allocated／reserved 均为 0，**不能代表整个尝试的 CUDA 峰值**。IO 拒绝计数为 402，保留原值；没有逐条拒绝原因日志，不能将其全部解释为本次字节错误或读取泄漏。stdout 中 MessageStream 析构异常是初始化失败之后的伴随异常。

## 独立 v3 修复与新增 CPU 验证

新增 `ProbeIOV3` 先通过已有 `_path`／`os.fsdecode` 统一字符串、bytes 和 PathLike，再调用完全相同的 open 权限判断；数字文件描述符继续走原审计分支，没有额外豁免。新的私有 services 仅替换此类，旧 v1／v2 源码、STOP、claim 和激活文件均保持原样。

只执行一个针对新故障的 CPU regression：

- 三种路径形式的 owned 写权限一致；越界字节路径写入、sealed 路径、未选权重、训练端点写入、已发布文件覆盖、额外文件描述符共 6 个边界均拒绝。
- 在实际安装的审计 hook 下，真实 bytes `mkstemp`／删除与 SciPy 1.13.1 stats／UNURAN 导入通过，耗时约 0.484 秒；未导入 Torch，没有研究角色、模型、VJP、更新或评分。

这一 CPU 验证直接覆盖本次异常链，**不等于完整归档依赖、模型恢复、求导或保存往返通过**。审计 hook 是 Python 级检查，不是 OS 沙箱；不新增 native IO 隔离保证。

独立 v3 接线检查确认 owner／child／services initializer 的 code object 复用，v2 创建身份校验保留，数值主体、资源上限、原总时钟和 60 秒遥测门不变；未激活上下文被拒绝，扩大时间上限被拒绝。仅在内存中的合成上下文验证了来源绑定，没有发放角色或调用 owner。原 43 份来源绑定和本次停止证据全部哈希一致。旧测试套件未重跑。

## 当前决定

V2 的 STOP 已消费且保持不变，不能再运行该身份。V3 已另存来源定义和未激活上下文：`user_instruction=null`、`activation_created=false`，真实 v3 输出根不存在。本轮到此收束。

下一只考虑已修复入口的一次独立、同额度 4 前向／4 VJP／0 更新验收，继续保留全部期限、资源及失败即停止规则；不追加训练、不读取封存输出，不扩来源或噪声研究，不再追加同类接口检查。既有两个固定录制的方差结果及全部旧质量代价保持；仍不能据此判断动作改善或训练不足／目标失配。

证据：[V2 原 owner STOP](../../logs/c010_antithetic_zero_update_real_20261107_once_v2/owner_result.json) · [worker 原异常](../../logs/c010_antithetic_zero_update_real_20261107_once_v2/PROBE_I/completion.json) · [停止回读与实际退出](../../logs/c010_antithetic_probe_second_stop_readback_CPU_20261107_v1/stop_readback_v1.json) · [字节路径与真实 SciPy CPU 验证](../../logs/c010_antithetic_probe_path_CPU_20261107_v3/result_v1.json) · [V3 接线检查](../../logs/c010_antithetic_probe_second_stop_readback_CPU_20261107_v1/v3_binding_CPU_v1.json) · [未激活 V3 上下文](../../logs/c010_antithetic_probe_second_stop_readback_CPU_20261107_v1/context_v3_NOT_ACTIVATED.json) · [来源和原停止证据保存](../../logs/c010_antithetic_probe_second_stop_readback_CPU_20261107_v1/preserved_bindings_v1.json)
