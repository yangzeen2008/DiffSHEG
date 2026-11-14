# C-010：v4 首次进入根前向，在 cuBLAS 确定性配置处 STOP

持续循环本轮执行已准备的独立 v4，一次、固定总 4 前向／4 VJP／0 更新范围。**18.000 秒后 I 组 STOP，AT 未启动**；3 个登记身份已退出，清理无错，未重试。

## 实际进展与限制

此前混合换行问题在真实 worker 中已经通过：归档原始来源核验、原 Dataset／模型／Adam1510 恢复、runtime 构造、第一微批准备均已到达，首次进入根网络前向。随后原 transformer `time_embed` 的 Linear 调用因严格确定性模式所需的 cuBLAS 配置未生效而抛出错误，没有完成损失或求导。

本次终于有原生分支计数，不能与此前 null 混写：

| 原生计数 | 实测 |
|---|---:|
| 进入 root hook | 1 |
| 完成微批 | 0 |
| VJP 尝试／完成 | 0／0 |
| clip／step 尝试／step 完成 | 0／0／0 |
| 可能部分更新 | false |
| 实际研究更新 | 0 |

API 计数为原优化器构造 1、grad 尝试 0、save 尝试 0；诊断快照、生成和质量评分均为 0。`root_calls=1` 仅表示进入 hook，**不是一次完整前向或完整九项 loss 的证书**。异常恢复 finally 未报告覆盖原错误的清理异常，但没有成功配对后的 model／Adam 哈希证书，不能据此写成完整状态验收通过。

监督原失败是 `Worker exit and current measured telemetry required`；worker 的直接错误明确指出确定性 cuBLAS 需配置 `CUBLAS_WORKSPACE_CONFIG`。两份原文均保留。最大实测全树 RSS 为 3,208,245,248 字节；4 份周期遥测中的末次 worker RSS 2,779,963,392 字节、CUDA allocated 1,909,857,792 字节、reserved 1,918,894,080 字节，不冒充完整峰值。IO 拒绝计数 405 原样保留，没有逐项日志，不能全部归因于同一错误或解释成读取泄漏。

## 原因与独立 v5 修复准备

检查实际启动源码发现，新 one-shot owner 的 `Popen` 没有显式传递原确定性运行配置；旧对偶 supervisor 已在启动 worker 时设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。本次真实错误说明该 CUDA 操作执行时没有可接受的配置。没有在 v4 开始时保存完整环境，不能声称已观察到当时变量的精确字符串。

本机已安装 PyTorch 的 `torch/__init__.py` 文档段明确要求该配置；[PyTorch 确定性算法官方说明](https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html)亦说明相关 CUDA 操作缺少该配置会报错。官方网页是新版文档，本次判断以本机异常及已安装版本源码为直接依据。

新增独立 v5 入口，仅在 owner／child 分派前、Torch 导入前设置当前进程的 `CUBLAS_WORKSPACE_CONFIG=:4096:8`；owner 启动的新 child 因而从进程创建时继承。若 Torch 已导入则拒绝过晚设置。不改用户／系统环境、不关闭确定性算法、不改变数学主体、TF32 设置、任何时间／资源上限或 60 秒遥测门。旧 v1–v4 源码、STOP、claim 与身份不复用。

只新增一项 CPU 环境 fixture：恰好一个环境键改变；新的标准库 child 在未导入 Torch 时观察到正确继承并退出；模拟已导入 Torch 时拒绝过晚设置；测试进程环境最终恢复。fixture 本身没有研究角色、Torch、模型或 GPU 计算。私有 v5 接线检查确认复用原 owner／child／probe code object，v2 身份、v3 IO、v4 源码读取保持；未激活及扩大时间均拒绝。47 份旧来源哈希保持，旧套件未重跑。

## 当前决定

本轮 v4 尝试结束，原 STOP 保持。V5 定义／上下文另存，指令为 null、未激活、真实输出根不存在；本轮没有再运行新版。下轮只接这一已知环境缺项修复的独立同额度 4／4／0 验收，不扩大样本、时间或角色，不把技术通路结果当作抖动／质量结论。

训练仍按用户最新澄清有条件考虑，当前零更新合同内不调用 step；通路通过后先判断哪种有界训练能提供判别力，另行满足训练准入，而不是沿用永久不训练禁令。

证据：[原 owner STOP](../../logs/c010_antithetic_zero_update_real_20261107_once_v4/owner_result.json) · [原 worker 计数和错误](../../logs/c010_antithetic_zero_update_real_20261107_once_v4/PROBE_I/completion.json) · [退出和停止回读](../../logs/c010_antithetic_probe_fourth_stop_readback_CPU_20261107_v1/stop_readback_v1.json) · [CPU 环境与继承验证](../../logs/c010_antithetic_probe_environment_CPU_20261107_v5/result_v1.json) · [v5 接线](../../logs/c010_antithetic_probe_fourth_stop_readback_CPU_20261107_v1/v5_binding_CPU_v1.json) · [未激活 v5 上下文](../../logs/c010_antithetic_probe_fourth_stop_readback_CPU_20261107_v1/context_v5_NOT_ACTIVATED.json)
