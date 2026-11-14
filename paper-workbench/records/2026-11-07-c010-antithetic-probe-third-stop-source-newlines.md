# C-010：独立 v3 恢复成功后的源码换行 STOP

本轮“持续推进”承接上一轮提出的独立 v3 单次验收，总范围仍为 4 次根前向／4 次整网 VJP／0 更新。已执行一次，**16.031 秒后在 I 组的数值源码校验处 STOP，AT 未启动**，没有自动重试或追加训练。激活文件保留用户原文“持续推进”，另将其映射到冻结协议的 continue token，不扩大范围。

## 已实际通过与尚未通过

V3 已通过此前失败的 bytes 临时文件／SciPy 依赖导入，并打开原 train cache、构造原模型、恢复 E9 权重和 Adam1510。原恢复函数的严格模型／完整 Adam／优化器时刻及参数次序检查已返回，写出 `parent_restoration.json`；记录的模型、原 Adam 哈希与来源协议一致。

随后在创建 `TorchPairedRuntime` 之前，校验 `trainers/ddpm_beat_trainer.py` 的文本哈希失败。worker 实测 API 计数为：优化器构造 1、求导尝试 0、保存尝试 0。原 native counters 仍为 `null`，owner 的 `[null]` 不改写。根前向／VJP 为 0 是由执行停点和源码顺序派生；本轮没有 4／4 验收证书。更新／生成／质量评分为 0，诊断快照为 0。

监督原失败为 `Worker exit and current measured telemetry required`，worker 直接异常为 `Exact extracted numerical source: trainers/ddpm_beat_trainer.py`；两份原证据均保留。3 个登记进程身份全部退出，清理错误为空，本轮按 PID／创建时间再次核对无匹配身份存活。

最大实测进程树 RSS 为 3,113,127,936 字节。共有 3 份周期遥测，最后一份 worker RSS 2,675,130,368 字节、CUDA allocated 1,900,021,248 字节、reserved 1,918,894,080 字节；周期采样不能当作完整 CUDA 峰值记录。IO 拒绝计数仍为 402，不把缺乏逐项日志的拒绝数解释成读取泄漏。

## 根因：文件没变，文本读取改变了换行表示

仅回读当前 owned 解包源码与已绑定的小型协议，没有重新装载模型或数组：

| 源文件 | 原始字节与协议哈希 | CRLF 数量 | `read_text` 后再编码与协议哈希 |
|---|---|---:|---|
| trainer，120,369 字节 | 完全一致，`f1031670…95524` | 1,411 | 不一致，`ecadd808…11608` |
| flow，23,400 字节 | 完全一致，`984d8663…fe7e` | 0 | 完全一致 |

Trainer 含混合换行。`Path.read_text` 默认执行 universal-newline 转换，将 CRLF 变成 LF；后续仍拿 `text.encode()` 对比**原始归档字节**的 SHA，因此误报来源变化。原解包函数按 raw bytes 的首次来源核验已经成功。直接 `read_bytes().decode('utf-8')` 再编码则逐字节还原两份文件，不需要更换期望哈希或绕过验证。

这是新增冷恢复桥的跨平台文本转换缺陷，不是模型参数损坏，也不是新的 FM 抖动、训练充分性或目标匹配证据。

## 独立 v4 准备与定向验证

新增默认关闭的 v4 cold factory，仅将已确认的两个数值源文本读取表达式改为 `read_bytes().decode('utf-8')`。AST 检查要求其余所有操作一致；原来源哈希检查、恢复过程和数值方法不改。V4 私有桥保留 v2 身份校验、v3 路径守卫，并复用原 owner／child／probe body code object。旧 45 份源码与原 STOP／claim／激活文件哈希保持。

新增一项针对该故障的 CPU regression，调用**实际修复工厂中编译出的字典推导 code object**读取本次两份解包源码，验证字节往返和原哈希；随后只编译原 forward／backward_G／clip，不调用数值方法。两个原检查均拒绝一字节变化。未导入 Torch，无研究角色、模型、VJP、更新或评分。

首次 CPU 导入因 AST 遍历仅检查函数顶层、未进入 try 块而拒绝；修为 `ast.walk` 后，仅重跑受影响的这个新 fixture 并通过，未启动真实 worker 或重跑旧套件。私有来源接线、未激活上下文拒绝、扩大总时间拒绝亦通过；全部原资源／期限／60 秒遥测门保持。

## 当前决定

本次 v3 已结束且保持 STOP，不复用该身份。V4 定义和上下文独立另存，`user_instruction=null`、`activation_created=false`，真实 v4 输出根不存在。本轮不启动 v4，没有后续运行队列。

下一只考虑同额度 4 前向／4 VJP／0 更新的 v4 独立单次验收，验收目标仍是完整恢复、双分支计算、状态恢复、诊断保存往返和退出；不新增研究批次，不追加训练、生成、评分或同类接口检查。既有方差结果及旧质量代价保持，不能将技术恢复通过写成动作改善。

证据：[原 owner STOP](../../logs/c010_antithetic_zero_update_real_20261107_once_v3/owner_result.json) · [原 worker 停点及 API 计数](../../logs/c010_antithetic_zero_update_real_20261107_once_v3/PROBE_I/completion.json) · [实际父点恢复](../../logs/c010_antithetic_zero_update_real_20261107_once_v3/PROBE_I/evidence/metadata/I/I/parent_restoration.json) · [停止回读与退出核验](../../logs/c010_antithetic_probe_third_stop_readback_CPU_20261107_v1/stop_readback_v1.json) · [换行与原检查 CPU 结果](../../logs/c010_antithetic_probe_source_CPU_20261107_v4/result_v1.json) · [v4 私有接线](../../logs/c010_antithetic_probe_third_stop_readback_CPU_20261107_v1/v4_binding_CPU_v1.json) · [未激活 v4 上下文](../../logs/c010_antithetic_probe_third_stop_readback_CPU_20261107_v1/context_v4_NOT_ACTIVATED.json)
