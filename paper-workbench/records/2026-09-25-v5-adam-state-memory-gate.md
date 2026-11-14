# R-2026-09-25-037：真实E4 Adam状态的零更新显存门槛

## 运行前冻结

E-058修复了`UniDiffuser.forward`在checkpoint重算提前退出时共享模式标志泄漏，并在固定输入确认普通输出/梯度哈希不变。但E-057的单窗RK4/50重算探针未装载Adam，四窗40提交帧目标也未建立。本轮只测**真实v5 E4 checkpoint所保存的Adam状态**的装载和显存基数，不做模型前向、反向、`optimizer.step()`、训练或验证集读取。

绑定源checkpoint SHA-256、训练配置与state_dict；GPU开始空闲≥8GiB，单进程显存上限65%。构造相同552参数的`torch.optim.Adam`，要求checkpoint中的552项`opt_encoder`一阶/二阶矩形状逐参数匹配、步数均为755、LR/betas/eps/weight_decay/amsgrad与E4一致；加载后逐项有限，记录CPU/GPU状态字节数、模型与Adam装载前后allocated/reserved/peak以及距65%上限的余量。模型和checkpoint哈希必须不变。任何绑定、有限性或≥1,024MiB余量失败即停止。

此内存基数只对一个已存在优化器成立，不能直接外推四窗图或batch>1，也不授权使用该Adam做更新；下一次须独立预注册四窗RK4低步数的40帧SO(3)目标和梯度路径探针，先低步数再谈50步。

## 结果

真实v5 E4 checkpoint SHA-256`7b10c93c…`及模型state_dict`b99eb787…`绑定前后不变。552项Adam状态均与参数形状匹配、有限，步数均为755；LR`0.0002`、betas`(0.9,0.999)`、eps`1e-8`、weight_decay`0`、amsgrad`false`与原checkpoint一致。没有参数梯度、模型前向或`optimizer.step()`。

| 项目 | 实测 |
|---|---:|
| 模型GPU allocated | 606.67MiB |
| Adam状态GPU/CPU张量 | 1,190.51 / 0.002MiB |
| 模型+已装载Adam allocated/reserved | 1,812.00 / 1,828MiB |
| 65%进程上限/装载峰值后余量 | 7,982.97 / 6,170.98MiB |

静态Adam装载满足预设≥`1,024MiB`余量；但其显存不能与E-057单窗无Adam峰值简单相加来宣称四窗安全，更不能证明真实训练速度。下一项只能按独立预注册的四窗低步数零更新目标测量，再看能否逐档扩大。

证据：[逐项JSON](../../bvh_output/root_motion_validation/principal_v5_temporalA/adam_state_memory_gate.json)、[只读脚本](../../assets/audit_v5_adam_state_memory.py)。
