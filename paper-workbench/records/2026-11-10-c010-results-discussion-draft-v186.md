# C-010 结果与讨论 v186

2026-11-10；承接[v185](2026-11-10-c010-results-discussion-draft-v185.md)。**唯一0.5倍proof的实际FP32舍入状态通过全部29项一阶准入，固定系数消融明确了两新增分量的补偿作用；有限前向却因新caller的no_grad与原grad-enabled后端合同冲突，在入口STOP。** 没有候选root或新306有限质量。参数及全部当前状态已恢复，原worker封闭，不修改重跑。

## 新完成的实际舍入证据

原模型、固定Y/Z/语义/人物、t=.25、冷暖34帧/20前缀、原29 guard/quarter、原请求G L2 cap .00268994828650333保持。只选预声明0.5尺度，不扫剂量、不改proof系数或根据消融选择候选。

同一点10次G basis重建形成一个FP64位移累加器，再将原FP32参数加该位移后**单次cast到FP32**；未做后验裁剪/归一化。实际位移=virtual FP32−original FP32，随后29次原成本G反向和实际位移互积完成准入。**总39 G AD、29舍入互积、10+29即时journal**；原29目标梯度norm/energy/None/geometry逐项精确来源控制，双精度有向区间资格。

| 量 | 已记录结果 |
|---|---|
| 请求半proof L2 | 0.0013449727982934908 |
| 实际FP32位移L2 | 0.0013449793476843623 |
| 舍入误差L2 | 4.6967907677799765e-06 |
| 改变G坐标数 | 61413131 |
| 实际norm/cap区间 | [0.49999818005151714, 0.5000056894895618] |
| 29项最小分辨比下界 | 1.9960217311428603 |
| 最大quarter比上界 | 0.499984979152159 |

全部29项与实际L2门Float及80位Decimal通过。FP32舍入没有毁掉**这个固定半proof的一阶准入**；它没有测量有限输出变化。唯一virtual G组SHA为 **2e1d38d1fe4d3f17b92a66c71b6b0bc925757e3308b1541408f8fc8d0b7e7b1f**，其组内参数值与模型已临时拷入状态的同一性检查在有限入口前通过。临时完整模型SHA只存在当时内存、未发布，**UNKNOWN，不用G组SHA代填**。

## 固定系数消融与适用范围

消融只对冻结半proof系数置零，其他系数不变、无重新求解、无参数候选前向，也不影响唯一候选选择。四个向量（含完整半proof）的norm门均通过：

| 标量控制 | 最小分辨比下界 | 原29中失败的成本门 |
|---|---|---|
| 完整半proof | 1.9999980001603226 | 无 |
| 去新增allmax分量 | −37.03163387390589 | warm左all34 max、free max |
| 去新增pose25分量 | .4143607468527772 | cold左pair RMS、pose25 |
| 两者都去除 | −45.556061374360134 | 上述四项 |

在这个固定系数组合里，allmax分量保护两幅度成本门，pose25分量提供pose25与冷RMS成本的补偿。去pose后分辨门失败不等于两项必然增加；这里没有将“低于原guard”误称有限退化。也不能推任意可行方向都必须包含这两列，或把标量消融当作真实动作消融。

这比只发现新10维正见证多减少了两项不确定性：该半尺度舍入后仍有原29局部余量，以及固定见证的分量补偿各落在哪些成本门上。仍不能归因历史FM抖动/幅度失配主因或宣称动作自然度/协调改善。

## 有限入口STOP的具体原因

实际29准入通过后，唯一虚拟G状态拷入一次，其余参数固定；但新增caller使用`with torch.no_grad(): evaluate(...,False)`。既有原生evaluator在入口冻结要求`torch.is_grad_enabled()`、所有参数requires_grad以及所有模块eval均成立。**新no_grad包裹是实现错误，与原因果后端合同冲突。** 入口守门正确停止，未放宽或删除原assert。

这不是有限质量失败或成功：计数只有baseline两个root，候选root **0**，候选FK **0**，没有新动作/306成本输出。原生模块eval与autograd模式是两个分别检查的状态，不能用前者代替后者。独立源码/trace审查记录了caller—callee冲突及解除条件，未执行新模型或研究数值kernel。

参数已临时拷入 **1** 次并恢复 **1** 次；共同finally确认全部parameter值、buffers、requires_grad、全部.grad为空均精确恢复。当前Python/NumPy/CPU/CUDA RNG、flags、platform cache恢复；模型前后SHA均47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5。当前最终资源字段发布，不回填v183或原neural未知。

## 全部代价与收束

仅固定192.168.50.158/account/fingerprint。独立新180秒whole/150worker/15退出读回、CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output4MiB_single1MiB/family32GiB/startGPU10RAM16disk48/准备180秒分计，不用旧3小时余额。whole退出读回 **27.125秒**、worker **23.640秒**、独立退出读回 **1.328秒**、准备 **4.343秒**；协调/实现/staging/审查/发布未完整计时，非零。

准备中一次源代码字符串引号语法失败发生在连接前，原build源码/SHA和事件保留，0进程/模型/AD；未作为科学重试。完整源/4审查hash硬门禁、8gate负fixture和6typed-role负fixture在激活前通过，但未覆盖新的caller grad-mode冲突，覆盖不足已明确记录。

输入哈希1900472151 bytes；RSS已采样峰4180901888 bytes，CUDA allocated/reserved峰1109882368/1166016512 bytes，worker最终family峰18850118105 bytes、外部watchdog峰18849398322 bytes分别保存。completion前输出313524 bytes、全部回读320190 bytes。native worker/launcher双1、无强停、noalive/全部输出SHA完成。

4852条继承绑定原样保留，不读封存payload；原I/AT负结果/讨论v5、旧306的166改善/15退化/3非零未分辨/122不变及16raw增加、warmacc有限反转、旧闭域/固定9失败及v182—v185和所有权重SHASTOPclaim未知计数保持。新finite质量0、自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN_PRESERVED；无训练、持久权重、默认推理/Git或其它服务器改动。旧worker与当前预算均封闭，无活跃进程/准备队列。

## 唯一下一步

`SAME_FP32_STATE_REUSE_ADMISSION_GRAD_ENABLED_FINITE306_COMPLETION_UNIT_OR_CLOSE`：完成**同一个已准入FP32身份的有限读出**，不重复39AD或再选候选。用同点10基重建相同虚拟G状态，要求G组SHA、实际位移energy/norm/改变坐标数、原模型/输入/目标/成本角色全部与本轮发布记录相同，才复用29项实际舍入准入。只需10G重建，新增29舍入AD/dot为0。

新caller显式`torch.enable_grad()`调用**未改动的原evaluator后端合同**；no_grad仅用于copy/restore。必须在激活前用源绑定AST/元数据负fixture阻断任何candidate-evaluate的no_grad祖先或callee guard放宽，且在任何参数写入前验证grad-mode。随后最多一次同身份临时状态、baseline2/candidate2 root，原306逐项收益/退化/未分辨/raw增加、29 finite guard/quarter及原nine/core严格门、E负控制和完整共同finally恢复一次闭合。

重构状态身份或合同不符即STOP，不修尺度、哈希或第二候选；任何原有限门失败则关闭唯一半候选。另冻独立<=180秒原资源/全部代价/审查负fixture后才激活。旧v186源码、STOP、SHA和未知不改重启；本轮不发后继预算。

证据：[实际FP32准入](../../logs/c010_half_proof_finite_CPU_20261110_v1/readback/actual_FP32_all29_admission.json)、[唯一舍入位移](../../logs/c010_half_proof_finite_CPU_20261110_v1/readback/FP32_virtual_displacement.json)、[固定消融](../../logs/c010_half_proof_finite_CPU_20261110_v1/readback/scalar_half_and_ablations.json)、[STOP](../../logs/c010_half_proof_finite_CPU_20261110_v1/readback/completion.json)、[caller后端审查](../../logs/c010_half_proof_FP32_stop_complete_JSON_20261110_v1/backend_grad_contract_review.json)、[状态恢复](../../logs/c010_half_proof_finite_CPU_20261110_v1/readback/state_restoration.json)、[全部代价](../../logs/c010_half_proof_FP32_stop_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_half_proof_FP32_stop_complete_JSON_20261110_v1/final_state.json)。
