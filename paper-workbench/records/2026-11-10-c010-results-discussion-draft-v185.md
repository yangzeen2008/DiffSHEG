# C-010 结果与讨论 v185

2026-11-10；承接[v184](2026-11-10-c010-results-discussion-draft-v184.md)。**旧8加allmax/pose25两方向的新空间，出现完整29项原guard/quarter、原请求参数L2 cap均通过的局部见证。** 最小分辨比3.999996…，全部quarter与100项Gram范数双精度资格通过。这里减少了该点局部联合可行性的不确定性，没有实际参数候选或有限动作质量结果。

## 因果控制与实际完成

沿用同一模型SHA、Y/Z/语义/人物/固定t=.25、34帧冷窗和20帧已知前缀暖窗，以及原29 key、baseline、guard、quarter和参数L2 cap .00268994828650333。重叠窗不当独立样本。原8基全部232个Float/Decimal响应逐项保持；新增58列单元中21个由旧互易/自能量/v181pose—anchor/v175max互积合法复用，仅37个缺失互积实测。

新实现把原成本与梯度代表明确区分。冷amplitude cost为|raw span−GT|，OVER分支下与raw梯度相同而值不同；29成本图各用其原算术parity门，profile的source_value与SciPy世界值精确绑定，Torch字段保留原parity资格。AD前29个typed cost值全部PASS，并保存逐项目标、原成本基点、算术门及常数平移角色。

4源/4审查hash硬门禁、8个gate负fixture、6个typed-cost元数据负fixture与私有上下文重绑检查先于连接激活通过。新worker独立实现、仅激活一次；v183 worker、SHA、STOP及未知不修改或重启。

实际完成 **21 G VJP、37新dot、21即时journal、2 CPU bank**，旧232不变，完整29×10共290响应均有实际来源。10维Gram两精度LDL主元均正，所有100个物理范数项保留。一次SLSQP最多200迭代的提议实际4迭代/5目标函数调用/4 Jacobian，约.484秒；预声明headroom 1−1e−6只用一次，无重启、裁剪、增cap或反馈修正。

## 局部见证与新耦合证据

| 资格量 | 结果 |
|---|---|
| 29项最小分辨比下界 | 3.999996000320645 |
| 29项最大quarter比上界 | 0.9999989979790082 |
| 请求参数L2范数区间 | [0.002689945550326946, 0.0026899456428470187] |
| 原cap比区间 | [0.9999989828145032, 0.9999990172092437] |
| 原cap | .00268994828650333 |

所有29项均满足原正分辨下界与quarter上界，物理L2比上界.999999017209…低于1−1.01e−8。独立80位有向Decimal逐项同结论，失败行为空。SLSQP success本身不当证据；真正资格来自全部原29行和100范数项的区间后核验。提议中margin上界冻结为4，不能称全局最优或“最多只能4倍”。

示例：cold amplitude分辨比[4.0856894165,4.0859139330]，warm左all34 max [3.9999964015,4.0000265713]，warm左free max [45.8745843006,45.8748993276]，cold pose25 [3.9999960003,3.9999964600]。这些是原点成本的一阶下降量/原guard，不是有限动作改善百分比、动作幅度变化或自然度。

新增实测warm左free max与cold pose25完整G互积 **[2.0431564628050554, 2.043156503868186]**为正；旧all34 max与pose25完整G互积为−7.277632…，符号不同。因此在该点沿负pose25梯度降低pose成本，会局部帮助free max成本、却给all34 max成本带来相反作用；不能把“姿态修正影响幅度”当统一符号。完整两列/29行的联合补偿见证存在，而非单目标jerk或loss下降掩盖其它成本。

原8空间已按原cap/完整29门由弱对偶关闭；新10空间按同样原点/门/cap出现正见证，说明旧空间限制确实阻挡了该点的局部联合可行性，不能扩展成全G不可行。**尚未证明两个新增列各自必不可少**，也未把这种局部几何归因为历史FM训练抖动或幅度失配的主因。固定9证书失败仍不等于9空间不可行。

## 全部代价、状态与质量边界

仅固定授权192.168.50.158/account/fingerprint。独立新180秒whole、150worker、15退出读回，CPU4/RSS16GiB/CUDA allocated10/reserved11GiB/input8GiB/output4MiB_single1MiB/family32GiB/startGPU10RAM16disk48、准备180秒单计，不用旧3小时余额。whole退出读回 **25.719秒**、worker completion **22.453秒**、独立退出读回 **1.391秒**、准备 **4.344秒**。本机实现/协调/审查/fixture/发布未完整计时，非零。

输入哈希3778264222 bytes；RSS已采样峰3314819072 bytes；CUDA allocated/reserved峰1105016320/1126170624 bytes。worker最终family峰18848844072 bytes、外部watchdog峰18848358212 bytes分别保留；completion前输出523798 bytes，全部读回527171 bytes。2个原生基点root/完整九项前向、4 SciPy FK/4 Torch FK，旧12物理FD资格复用，无新增物理FD。

共同finally实测全部parameter值、buffers、requires_grad、全部.grad为None均通过；当前Python/NumPy/CPU/CUDA RNG、flags、platform cache恢复，模型前后SHA均47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5。当前最终RSS/CUDA/family有资格字段发布；native worker/launcher双0、无强停、noalive/全部输出SHA回读完成。**这些当前成功不回填v183或原neural的未知。**

0实际参数方向、候选、临时参数状态、finite质量、训练optimizer或更新；SLSQP仅为标量系数提议。原306有限成本、原九项/核心门、FP32实际位移、曲率、完整采样与自然度/协调仍无新质量结果。原I/AT负结果与讨论v5、旧306的166改善/15退化/3非零未分辨/122不变及16raw增加、warmacc一阶/有限反转、旧8闭域/固定9失败/v182/v183/v184及全部权重SHASTOPclaim未知计数保持。4769条继承绑定原样保存、不读封存payload，不改默认推理、不提交推送Git、不操作其它服务器。新预算收束。

## 唯一下一步

`HALF_PROOF_ONE_FP32_ADMISSION_FIXED_ABLATIONS_FULL306_FINITE_NATIVE_UNIT_OR_CLOSE`：基于这份新的完整正局部见证，冻结**一次0.5倍proof**的虚拟FP32候选和条件有限质量单元。原分辨比约4给半尺度约2的线性余量，quarter和norm也有半尺度余量；仅此一个先验尺度，不扫剂量或反馈修正。

同单元先对冻结半proof做三个只改标量系数的对照：置零新增allmax列、pose25列、两者同时置零，其他系数不变、不重优化；它们只解释固定见证的局部补偿，不选择候选。随后10基重建/一个FP64位移累加器构造唯一虚拟FP32 G状态；实际舍入位移的norm及全部29成本G互积双精度原门通过后，才准许这一个临时状态的冷暖配对前向与原完整306成本/原九项核心门比较。上限39G VJP、29舍入互积、4个native root（baseline2/candidate2），无持久梯度载荷或权重保存。

舍入准入失败则finite质量UNKNOWN并结束，0候选前向，不裁剪/重缩放/第二候选。若准入通过，最多一候选、全部306逐项收益/退化/未分辨/raw增加与29原finite门完整报告，不能以均值掩盖；即便数值门通过，自然度、协调、完整采样泛化与历史因果仍未知。全程F/其它参数固定，共同finally恢复所有参数/buffers/flags/RNG/SHA和退出状态。

必须将虚拟准入→条件full306→恢复通路一次做到可执行，先冻独立<=180秒及原资源/全部质量代价/停止/门禁负fixture再激活。旧8候选与旧失败worker不重跑，本轮不发下一预算、不留活跃worker或准备队列；没有准入训练。

证据：[完整新结果](../../logs/c010_typed_cost29_CPU_20261110_v1/readback/result.json)、[290响应与Gram](../../logs/c010_typed_cost29_CPU_20261110_v1/readback/all29x10_response_and_Gram.json)、[29原成本值控制](../../logs/c010_typed_cost29_CPU_20261110_v1/readback/typed_cost_value_controls.json)、[冻结合同](../../logs/c010_typed_cost29_CPU_20261110_v1/complete_contract_receipt.json)、[共同finally状态](../../logs/c010_typed_cost29_CPU_20261110_v1/readback/state_restoration.json)、[退出SHA](../../logs/c010_typed_cost29_CPU_20261110_v1/independent_exit_SHA.json)、[全部代价](../../logs/c010_typed_cost29_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_typed_cost29_complete_JSON_20261110_v1/final_state.json)。
