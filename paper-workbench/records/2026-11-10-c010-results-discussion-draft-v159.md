# C-010 结果与讨论 v159：第八基单元实现STOP，九个新值未发布

2026-11-10。继承 [v158](2026-11-10-c010-results-discussion-draft-v158.md)、已完成I/AT负结果及讨论v5。**本次第八基native单元在17次模型AD后，因实现中的函数名覆盖而STOP；九个新互内积只有执行计数，没有数值回执，八基资格和完整17门结果仍未知。** 本轮没有新的动作质量证据，也不是第八基假说的科学负结果。旧七基受限域的双证书关闭结论保持。

## 冻结、实际执行与故障

[完整事前合同](../../logs/c010_eighth_gate_CPU_20261110_v1/complete_contract_receipt.json)固定warm左free14 pair_RMS误差为唯一第八基，计划补九个缺失互内积、核验全部旧norm/七dots/28Gram/119矩阵项和同点分支，再完成八基资格及完整17成本门LP。180whole/150worker和原资源、数据/样本/停止及恢复退出条件在启动前冻结；没有旧预算复用、有限候选或训练。

实际到达1模型/1checkpoint、2native/2九项、17模型AD（原七＋第八＋其它九行）、4SciPyFK/4TorchFK、36 Gram重建计数、10个旧profile norm/七dot对照计数、89个norm/dot标量计数，以及九个新增互内积执行计数。保存的baseline和完整implemented_gradient回执与旧合法记录精确相同。

随后在八基Decimal LDL阶段调用`ds(...)`时报`TypeError: 'list' object is not callable`。原因明确：旧模块级`ds`是Decimal区间减法函数，新逐项dot累积却在同一模块作用域把`ds`赋成列表。它不是显存不足、worker超时、梯度退化或LP无解。[原STOP与完整计数](../../logs/c010_eighth_gate_CPU_20261110_v1/readback/completion.json)、[原stderr](../../logs/c010_eighth_gate_CPU_20261110_v1/readback/worker.stderr.txt)保持原样。

LP提议、符号系数优化和17行成本门核验计数均0。当前批次已关闭，未修复后重跑，也没有将剩余预算转给另一批模型计算。

## 输出和未知边界

没有`result.json`。本次九个新互内积虽然已计算到，但都停留在已退出进程内存，未写成数值回执，**仍是九个未知槽位，不从执行计数、旧七dots、其它基点或代码推填值**。八基Float/Decimal资格、17×8新矩阵及17门可行性均未发布，不能宣称通过或失败。

[失败边界回执](../../logs/c010_eighth_gate_source_fix_20261110_v2/failure_boundary_receipt.json)逐项区分：

- 本次全模型state_dict前后SHA相同：47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5；参数干预/恢复pass计数均0。
- 本次Python/NumPy/CPU/CUDA RNG、全局Torch flags和platform cache恢复回执均true；原neural最终RNG/flags的历史未知不清除。
- 最终逐参数requires_grad/grad-is-None断言和checkpoint最后一次重哈希未到达，记NOT_REACHED。
- 最终CUDA allocated/reserved峰值没有回执，保持UNKNOWN，不复制上一批数值。worker期间资源检查未触发，不能以此填一个最终峰值。
- 独立输出SHA读回通过、没有活跃worker；launcher/worker原生exit都是1，watchdog未强杀，不能写成干净科学完成。

## 受影响修复仅默认关闭

另存[修订源码](../../logs/c010_eighth_gate_source_fix_20261110_v2/worker_disabled_fix_v2.py)，只把三处dot列表名改为`stream_dot_terms`，并在任何import/IO之前放入默认关闭的无条件入口保护。原worker/plan/SHA、所有输出和STOP/claim均不变；修订源码没有研究计划或激活。

[静态绑定核验](../../logs/c010_eighth_gate_source_fix_20261110_v2/affected_binding_fix_receipt.json)检查模块执行作用域（进入try/with/loop，排除函数/类局部），旧源码只发现`ds`这一函数/非函数重绑定，修订版为零。AST编译和入口保护检查通过。没有运行修订worker、数值fixture、模型或新研究；这只修复已确认的名字冲突，不是完整runtime、几何或质量认证。

## 本轮减少了什么不确定性

本轮明确了执行故障及其阶段、实际调用/资源代价和恢复退出边界，排除了把此次STOP误归因于模型数值、内存不足或第八基不可行。**没有减少第八基能否使完整17门通过的科学不确定性，不能把AD通路完成或静态修复当动作改善。** 已有旧证据仍只保证该RMS有非零七基外残余；九个与其它目标的耦合值未知。

因此不再次加载模型弥补这个实现失败。先转向不依赖丢失数值的独立标量分析：用已有七基投影/残余能量，推导缺失互内积的Cauchy保守区间，明确哪些未知耦合真正影响原证书。这个新问题不以未发布的本次数值为输入。

## 全部质量和代价

旧完整306成本/比较原样保留：v152 positive的106下降/15上升/63非零未分辨/122精确相同、22raw增加，30world向量残差下降仍不抵消其它代价。旧六基固定候选、两基六行、固定v155 w/quarter和七基17门受限域等关闭路线不重开；自然度、协调、完整生成、原neural最终RNG/flags及旧STOP/未知计数保持。本次无新增动作收益或退化读数。

whole29.141秒、worker25.781秒、watchdog27.017秒；准备/传输4.406秒，heartbeat至pretransfer协调536.508435秒分计。停止后的本机源码修复及发布未完整计时、不记零。原180秒预算已收束，余额不自动成为新预算。

worker记录哈希输入1896870123B、RSS峰5687427072B；最终checkpoint重哈希未到达，所以不能拿预期完整输入量替换这个部分执行值。原CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/输出总4MiB单1MiB/family32GiB及GPU/RAM/disk启动余量均保持，最终CUDA峰值未知如前。精确输出、family峰和原生退出见[代价账](../../logs/c010_eighth_gate_stop_complete_JSON_20261110_v1/all_cost_time_and_calls.json)。0几何FD重跑、参数方向、候选、优化器更新、采样或原Q。全部旧数据/权重/3539行继承绑定和SHA/claim/STOP保留；没有默认推理、Git提交推送或其它服务器操作。

## 唯一下一步

`ONE_EXISTING_EIGHTH_COUPLING_BOUNDS_AND_DUAL_SENSITIVITY_JSON_UNIT_OR_CLOSE`：只读旧v154的七基/十行norm七dots及投影残余证书、v158固定非负对偶证书，不使用本次未发布值。对完整九个缺失耦合，按“七基投影互内积＋残余内积”分解，用残余Cauchy界并与全范数Cauchy界相交；独立Float/80位有向Decimal核验。完整17行/16成本索引保持，不用区间中点代替真实内积。

同时从旧合法数据核验八基资格，并将这些保守耦合区间代入固定旧对偶权重，计算新增两个signed坐标列对弱对偶上界的影响。只有新上界双证书仍<1，才可关闭对应八基受限域；否则只说明该固定证书不能扩展，八基可行性继续UNKNOWN。报告全部九个区间及原证书实际依赖的耦合，不重跑LP、不换basis或发新模型预算。

完整新30whole/15worker和原CPU1/RSS256MiB/JSON IO/准备/状态退出SHA合同在执行前冻结或关闭；源码函数绑定检查纳入受影响检查。此次失败的native单元不重试，修订版保持默认关闭，不将修复当准入。下一预算未发、未激活。

[完成入口](../../logs/c010_eighth_gate_stop_complete_JSON_20261110_v1/final_state.json)
