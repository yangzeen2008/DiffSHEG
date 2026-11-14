# 状态交叉真实启动STOP：分段工厂遗漏装饰器命名空间，模型尚未前向

2026-11-09。完成[已准入设计](2026-11-09-c010-cold-state-crossover-design-review.md)的独立完整实现及受影响控制后，确实只在指定LAN启动一次；本轮没有停在“能够实现”或请求启动口令。**研究在首次分段采样工厂构造时技术STOP，H_G及新动作质量仍未测量。直接故障已复现并验证一个精确修复，但本失败轮没有第二次模型启动。**

## 已实现并真实消费的单次入口

原v1入口[Run-Cold-State-Crossover-v1.py](../../tools/lan-training-setup/Run-Cold-State-Crossover-v1.py)、[运行角色](../../assets/c010_cold_state_crossover_once_lan_v1.py)、[分叉/评价模块](../../assets/c010_cold_state_crossover_math_v1.py)绑定129研究源。原模型/数学与默认推理不改；内部EE/AA/AE/EA分别显式映射C00/C11/C10/C01，不能将AA当全程A或将AE当旧逐窗半程策略。

一个共享前缀图、40输出屏障、30新producer、六对17340成本/30核心、原资源与2700秒新单次预算已冻结。13项受影响控制原生退出0：原RK4循环AST和分段标量等价、精确100/100边界、六对原JSON数学/缺包及noise拒绝、原native173主字段、调用账、额外输出规则和PS仅解析；无Torch/NumPy或真实模型/质量。这些控制没有重跑旧套件，**也没有覆盖后来失败的实际装饰器命名空间**。

初始未激活controller导入还遇到一次字符串出现两次而“精确一次替换”拒绝，修为两个明确上下文。旧源和[原STOP](../../logs/c010_cold_state_crossover_implementation_20261109_v1/controller_import_STOP.json)保留；这个CPU控制失败不是研究运行或动作结果。

当前正式材料、原授权、13控制和冻结计划位于[当前CPU目录](../../logs/c010_cold_state_crossover_CPU_20261109_v1/plan.json)。真实远端根是`logs/c010_cold_state_crossover_real_LAN_20261109_once_v1`，会话92318已原生退出1，不再轮询/执行旧入口。

## 直接日志与实际/未知分列

owner277104/1794155643.3718684，neural实际263504/1794155643.9444835；启动资源15253MiB GPU空闲、RAM55401476096字节、磁盘295115649024字节通过原门。两模型完整文件/参数摘要恢复发生，进入GENERATE阶段；不能沿用准备期model_reads=0。

[直接worker日志](../../logs/c010_cold_state_crossover_CPU_20261109_v1/STOP_neural.txt)最内层为：

    segmented_sampler(type(t.diffusion).sample_with_inpaint)
      -> exec(compiled original segment definition, ns)
      -> NameError: name 'torch' is not defined

这是定义装饰器求值时的错误，不是模型field调用或质量门。外层owner“缺COMPLETE”及controller最终断言只是后续监督错误。原[owner STOP](../../logs/c010_cold_state_crossover_CPU_20261109_v1/remote_owner_result.json)、[native退出](../../logs/c010_cold_state_crossover_CPU_20261109_v1/native_exit.json)和[neural原回执](../../logs/c010_cold_state_crossover_CPU_20261109_v1/stop_neural_completion.json)保持：

* owner真实19.95299999997951秒，neural原生1，外层launcher20.432139799999998秒。
* neural实际根前hook E=0/A=0，API generation/VJP/updates均0；没有新的状态交叉预测、风险或物理指标。十份EE只是不透明携入，历史8000调用不是新增。原worker回执有明确0，本轮不以owner缺失字段代替它。
* **owner的actual_updates_certified、possible_partial_step、new_generation_root_calls原样null**，不改成0。当前模型前摘要各匹配，后摘要均null；不宣称完成了前后模型张量状态认证。
* 当前neural finally有真实RNG_restored=true、flags_restored=true及CUDA allocated_after_cleanup=0；reserved终态未发布，不补0。当前恢复不能回填历史host/native UNKNOWN。
* 到达失败点前已进行模型构造和采样噪声初始化；没有新field调用不等于没有随机操作。失败点的noise SHA尚未发布，不补造。

## 直接原因和最小修复

原归档`sample_with_inpaint`带`@torch.no_grad()`。`inspect.getsource`得到被包装函数的源码，而原v1工厂却取包装函数的`__globals__`；实际包装函数来自Torch上下文模块，那个命名空间没有`torch`变量。编译定义仍带装饰器，立即求值`torch.no_grad()`而失败。**本次标量夹具剥除了装饰器，漏掉了这一真实调用条件；这是新接线的验证缺口。**

原v1源、plan/claim/STOP均不可改写。独立未激活的[精确修复模块](../../assets/c010_cold_state_crossover_sampler_fix_v2.py)只先`inspect.unwrap(original)`以配对源码和globals，再移除复制定义的重复装饰器。原生成循环本来已经处于`torch.no_grad()`，RK4循环/网格/状态拼接/全部质量数学不变；不恢复任何梯度或改变原生产函数。

[定向控制](../../assets/verify_c010_decorated_sampler_factory_fix_v2.py)保留原装饰器、用另一个stdlib命名空间的wrapper复现原NameError；修复后工厂绑定正确源globals，重复装饰器被移除，生成工厂引用固定后的sample。原生退出0、无Torch/NumPy、未执行模型或原采样体。结果[decorated_factory_fix_control.json](../../logs/c010_cold_state_crossover_implementation_20261109_v1/decorated_factory_fix_control.json)只认证工厂构造，不认证实际Torch分段、40包或质量；不重跑已经通过的标量/物理/IO控制。

## 本次退出、文件和累计预算闭包

独立不透明probe281956/1794155792.5453265在确认owner及三个记录子身份退出后，逐字节重哈希当前E9/Expose88两文件，大小/SHA均与冻结绑定相同；没有反序列化权重。probe原生0，再由独立观察核对probe及研究身份退出，launcher268648按原ISO创建时间核对退出；本地controller35752/1794155641.1900656也已退出。原回执见[probe](../../logs/c010_cold_state_crossover_CPU_20261109_v1/post_stop_probe.json)及[退出/观察账](../../logs/c010_cold_state_crossover_CPU_20261109_v1/post_stop_exit_and_budget.json)。末级观察原生0/SSH完成是观察边界，不无限递归。

owner观测峰tree RSS1795301376字节、全已命名family22659876544字节低原门；不宣称OS瞬时硬隔离。启动资源不当作当前资源。没有读旧十快照20GB或重跑研究。

post-STOP观察墙钟4.015999999999622秒，保守另扣1秒，和owner原浮点合计**24.968999999979133秒**；原2700余额**2675.031000000021秒**。原180准备/传输已耗.43699999999807915，余179.56300000000192。原float全部保留，[失败账](../../logs/c010_cold_state_crossover_CPU_20261109_v1/failure_budget_ledger.json)列各阶段余量：已到达阶段各保守扣整个owner墙钟，清理扣观察+1，未到评分/JSON不新增扣费；阶段余量不是可相加的实际耗时，也不重授原2700。

## 唯一下一步

只将上述已验证的装饰器/globals修复接入一个独立v2完整接续，**使用当前2675.031000000021秒总余额及阶段/准备余量**，旧129源和v1 root/STOP/claim保持。新完整入口须绑定旧STOP/退出/失败账和修复控制，确保生成函数实际引用修复后的sample、原RK4/负控制/40包/30评分/六对质量不变；只验证受影响连接与累计时钟/来源边界。新独占owner/root/nonce和launcher创建前先检查有无同任务会话，不能复用会话92318或再执行v1。

全部接续闭包完成才一次自主执行，不需要人工口令，不原样重启，不在本失败轮再次启动模型，不创建多批准备版本。当前没有v2研究root/claim或活动模型。H_G未测、没有新质量结果，全部既有收益/退化、NO_GO、自然度NOT_MEASURED、协调NOT_ESTABLISHED和历史UNKNOWN保持；不改默认推理、提交Git或操作其它服务器。
