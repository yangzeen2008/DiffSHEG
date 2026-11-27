# 主张与证据台账

> **2026-11-07 C-010当前实验解释补充（不修改结构创新身份）：** [独立结果与讨论v3](records/2026-11-07-c010-results-discussion-draft-v3.md)整合最新匹配九项／四项实验。A五核心改善5.26%–9.85%，B五核心均弱于A；两组仍有1047／1081成本退化，未过完整门。当前保存池即使GT完美整段选择也只有零收益的全E9成本可行。以上仅限既有开发支持，不证明充分训练、总体目标偏移、FM原理必抖或新修复；C-010结构新颖性仍待核验。六项草稿论断及禁用外推见[来源边界](../logs/c010_results_discussion_v3_CPU_20261107/claims_and_scope_v1.json)。本轮仅整合写作，0新模型／更新／评分，冻结论文与既有主张行不变。

> **当前物理导数契约证据E299**：C-047登记实际微扰与原VJP约5%错配及数值未准入。C-044/C-046的原反向配对、KKT和实际输出事实保持；此前剩余差不能全部视为纯非线性余项，真实物理保护解释待完整条件参考检验。见[契约校正](records/2026-10-14-real-directional-derivative-and-stop-gradient-contract.md)。

> **当前单条带有限证据E298**：C-046登记单参数条带最近点一阶可行与真实有限越界，左右臂退化及固定提案停止；没有学习更新。见[实际结果](records/2026-10-14-single-activity-strip-real-finite-result.md)。

> **当前双侧幅度与论文证据E297**：C-045登记既有幅度误差门的上下界解释和事后真实输出复核；4.11/5章新版本已交付，多组约束更新尚未验证。见[复核与论文](records/2026-10-14-two-sided-activity-interval-and-paper-update.md)。

> **当前完整联合与有限点证据E296**：C-044登记完整CFM/B1下方向与实际质量的差别，保护未触发、固定候选停止；仅临时点真实推理、没有学习更新。见[有限点结果](records/2026-10-14-original-cfm-b1-joint-and-finite-point-review.md)。

> **当前优化器方向证据E295**：C-043登记真实源Adam提案会重新产生活动下降方向，以及最终位移半空间的局部可行性；完整CFM/B1和有限步尚未检验。见[方向证据](records/2026-10-14-parameter-projection-adam-and-final-displacement.md)。

> **当前真实模型机制证据E294**：C-042登记真实参数回传及其单案例/零更新边界。见[真实回传](records/2026-10-14-real-activity-projection-parameter-pullback.md)。

> **当前方向约束证据E293**：C-041限定原物理活动输出层投影及参数映射反例；没有将其晋升为真实训练保护。见[约束与边界](records/2026-10-14-physical-activity-projection-and-parameter-boundary.md)。

> **当前目标设计证据E292**：C-040限定中心化配对重建的局部起动/抑制梯度与低活动收缩反例，不能等同完整模型保幅度。见[机制检查](records/2026-10-14-centered-motion-direction-and-amplitude-conflict.md)。

> **当前目标设计证据E291**：C-039限定一个相对活动公式的边界缺陷；C-038仍为真实有限学习证据。见[数学与输出检查](records/2026-10-14-relative-activity-objective-boundary-audit.md)。

> **当前科学证据2026-10-14 E290**：C-038登记真实重建消融及历史参照限制；新增2真实更新、两固定候选均停止。见[结果](records/2026-10-14-reconstruction-rollout-ablation-result.md)。

> **当前科学证据2026-10-14**：C-037登记真实有限学习的联合质量负结果及原始动态分解；工程通过与正式质量准入分开。下方E229等CPU工程条目为各自历史。见[结果与论文转写](records/2026-10-14-rollout-learning-tradeoff-and-paper-transfer.md)。

> E229在新命名空间完成50项完整CPU准入、12项producer IO与17项组件控制，各一次通过，共79项新控制；真实producer3完成staged协议及四个thin-reader元数据验证。ACTfalse，resource_ready=false。没有新Native/GPU、梯度或质量结果；不授物理释放证书。见[R072](records/2026-10-12-native-executor-admission.md)。


> E228已接入canonical16/loader17、受控Job构造恢复和owner STOP；首轮79项CPU尝试中72通过、1失败、6错误。独立修复版7项诊断一次通过，原main50仍FAIL，不能拼接43+7或授予完整准入。仅工程测量准备，无新GPU成本、梯度或质量结果；ACTfalse，未获物理释放证书。见[R071](records/2026-10-12-native-executor-integration.md)。


> E227补齐CPU基线定位、owned Job构造恢复与原owner STOP组件；新39项CPU控制14/12/13分别一次通过。基线resolver已实现但未接冻结outer，四actor保持ACT=false与四处入口拒绝，原生handoff七项仍BLOCKED。只支持组件源码、CPU文件/控制证据；不证明模型初始化、原生权限、物理释放、GPU成本或梯度科学结果。见[R070](records/2026-10-12-native-execution-bridge.md)。


> E226当前15/loader16生成器已实现并产完整非授权flat协议，50项当前源码CPU准入控制与12项producer IO控制分别一次通过；真实runtime8、stdlib shell源和NVML文件raw已采集，16材料仅stat；四读取器实IO重核接受，Native/GPU仍关闭。六声明闭合不代表八原生fresh门完成，不给Native/模型/梯度权。见[R069](records/2026-10-12-native-protocol-producer.md)。

> E225 R2三个native读取器及registration重核已接当前14/loader15 metadata adapter，新32项source-bound CPU控制一次通过；当前Native50未完成、producer/resource_ready/can_launch均false，70项当轮输入与118份历史源码分离。只支持reader源码/CPU元数据，完整Native50、现场fresh门和科学结果仍待。见[R068](records/2026-10-12-native-reader-adapters.md)。

> E224 R2收口当前源码导出的新native准入definition与50项fresh CPU proof；prepared且可进入定向actor适配审查，当前actor_loader_compatible=false、can_launch=false，118冻结源/748历史保护。只支持当前definition与CPU准备证据，不证明完整native协议可执行、真实清理或模型/梯度科学结果。见[R067](records/2026-10-12-current-native-protocol.md)。

> E223九canonical候选完成故障恢复与前置禁启动接线，新28项合成CPU控制一次通过；E222旧50 raw准备witness核验仍can_launch=false，112冻结源/704历史保护；未发行native协议、未改变默认执行链。只支持候选故障恢复与CPU证据；不证明完整native调用闭包、真实清理或模型/梯度科学结果。见[R066](records/2026-10-12-native-recovery.md)。

> E222新50项source-bound CPU准备控制一次通过，fresh50/retained0；共享prelaunch元数据校验成功仍can_launch=false，66项静态import源与8个原生阻塞已记录，100冻结源/680历史保护；九canonical+guard原件保持。只支持CPU准备与静态阻塞证据，不是原生能力、完整native耗时、模型或梯度结果。见[R065](records/2026-10-12-native-admission-plan.md)。

> E221 R2只修正测试canonical import版本归一化，原九canonical+计时库10件核心保持；新8项CPU控制一次通过，native入口staging disabled、reserved native namespace未创建；97冻结源/658历史保护。只支持冻结候选源码和合成CPU接线证据，不代表完整native guard耗时、模型初始化、质量或梯度结果。见[R064](records/2026-10-12-full-guard-wiring-r2.md)。

> E221九canonical迁移和19阶段计时/原清理shield候选接线；CPU8项一次运行7ok/1FAIL，native入口staging disabled、reserved native namespace未创建；95冻结源/626历史保护。整体CPU控制FAIL，仅保留7项完整合成事实及工程版本比较缺陷，不代表候选准入PASS、完整native guard耗时、模型初始化、质量或梯度结果。见[R063](records/2026-10-12-full-guard-wiring.md)。

> E220新8项CPU控制一次通过，一次真实EMPTY Job组件诊断通过；同一个新EMPTY Job的hard_stop、完整空成员query与checked CloseHandle已观察；scripted clock和ledger fault保持原首因/secondary。83冻结源/602历史保护。只支持独立EMPTY Job组件范围；真实Popen/debug/worker释放与完整guard/GPU成本仍unknown。见[R062](records/2026-10-12-native-cleanup-component.md)。

> E219完成完整guard的source/STOP/timing协议与ledger候选合成证据：新8控和一次8case源绑定合成协议通过；22源码锚点、19分项计时定义；monitor5/hash1是静态调用图，逻辑ticks和fake close不代表真实耗时或物理释放；79源/576历史保护。仅源码闭包和合成顺序证据，不能替代真实native/GPU成本、资源释放或模型质量。见[R061](records/2026-10-12-full-guard-protocol.md)。

> E218新6项CPU控制一次通过，一次384项串行CPU ABBA诊断通过；identity_control 32完整块，candidate均值变化-0.49%；export_pair 32完整块，candidate均值变化-6.02%；combined_serial_proxy 32完整块，candidate均值变化0.56%。变化=(candidate/baseline−1)×100%，正值较慢；两variant同serial identity，v3未采用。75冻结源/554历史保护。仅CPU闭合serial wrapper对照；局部export较快不能代表组合、完整guard、GPU或模型收益。见[R060](records/2026-10-12-serial-export-pair.md)。

> E217 R2新8项CPU控制一次通过，一次384项CPU ABBA诊断通过；identity 32完整块，candidate均值变化8.97%；export_pair 32完整块，candidate均值变化-7.13%；combined_proxy 32完整块，candidate均值变化0.94%。变化=(candidate/baseline−1)×100%，正值较慢；候选未采用，跨file读取顺序和串行fail-fast均不等价。73冻结源/526历史保护。仅CPU固定声明对照，不代表GPU、完整guard、模型质量或梯度收益；失败和全部较慢观察均保留。见[R059](records/2026-10-12-metadata-thread-pair.md)。

> E216新6项CPU控制一次通过，一次完整encoder CPU字节哈希与192项元数据观察通过；encoder声明tensor refs=560、唯一storage字节=629086160、实际selected读取字节=629086160、原字节约定hash一致=true；CPU callback=8962。Fake byte view不是真实Torch tensor或native/GPU检查；66冻结源/490历史保护。字节约定一致不是真实Torch成本或native/GPU性能证据；proxy与callback不能回填现场因果耗时。见[R058](records/2026-10-12-checkpoint-cpu-decomposition.md)。

> E215九canonical接入目录v2与四个后迁移观察；CPU新8+保存42=50通过。唯一原预算初始化outer241.329秒，一次原预算初始化失败，首因和partial观察保持。模型初始化=unknown，实际forward=unknown；两Job空/checked关闭=true、两Popen物理关闭=true。63当前源/448历史保护；成本与完整梯度仍待。四个旧独立phase时间被替换；本轮不是GPU加速或质量/梯度结果。见[R057](records/2026-10-12-observed-model-init.md)。

> E214新增6项CPU控制通过，一次ABBA配对诊断通过，保存256项观察。identity均值变化2.24%，候选更快26/32块；export_pair均值变化14.66%，候选更快32/32块。保留新鲜元数据读取与拒绝顺序，候选未接执行链；完整原生门与GPU成本未测。本轮比例限当前CPU组件，不能升级为GPU或论文质量主张。见[R056](records/2026-10-12-metadata-pair-cpu.md)。

> E213新增6项CPU控制通过，一次CPU分项计时通过；保存320项观察。最大独立分项为61源码+8运行时身份，其均值5.572ms。本轮只测当前local时钟、61源/8runtime身份、self进程和E212归档目录；完整原worker门与GPU成本未测。4个后迁移phase槽位候选已验证但未接线；E212的期限FAIL和模型/forward/CUDA终态未知保持。没有GPU加速比或质量/梯度结论。见[范围](records/2026-10-12-hash-resource-cpu.md)。

> E212哈希回调完整native检查3→1及精确分段已接通；CPU新6+保存36=42通过。唯一初始化outer241.229秒，原预算初始化仍FAIL，模型成功正例未取得；checkpoint内容哈希AFTER记录=true、strict装载BEFORE记录=true、CUDA迁移BEFORE记录=true。模型初始化=unknown，实际forward=unknown；原期限11次held Wait和两Job/Popen关闭保存，61当前源/357历史保护。补GPU迁移后置门、loaded-model state_hash及终核的分段观察，并对剩余完整资源检查做有界CPU分项计时；保留原否决后，再冻结新协议取得原预算初始化正例。独立观测减少，未证明瞬时等价或科学质量/速度收益。见[证据边界](records/2026-10-12-hash-guard-model-init.md)。

> E211显式COMSPEC两处env绑定及bootstrap实际检查已实测，原严格CMD/CONHOST准入通过；CPU新3+saved33=36。Torch导入4.629秒、checkpoint读取返回；encoder_state_load始于131.403秒，无AFTER，原240秒期限FAIL（outer241.073秒），模型/forward/CUDA终态未知。同原期限9次held Wait及两Job/Popen关闭保存；61当前源、128历史源/318保护。下一项状态装载有界CPU分段诊断，初始化正例与科学主线仍待。无采样质量、GPU加速比或梯度收益结论。见[证据边界](records/2026-10-12-comspec-model-init.md)。

> E210一次真实初始化155.636秒FAIL，首因精确cmd.exe /c "ver"的basename前缀被绝对路径规则拒绝；model raw阶段27.421秒（E208 123.537秒），Torch导入剩余87.412秒，模型/forward/CUDA终态未知。原期限held Wait258→258→0及终核0保存，两Job空/checked关闭、两Popen物理关闭；整体FAIL保持。新CPU1+saved32=33，128源/281保护；下一项saved seq156 CPU复放，初始化正例仍待。无采样质量、GPU加速比或梯度收益结论。见[证据边界](records/2026-10-12-repaired-model-init.md)。

> E209保留全部raw读取/哈希和逐回调完整native门，将第三轮内部重复门5次降为1次，外层模型能力/资源门保留；pump v2补原两期限内分片等待与失败Wait调用账。12新CPU控一次PASS加20保存关联；未执行native/GPU/Torch/模型，E208期限FAIL和failedWait值unknown保留。118源/250保护，下一项新协议原240秒初始化正例，再接完整50 reference、25/50比较与梯度主线。没有实际速度或质量收益结论。见[证据边界](records/2026-10-12-model-init-repair.md)。

> E208已接原Job实时CREATE暂停门及九模块canonical链，12新CPU控制一次PASS加20保存关联；唯一初始化240.668秒因原240秒期限FAIL。材料两轮100.352秒、模型材料123.537秒，Torch导入开始时仅剩1.053秒；worker done缺失，模型/CUDA/forward/QUERY终态未知。175原生事件仅1 ROOT，停止后EXIT2/Continue/query关闭有记录；debug PI即时等待复核FAIL且原失败调用值未保存，后续原Popen完整八段账、两Job空/checked关闭成立，不能覆盖整体FAIL。106源码/210历史raw及五字段身份保持。下一项有界CPU开销定位及同原清理期限的PI等待/失败账补齐，先取得原240秒初始化正例，再接完整50 reference和25/50比较；不扩预算或自动重跑。见[实际结果与论文边界](records/2026-10-12-debug-model-init.md)。
> E207新8项控制及保存209组事件复核通过，只支持事件级角色检查器的元数据协议。完整三角色exit2/0/0不改E206导入FAIL；未知成员/partial/PID复用拒绝，合法conhost收尾与新孤儿区分。当前CREATE事件泵和canonical原Job尚未接线，映像字节未认证，无新native/Torch/模型/GPU成本/梯度或质量主张。见[组件与论文关系](records/2026-10-12-native-process-role-ledger.md)。
> E206唯一新CPU导入4.210秒仍MemoryError/整体FAIL；正常失败done、8截断帧及class9峰值已保存，三组native出生/EXIT、PI signaled/Job空/owned关闭通过且无强制终止。kernel commit峰1024.020MiB与顺序RSS合计峰358.699MiB分开；接近限额仅支持压力候选，未证OOM唯一原因或当前commit。最终journal显式close未知。原7方法ok一次、原错误汇总FAIL保护且0重跑；不新增质量/GPU速度/梯度主张。见[原件与证据边界](records/2026-10-12-torch-import-failure-evidence.md)。
> E205现场确认本轮默认Torch导入的Python→cmd版本查询→conhost链和两个子进程exit0；唯一4.745秒整体FAIL，worker MemoryError/无导入返回/done缺失，Job空与owned关闭不补PI signaled失败。只支持执行器子进程策略诊断；不能倒推E204身份、把RSS当commit或新增模型质量/GPU效率/梯度结论。见[实际与证据范围](records/2026-10-12-torch-import-cpu-processes.md)。
> E204已把候选接入真实原生窄初始化链：6新控PASS，唯一任务195.786秒因单worker成员子集约束FAIL；两轮完整材料核验共81.494秒，bank阶段返回，但模型/forward/QUERY终态未知。冷platform.system版本查询shell仅静态因果候选，现场成员PID/映像未保存；两Job/Popen关闭不等于model/CUDA引用释放。93源/6,909历史保持，没有新质量、GPU加速或梯度主张，初始化正例和完整reference仍待完成。见[实际事实与边界](records/2026-10-12-guard-fastpath-model-init.md)。
> E203已把高频检查优化成候选组件，22控/256组实际CPU配对通过：三项组合均值25.429→11.003ms、累计下降56.73%；进程观察下降97.26%，同时保留fresh值与四处原生出生/活动核对。结果只覆盖当前self/117源/已归档目录；原QPC/STOP/Job/owner未参加，候选未接生产，不能补E201成功、GPU加速或质量/梯度主张。见[实际结果与论文关系](records/2026-10-12-guard-fastpath-cpu.md)。
> E202只支持CPU瓶颈诊断：原材料两轮2.974秒，identity平均10.723ms/self6.140ms其中ppid96.89%/归档目录8.203ms；目录候选64组同字节配对累计下降67.95%。当前缓存、self PID和归档目录不同于E201原现场，候选未接生产，不能补初始化成功或新的GPU效率/质量/梯度主张。见[原始计时及边界](records/2026-10-11-material-guard-cpu-cost.md)。
> E201新增11条原QPC阶段观察，把唯一240秒初始化期限FAIL的主要耗时定位到两轮完整材料核验，合计230.928秒；bank阶段入口含原文件前置核验，解码是否进入/完成未知。6新控PASS加20保存有效覆盖只支持执行准备，两Job/Popen关闭只支持此次清理事实；GPU/模型/实际forward计数和QUERY finally未知，没有新质量、GPU效率或梯度主张。见[实际阶段和论文关系](records/2026-10-11-native-model-init-progress.md)。
> E200唯一模型初始化尝试在240秒期限失败，原两Job/Popen关闭事实通过；worker终态、GPU/模型及实际forward计数未知。原20控FAIL保留，新版本19保存PASS+新1有效检查和后续CPU目录去重只支持执行准备，不能推导新动作、质量、GPU效率或梯度收益。见[完整证据边界](records/2026-10-11-native-model-init.md)。
> E199以10项新控制及一次实际不响应STOP的worker验证原5秒期限到期后的一次checked TerminateJobObject、原退出码2和Job/Popen清理；5.039秒是该案例从STOP发布前到观察退出的时间，不能推断最坏时延、GPU停止或显存释放。worker finally/QUERY关闭未观察，没有新质量、效率或梯度主张。见[论文关系与证据边界](records/2026-10-11-native-forced-stop.md)。
> E198以10项新控制及一次真实CPU所属STOP核验52.634毫秒观察/119.854毫秒确认退出、停止后callback0与原句柄关闭；只支持该案例的实验停止可信性，不证明GPU停止、强制终止最坏时延或质量/效率/梯度收益。见[论文关系与证据边界](records/2026-10-11-native-owned-stop.md)。
> E197最终v3以21控PASS和15.509秒原生任务核验原Job/QPC资源观察、2,327B独占fsync及原QUERY/Popen/Job清理；v1控制FAIL与v2超128KiB native FAIL保持。仅资源链实际接通，GPU/model/reference/coordinator尚未准入，无新质量、效率或梯度主张。见[范围与摘要证据限制](records/2026-10-11-actual-native-resource-monitor.md)。
> E196以26项一次性CPU控制及9份原源码捕获补齐逐文件加载与full v3接线；只有6叶/3包壳的项目源码约束，实际GPU/模型0、框架/DLL/ABI未验。没有新质量、加速或梯度主张，真实权限/Monitor/Journal/reference仍待连接。见[证据边界](records/2026-10-11-exact-inference-source-loader.md)。
> E195把完整合成reference6600/33/2接入真实Windows Job/QPC，70不同有效控制（原68PASS+新2，原整体FAIL保持）；一次原生CPU完成和原句柄关闭支持执行可靠性。68.546秒与53.836MiB是CPU监督诊断，无模型质量、GPU加速或梯度新增结论；真实GPU/reference issuer未接通。见[证据边界](records/2026-10-11-native-cpu-full-reference.md)。
> E194补齐后端引用管理：53不同有效控为原52PASS+唯一补测1，原53整体FAIL/0诊断保留；4CPU生命周期案例各一次符合预期。模型weakref死亡/存活只描述Python引用，模拟cache和CPU耗时不证明显存归零、质量、加速或梯度；默认执行链及真实GPU准入未切换。见[范围](records/2026-10-11-owned-backend-cleanup.md)。
> E193以54项CPU控制、参考6600/33/2、两timing各8500/51/3与5项预期拒绝补齐调度、原hook清理及异常保留，独审通过。stdlib body计数和NumPy合成输出非数值RK4/Torch/DiffSHEG推理，两STOP是合成资源读数；真实GPU/模型/更新0，不新增质量、加速或梯度结论。见[本轮证据边界](records/2026-10-11-full-cpu-dispatch-lifecycle.md)。

> E192 v3整体PASS_CPU_RESOURCE_STOP_DIAGNOSTICS，旧v1/v2执行前源码FAIL且各0控制/0native保持；CPU资源STOP与合成field-call检查不产生模型质量、加速或梯度结论。见[本轮证据](records/2026-10-11-live-monitor-resource-stop.md)。

> E191新CPU退出链终态PASS_CPU_NATIVE_ENTRY_HANDOVER，不产生模型质量/加速/梯度结论。见[本轮证据](records/2026-10-11-native-close-integration.md)。

> E190实测父子CPU入口双消费、正常worker0及Job0，最终Popen判据错误使整体FAIL；137原CPU控与37修复CPU控通过，不能补原close PASS或科学质量/速度/梯度结果。见[实际边界](records/2026-10-11-native-entry-capability.md)。

> E189真实train bank物理audit与原card一致，补齐输入正确性；102新CPU控通过。没有新生成动作、质量/加速/梯度主张，actual capability/reference issuer仍待实现。见[本轮边界](records/2026-10-11-full-job-entry-material.md)。

> E188以74项CPU控制、16件真实raw材料/原inode复验及私有reference文件重载补实验材料与接线可信性；真实encoder/physicalbank/device/eval/no-grad及actual capability/reference issuer仍未接通。GPU/模型/真实完整采样0，未增质量、加速或梯度主张；旧VJP FAIL/完整0/2/formal NOT_SET/训练NO-GO保持。见[范围](records/2026-10-11-full-material-reference-files.md)。

> E187以112项CPU控制及一份原2角色STOP/清理现场补运行可信性；wrapper序列化失败保持，离线关联/独审不替代driver成功。新v2 JSON比较/另5纯CPU控制PASS，未实际原生运行。GPU/模型/更新0，没有新质量、加速或梯度结论；旧VJP FAIL/完整0/2、formal NOT_SET、训练NO-GO保持。见[论文关系与证据边界](records/2026-10-11-direct-runtime-cpu-stop.md)。

> E186新增72项CPU监督/结果关联控制PASS；唯一nativeCPU在conhost身份拒绝、预期STOP/完整角色未完成，Job清理独审通过。仅执行可信性准备与失败归档，GPU/模型/数组解码0，未新增质量或加速主张；真实full入口与reference权威仍待接通。旧VJP FAIL/完整0/2、formal NOT_SET、训练NO-GO保持。见[CPU范围与原生负终态](records/2026-10-11-full-native-supervisor-cpu-rehearsal.md)。

> E185补齐完整自身历史25/50单作业接口的CPU准备，108项当前有效控制与独审PASS；33/51窗仅合成durable，真实模型/原生/GPU0、actual factory拒绝。未证明减抖、加速或模型质量；新实际native入口、材料/finalseal及完整reference权威仍待接通。旧VJP FAIL、完整0/2、formal NOT_SET及训练NO-GO保持。见[CPU证据边界](records/2026-10-11-full-sampling-executor-preparation.md)。

> E184取得新四来源一次真实冷首窗成本：batch4/RK4-50/200calls，14.6189703秒、CUDA allocated643.642MiB，0更新/持久状态不变，最终监督链与独审通过。只支持单次成本，不新增质量、加速比或训练梯度结论；完整reference/timing执行器与材料复验仍待接通。见[实测与范围](records/2026-10-11-development-sampling-cold200-actual-cost.md)。

> E183完成最终监督结果与文件准入关联，8组349新CPU检查通过；残留PASS、原进程/文件身份不符或外层失败均拒绝。仅增加执行可信性验证，真实原生/GPU/模型0，没有新模型质量、加速或梯度结论。见[结果与范围](records/2026-10-11-final-outcome-admission-joins.md)。

> 状态建议：`待核验` → `已复现` → `可入正文`。摘要、结论和创新点只使用“可入正文”的主张。

| ID | 论文主张 | 当前数字/表述 | 证据位置 | 状态 | 风险与下一步 |
|---|---|---|---|---|---|
| C-066 | 双流时序 1D-Conv VAE 潜空间结合有向 `x0`-prediction Conformer-DiT-1D 流匹配可在开放验证面板及 52 段独立跨场景测试集（4 演讲 + 48 对话）上根治高频抖动、保持幅度与口型并提速 5–11× | 开放四段验证：8门禁评审E9 1/8(高频1.70×/腕尖峰49.7%)、Official 4/8(缝内比1.98/手指冻结7.38°)，LFM_v1_b4与LFM_v3c_c155均过8/8(分54.29/54.65)，LFM_v4d4_c135达最优分53.74(0-2/2-4Hz 0.91/0.78×)；**独立52段冻结终评(18,720帧/模型)**：吞吐339–355 FPS(vs E9-RK25 65.1 FPS提速5.4×)；4未见演讲LFM_v1_b4分41.15(vs E9 77.31，腕尖峰4.7% vs 59.2%)，LFM_v3c_c155 PCK 92.34%；**48域外对话**：E9高频4.25×/震颤6.78×/腕尖峰67.4%/分117.79，而LFM_v4d4_c135分47.81(PSD 0.97/0.94/0.54、幅98.7% GT)，LFM_v1_b4高频0.47×(降9.0×)/震颤0.71×(降9.5×)/腕尖峰5.7%(降11.8×)/嘴MSE降24.2%，LFM_v3c_c155全52段总分47.27/PCK 87.82%/臂33.54°，4/4说话人全面胜出 | [独立52段终评](records/2026-11-27-c010-independent-test52-results.md)、[循环与消融台账](records/2026-11-26-c010-latent-fm-research-loop.md)、[52段JSON](../logs/c010_independent_test52/test52_report.json) | **可入正文（已完成独立 52 段跨场景测试验证）** | 仅训练于演讲缓存，48对话上半脸jerk偏柔和(0.48–0.55× GT)；2×版在安静对话上反转震颤略升至1.13×（4×版稳守0.71×）；独立人类双盲打分仍待补充 |
| C-065 | 分区域、动作强度与来源分层的联合评价可能识别少动造成的表面平滑收益 | 既有活动量分层/学习取舍诊断提供动机；新协议及解释力未验证 | [R001](records/2026-10-18-evidence-driven-innovation-candidates.md#c-065保留表达强度的联合质量评估) | 候选评估贡献，未开展新验证 | 非独立核心算法或新指标首创；防匹配选择偏差，片段/说话人作为统计单位 |
| C-064 | 分区域随时间变化的动作强度与形态联合建模可能改善保幅度平滑性 | 既有幅度—平滑性取舍提供动机；结构、物理参数化和消融尚未实现 | [R001](records/2026-10-18-evidence-driven-innovation-candidates.md#c-064分区域随时间变化的动作强度与形态联合建模) | 候选生成结构，未验证有效性或首创 | 不用测试GT幅度；解耦已有近邻，不声称满足全部物理门限或自然度收益 |
| C-063 | 冲突证书驱动的按需方向扩展可能提高相同导数预算下的修正效率 | E316参数空间遗漏分量和E394/E397响应/冲突为动机；新组合VJP与扩展尚未执行 | [R001](records/2026-10-18-evidence-driven-innovation-candidates.md#c-063冲突证书驱动的参数方向扩展) | 候选方法，未实现/未验证 | 先核正幅度下界表达；打破旧证书不保证可行或有限质量；投影/对偶/列生成不是本项目首创 |
| C-062 | 本例固定旧Adam方向不能以单一标量满足42区域数值线性区间 | 84既有四点导数重算、42行保留、相反符号证书及六子集 | [R003](records/2026-10-16-fixed-direction-interval-conflict.md) | 同锚点固定方向的数值线性模型 | 非全部参数方向或真实非线性无解，未取新步长/候选，无质量收益 |
| C-061 | 本例六聚合一阶响应不足以确定左手指整段一阶响应 | 完整参数法向的非零正交分量、六近零内积、七行参数Gram数值秩7 | [R002](records/2026-10-16-real-parameter-regional-information-gap.md) | 同锚点完整物理参考图、原参数欧氏坐标的局部信息证据 | 11.10%非质量贡献，非全部42独立/有限可行证明，无新候选/训练 |
| C-060 | 该原恢复修正已在一阶牺牲左手指full，聚合目标下降不保证区域逐项改善 | 原真实完整法向对δ为正、六分块加权抵消；实际输出同向，线性射线不可行证书 | [R001](records/2026-10-16-left-finger-first-order-sacrifice.md) | 同已见锚点、固定修正、完整物理参考图的参数/端点代数归因 | 非逐块参数归因/新消融或真实非线性无解证明，未生成新候选/训练 |
| C-059 | 同锚点已有六聚合梯度和一逐区域法向可作为补全42行的固定线性基的一部分 | 真实输出秩42/已有组合秩7、系数逆/69k输出恢复、七完整地图21方向检查 | [R010](records/2026-10-15-region-gradient-information-reuse.md) | 输出信息复用和已有参数输入同锚点，35新基行是充分构造 | 非参数秩/下界证明，完整参数恢复与误差上界未验证，42图/有限质量未准入 |
| C-058 | 同拒绝点左手指full固定参数方向的真实数值检查通过 | ±h/±h/2四点，两个中心导数比完整参数内积及互相一致，三项3/3 | [R009](records/2026-10-15-single-region-parameter-numerical-result.md) | 单开发锚点、一个区域/方向、固定数值尺度 | 无全方向/严格误差上界或有限质量保证，42图未齐、旧STOP保持 |
| C-057 | 本例左手指full固定输出法向与直接物理能量的真实参数回传在原容差内一致 | 两次原生VJP、156042224对坐标超差0，完整前向/状态/关闭及总成本复核 | [R007](records/2026-10-15-single-region-two-path-parameter-cost-result.md) | 同拒绝点/B1的单区域完整物理参考图实现等价及实际成本 | 非参数有限差分或42图/训练成本证明，无新质量，旧STOP保持 |
| C-056 | 本例逐区域物理能量可保留全部42输出法向，包括19合法区域 | 原物理模块、168微扰、14解析区域、旧GPU输出梯度重建及真锚点加载一致 | [R005](records/2026-10-15-individual-interval-output-normal-bank.md) | 已保存真实运动轨迹的输出一阶算子及输入一致性 | 不保证模型参数法向非零、静止起动或有限质量；参数成本未测、旧STOP保持 |
| C-055 | 活动恢复计数与逐区严重度、完整质量身份会有不同取舍 | 左手指4→2失败但M增64%，CFM22修复19新增，嘴jerk自身能量升高 | [R004](records/2026-10-15-region-restoration-attribution-and-thesis.md) | 同一真实开发输出的端点归因与NumPy等价检查 | 不证明跨样本因果、音唇同步或自然度；逐区域参数修正未实现，旧STOP保持 |
| C-054 | 全区域一阶恢复可减少越界但仍无法保证有限质量，平方目标要求固有余项 | 实际23→13违反、CFM39退化、左手指M增大，六端点分解 | [R003](records/2026-10-15-saved-restoration-output-quality-result.md) | 单例固定修正、已有真实输出CPU复核 | 原GPU完整成功回执缺失；整体quality未评估，候选STOP且无训练准入 |
| C-053 | 全42区域分组越界函数存在本例唯一一阶恢复修正 | 六真实156M参数地图、64活跃集和保存156M坐标复核 | [R002](records/2026-10-15-all-region-restoration-proposal-and-point-stop.md) | 仅一阶约束和单例完整地图，不保证有限输出改善 | 实际修正点截止未完成；42区域/173指标未评估，无训练准入 |
| C-052 | CPU备用权重可保持已完成真实参数梯度，但不证明20分钟整链可行 | 两版左臂/左手指312M坐标及SHA一致，六阶段成本预估1174秒 | [R001](records/2026-10-15-restoration-resource-stop-and-storage-equivalence.md) | 仅两组/同一已见参数点的等价及实测阶段成本 | 6图未完成、实际总调用未知，未生成/接受修正点，完整恢复回执缺失 |
| C-051 | 活动有限越界包含正端点平方项与可负的参数到端点差，full保护不能保证块级活动 | 42精确分解/126能量，左臂full通过但两块失败；六新全区域函数12输出导数通过 | [R035](records/2026-10-14-finite-energy-decomposition-and-restoration.md) | 单已见真实端点的精确恒等式及新输出函数 | 不是Hessian界/因果分离；新参数恢复未执行，原质量STOP不变 |
| C-050 | 完整条件导数校准和多组一阶可行仍不足以保证有限活动质量 | 新高阶54核对通过、六full最近点156M/KKT通过；五活跃full组正余项/越界，42区23违反、对CFM42指标退化 | [R034](records/2026-10-14-nested-calibration-and-six-group-finite-result.md) | 一已见片段/seed、固定反向配方及唯一参数点的局部反例 | 原32/36及质量尺度失败保留；无全空间/曲率/泛化保证，未获新学习准入，局部收益不替代联合门 |
| C-049 | 完整物理梯度校准与多组有限保护须分开验收 | 六full 32/36固定核对、4项h²误差；旧条带一阶0.010113在界内而有限0.013121越界，完整文件分解 | [R033](records/2026-10-14-six-group-physical-gradient-and-finite-boundary.md) | 单已见单位/seed/三方向的多组校准与旧有限余项 | 事后外推非准入、无第三尺度/曲率界；未求解多组提案/新有限输出，非质量或泛化收益 |
| C-048 | 物理活动监测需保留当前条件及模型生成历史的参数依赖 | 三真实模型/检查点同值、单路径2/6/双路径6/6固定数值导数核对，两完整156M梯度 | [R032](records/2026-10-14-full-forward-condition-and-generated-history-gradient.md) | 一已见单位/一seed/一个活动组/三参数方向的条件路径隔离 | 不外推全部参数方向、其他指标或泛化；无有限质量/训练通过，原训练policy保持 |
| C-047 | 原停止梯度计算图VJP不应未经核对就当参数真扰动的物理活动导数 | 双尺度真微扰两方向约−5.20%/+5.16%；13独立能量一致，表达支持与detach相符，4质量导数未收敛 | [R031](records/2026-10-14-real-directional-derivative-and-stop-gradient-contract.md) | 单已见单位实际前向/反向契约与现行残差解释校正 | 未隔离唯一原因或测完整条件VJP；锥证书仅有限矩阵、非真全空间；原训练策略/源码不改，参考仅编译，无质量晋升 |
| C-046 | 单B1活动条带最近点在该例一阶可行，但有限位移仍越界且有姿态取舍 | 真156M/KKT误差0、原/联合下降；能量0.052456>0.050446，CFM58退化/幅度1.083 | [R030](records/2026-10-14-single-activity-strip-real-finite-result.md) | 单已见单位真实参数推理的非线性保护边界 | 未多组/新学习；固定scale1/Double/同片seed，历史参照起点重放，指标相关；不否决全部约束方法或保证泛化 |
| C-045 | 既有幅度误差门等价于双侧活动区间，该例单边防下降会漏过上界 | 独立168标量/126分类；两点各16上界/4下界违反，右手指线性增量0.01918>允许0.01111 | [R029](records/2026-10-14-two-sided-activity-interval-and-paper-update.md) | 事后规则等价/限定局部机制，已转论文 | 同一已见输出/相关组区；非新预注册或自然度阈值，不证明新约束位移可行/质量通过，未新增模型或更新 |
| C-044 | 完整CFM/B1联合提案一阶活动增加不保证有限位移质量通过 | 三真实156M图/源Adam；实际幅度0.938→1.239、pose升；联合对CFM23相关退化/72连续性项降低 | [R028](records/2026-10-14-original-cfm-b1-joint-and-finite-point-review.md) | 真实单例有限点推理与优化机制边界 | 已见片段/seed/Double/固定scale1；保护未触发，变化很小、指标相关，非正式学习/显著性/独立质量或泛化；无step/提交 |
| C-043 | 参数梯度约束不自动约束源Adam位移，本例最终位移投影满足单约束一阶条件 | a·h约0、源Adam a·u−0.01942、最终约0；312M提案/156M最终复核，计数仍1510 | [R027](records/2026-10-14-parameter-projection-adam-and-final-displacement.md) | 真实梯度/源状态的CPU提案机制 | 未执行模型或step；只辅助梯度/已见E9 cold右手指，CFM/B1、多组及有限步未验证；改变位移规则而非标准Adam/质量改善 |
| C-042 | 真实模型回传后仍出现活动下降的一阶方向，输出投影不能单独作为训练保护。 | q·g′=-1.5881868e-22，实际(Jᵀq)·(Jᵀg′)=0.71700968；3VJP/552参数/三156M映射 | [R026](records/2026-10-14-real-activity-projection-parameter-pullback.md) | 仅当前真实局部梯度机制 | 已见E9/Scott/cold/full/right_fingers、冻结CPU输出梯度与隔离Double；未执行参数step，不是Adam/原CFM、全局保幅度或质量，作者另一实现复核 |
| C-041 | 在所检真实输出可去除低活动的一阶收缩分量，但不自动保证模型参数方向 | 288约束102低活动/90修正、348VJP/374数组；解析q·g′=0而实际线性Jacobian活动变化−1 | [R025](records/2026-10-14-physical-activity-projection-and-parameter-boundary.md) | 输出层局部机制与普遍保证反例 | 数学J非真实网络；同片重叠范围/GT参考、原物理能量而非归一化face径向值，非有限步/Adam/原CFM/质量，下一真实回传未开始 |
| C-040 | 中心化配对重建可提供所检局部方向梯度，但活动不足时也可偏好径向收缩 | 288真实组、50输出VJP/132方向导数；32表情精确分解17个P<G且径向导数正 | [R024](records/2026-10-14-centered-motion-direction-and-amplitude-conflict.md) | 仅输出层/已见配对目标机制证据 | 同一已见片/重叠单位、归一化face尺度、作者另一实现；非参数更新/泛化/质量，旋转非凸及静态姿态盲点保留 |
| C-039 | 当前无epsilon相对平方活动能量公式不能独立保证活动恢复与静止抑制 | 288真实能量一致且实际梯度非零；两种静止边界loss1/输出梯度0或1e-18，324解析导数核对；联合零点不连续 | [目标审查](records/2026-10-14-relative-activity-objective-boundary-audit.md) | 可入正文（限该公式的数学/输出层边界） | 受控静止输出/GT不是新模型样本；不否决所有幅度正则或与CFM组合，未检查模型参数梯度/学习质量 |
| C-038 | 当前局部两更新消融中，新增rollout导数块伴随更强活动压缩，重建组接近原基线但未通过联合门 | 新重建2更新/7002调用；self右手指activity/GT baseline0.40447、重建0.40414、full8 0.15214，face0.93635/0.93625/0.42855；34/57回归、CPU990行一致 | [实际消融](records/2026-10-14-reconstruction-rollout-ablation-result.md) | 可入正文（仅局部开发负结果/描述性线索） | 历史参照、同片同seed重叠/各2step/作者复核；移除导数改变总权重/clip/Adam，非单项因果或正式质量，两固定候选关闭 |
| C-037 | 所选完整滚动监督的有限学习产生连续性收益，但未守住活动与分组保真 | E287两组各2实际更新，cold33/self40回归；E288自身手势jerk/GT0.420/0.409、右手指活动0.368/0.152、表情活动0.536/0.429，432组另一实现复算 | [真实更新](records/2026-10-14-four-update-local-rollout-paired-trial.md)、[分解与转写](records/2026-10-14-rollout-learning-tradeoff-and-paper-transfer.md) | 可入正文（仅限局部开发负结果） | 同一已见Scott片/同seed/两个重叠单位/2步每组、隔离Double、作者自检；非泛化/自然度/长期趋势，无法定位八分量中单项原因，固定候选不准入 |
| C-036 | 四条固定开发来源的所选64条输入可还原到原始物理GT | 92输入/11源绑定；目标/波形重叠bitwise，64原音频差0，SO3最大4.235263e-6度、face3.612874e-8，独立内容复读通过 | [CPU输入与对齐](records/2026-10-11-four-source-condition-bank-and-gt-alignment.md)；[E180现场边界](records/2026-10-11-development-sampling-metadata-integration-and-wall-timing.md)；[E181时钟验证](records/2026-10-11-owned-qpc-clock-and-cpu-stop.md)；[E182生产CPU接入](records/2026-10-11-production-qpc-clock-integration.md) | 已复现（仅所选输入） | 未证明新生成质量/加速/泛化；历史facial身份缺失，全LMDB SHA未验，train/GT已使用；E180 wall2.015秒拒绝保持，E181仅独立CPU夹具通过；E182生产契约321CPU覆盖为历史；[E184真实cold200](records/2026-10-11-development-sampling-cold200-actual-cost.md)取得200calls/14.619秒，完整参考与新质量尚待执行 |
| C-035 | 当前训练开发来源已有GT使用，额外连续生成片段不能自动算盲验证 | 原train416/416与396330帧GT审计已完成，旧any-development排除候选0；有限128协议目录+小包索引保守排除143片，修订范围273仅元数据合格；四条哈希提名已完成E175输入核验及E184冷首窗成本，完整连续生成未执行 | [来源登记与范围修订](records/2026-10-11-development-source-registry-and-nominations.md)；[实际冷首窗](records/2026-10-11-development-sampling-cold200-actual-cost.md) | 已复现（限定元数据登记范围） | 不宣称完整历史、never-trained、独立source/session或heldout；四提名条件包/GT内容已由E175核验；E184冷首窗成本已取得，完整参考/新质量尚未执行，训练NO-GO |
| C-034 | 当前FM E9六来源开发汇总支持25步效率候选，同时暴露手指动态代价 | 6train片/4speaker/2嵌套种子，合并手臂+0.1086%、手指−0.1640%、嘴颌+0.0153%；手指jerk+1.2127%且完整逐源6/6增加。旧batch2/4采样各节省51.1761%/49.6288%；102168独立数值复算通过 | [六来源CPU汇总](records/2026-10-11-e9-six-source-cpu-quality-summary.md) | 已复现（限定开发统计，非最终主表） | 片段嵌套speaker、种子嵌套来源；本轮无新GPU。计时保留批宽/单次顺序，未评估正式非劣、自然度、人口泛化或音频端到端效率；25候选不改默认 |
| C-033 | 当前FM E9的四来源完整自身历史中，25步节省采样成本但未解决动态问题 | E172同步采样合计216.612→109.110秒、节省49.6288%；手臂/手指姿态+0.0358%/−0.0665%、嘴颌+0.0038%，手指jerk+1.1718%；全部来源/阶段及独立复算保留 | [完整质量与采样成本](records/2026-10-11-e9-batch4-closed-loop-quality-comparison.md) | 已复现（限定开发统计，非最终主表） | 四条已开放train片/两嵌套种子、一次有序采样；无正式非劣、自然度、泛化或原始音频端到端效率。25候选不改默认，接缝/段内问题仍在 |
| C-032 | 已见异常位置的末轮路径干预可以降低跳角，但不足以改善完整自身历史续窗的联合质量 | E151目标160.428°→67.285°、受影响最大79.878°；Scott244123手臂匹配jerk+18.56%，Lawrence244123接缝手指jerk3.21倍；257工程检查48失败，独立复算一致 | [固定状态分支及真实续窗](records/2026-09-27-official-final-resampling-counterfactual.md) | 可入正文（特定开发机制负结果） | 仅一个窗口的一次末轮路径，同时删回加噪和额外去噪；两片两种子/相关检查非独立样本，不外推全部重采样或FM优劣；候选已关闭 |
| C-031 | 共同身份开发片上，官方模型相对FM E9有姿态与表情优势，但幅度方向未全部复现且存在少动和偶发翻转 | E149两片两种子手臂姿态27.016° vs39.943°、脸RMSE.05050 vs.11176；幅度逐对仅2/4改善，右手指幅度.525×GT，一例160.428°窗内跳变 | [共同身份前瞻复核](records/2026-09-27-official-shared-speaker-replication.md) | 可入正文（当前已训练模型的开发比较） | FM已训练过这些train片，官方具体clip归属/预算未匹配；相同缓存条件非自定义入口端到端复现，不是算法单变量消融或最终泛化 |
| C-030 | 单窗边界保持不保证修改后提交序列连续；必须验证下一窗确实继承同一条已提交轨迹 | E145两组旧目标各60/60交接不一致，直接拼接使手指边界jerk增43.92%/62.07%，整链增18.45%/26.08%；GT及两代原滚动通过历史与局部/物理边界等价检查 | [E146身份、实际边界与7项回归](records/2026-09-26-v5-hand-residual-sequence.md) | 可入正文（特定离线标签及序列契约） | 未重采样修正历史下的模型响应；不得写成真实闭环候选退化、生产拼接bug或全部残差机制无效。自身历史身份只是必要条件 |
| C-029 | 固定单窗接缝并降低手指姿态偏差的离线目标仍可能恶化局部活动强度 | E145单一半幅/10°静态残差目标使E9/E140后续手指姿态−9.72%/−9.87%，单窗接缝不变；E140 Lawrence右手幅度1.0461→1.1044×GT，绝对对数距离增量0.05428超过0.05；两参照合计6/302门槛失败 | [E145全部目标、逐侧门槛与独立核验](records/2026-09-26-v5-hand-residual-target.md) | 可入正文（特定离线目标反例） | GT构造非模型预测；[E146](records/2026-09-26-v5-hand-residual-sequence.md)进一步确认实际提交边界不保持。候选未学习或自反馈滚动；不在同片调参或按姿态单项准入训练 |
| C-028 | 在四条新诊断train源片上，生成手指历史的持续偏移与时间变化均远超原训练噪声，直接接回GT未来有明显接缝代价 | E9/E140历史SO(3)均值能量73.30%/72.10%；归一化均值误差为原噪声234.65/214.29×，形状为30.36/30.21×；硬接手指接缝6.016/5.834×GT，对应原生成1.975/1.473× | [E144片段隔离、分解及硬接诊断](records/2026-09-26-v5-hand-history-distribution.md) | 可入正文（新诊断train源片描述） | 主FM训练过这些源片，4片一种子非独立泛化；分解非根因份额，硬接负结果不否定所有目标；E140两片姿态更差且合并速度/幅度下降，未获训练准入 |
| C-027 | 所测严重手指退化窗口对手指自身历史的响应大于对其余关节历史的响应，但不能忽略动态及跨关节作用 | 片4000末窗E140四格姿态为6.408/19.388/8.895/20.236°，E9亦同向；所选25状态E140合并为12.651/13.492/12.996/13.856°；末窗旧/旧与新/新幅度0.384/0.956×GT | [E143全分组与动态结果](records/2026-09-26-v5-hand-history-groups.md) | 可入正文（已见固定状态诊断） | 五片四说话人一种子；实际两组扰动未匹配幅度，混合输入可能偏离联合分布；不是敏感性普适常数、训练根因比例或可部署修复；无历史首窗未处理 |
| C-026 | E140残余手指退化在已见固定窗口上明显依赖自身历史，且无历史首窗有独立姿态偏移 | 片3000首窗新增误差88.54%在左手；E142固定E9历史时五片手指均改善，换E140历史则使两代模型五片合并误差均增加；片4000末窗新模型接旧历史20.236°→6.408° | [E141定位](records/2026-09-26-v5-hand-field-regression.md) / [E142四格干预](records/2026-09-26-v5-hand-history-factorial.md) | 可入正文（固定状态敏感性） | 五已见片/四说话人/一种子，固定五偏移非整链；交换全前缀，未隔离手指与其余关节历史；不是根因占比或新目标训练成功证据 |
| C-025 | E138的手指退化并非只发生于首窗，且已见片新增平方误差主要为窗内残差均值变化 | 自身历史手指RMS13.58°→14.74°；新增32.93 deg²中29.30 deg²属于局部SO(3)残差窗均值，首窗直接份额14.88%；片4000右腕jerk5.72→8.36°/帧³ | [E139逐窗／逐关节与1016标量核验](records/2026-09-26-v5-hand-regression-localization.md) | 可入正文（描述性定位） | 五已见片／四说话人／一种子；残差分解不等于因果份额，首窗传播未被隔离。后续[E140远程试训](records/2026-09-26-v5-hand-field-remote.md)完成但仍有4项质量失败，未根治手部退化 |
| C-024 | 全数据续训中的参数与运行统计隔离可保护本批表情输出，但手势联合质量仍失败 | E9上只更新手势5轮/755步；双历史共346800个表情系数逐值不变。自身历史手臂姿态31.59°→29.27°、段内jerk1.414→1.367×GT，三片手指姿态及一片手臂/手指jerk退化超限 | [E-138完整结果](records/2026-09-26-v5-late-gesture-isolation-admission.md) | 可入正文（有界优化消融） | 五已知开发片/四说话人/一种子，不能当独立泛化、自然度或长训放行；保护表情不等于修复E9原有表情误差，DEVELOPMENT_FAIL_STOP |
| C-001 | Flow Matching 的关节精度优于同设置 DDPM | 六月500epoch归一化轴角消融：`FM_aa_velAcc` PCK `23.05%`/MSE `1.0134` 对`DDPM_v2` `20.56%`/`1.1810` | [六月统一消融表](../article/experiment_results.md#1-完整消融与表示对比数据)；[模型身份审计](records/2026-09-25-legacy-fgd-provenance-audit.md) | 待核验（历史口径） | 不是五月FM_v6对DDPM_v1的FGD同一对比；需绑定checkpoint/样本/旧指标脚本，不能与当前SO(3) PCK混列 |
| C-002 | 1-Step 可实现超实时生成 | 旧记录`533 FPS`、约`1.6 s / 855 frames`；**并非已测单帧响应延迟** | [1-Step 分析](../article/experiment_results.md#1-step-推理深度分析)；[原日志追溯](records/2026-09-25-legacy-speed-claim-trace.md) | 待核验 | 算术接近，但缺原始计时、硬件、warm-up/重复、帧数和端到端范围；不可宣称部署实时达标 |
| C-003 | 1-Step 相比 DDPM 显著加速 | `33.3×=533/16 FPS`；`1100×=66/.06 s/batch` | [旧结果表](../article/experiment_results.md#与原版-diffsheg-ddpm-对比)；[算术与负载审计](records/2026-09-25-legacy-speed-claim-trace.md) | 算术来源已定位，实验仍不可比 | 两套数字隐含不同处理帧数/负载；没有同条件原日志前不可任选一种作为确认加速比 |
| C-004 | FM_v6 在同一评估器下显著降低 FGD | 五月旧表`36.5`对`379.3`（FM_v6对DDPM_v1，per-clip mean） | [旧FGD表](../article/experiment_results.md#同评估器-fgd-对比-ddpm-vs-fm)；[来源审计](records/2026-09-25-legacy-fgd-provenance-audit.md) | **本地不可复算，暂不入主结论** | 本地无FM_v6目录、指定FGD权重路径缺失且同名占位0字节；当前代码总体FGD非旧表逐clip mean，须找旧脚本/权重/输出及同样本配置 |
| C-005 | 物理约束改善轴角模型精度 | Base/Vel/Vel+Acc 的 PCK 约 `23.01/23.01/23.05%` | [统一消融表](../article/experiment_results.md#1-完整消融与表示对比数据) | 待核验 | 改善幅度很小；需要多次运行或避免使用“显著提升” |
| C-006 | 6D 表示提高多样性但降低精度 | 500 epoch：Diversity `0.6663`，PCK `16.13%` | [统一消融表](../article/experiment_results.md#1-完整消融与表示对比数据) | 待核验 | 将现象与原因解释分开，重投影误差机制需文献或额外实验支持 |
| C-007 | 训练耗时低于 DDPM | 旧表为约 `15h` vs 推估 `63h`，约 `4x` | [主结果表](../article/experiment_results.md#与原版-diffsheg-ddpm-对比) | 待核验 | DDPM 时间标为推估，不宜写成实测结论 |
| C-008 | SO(3) 释放过渡可消除轴角分支导致的小臂长弧旋转，且无需重训 | 典型段左前臂最大角速度 `168.5→20.0°/帧`；最坏路径/端点比 `37.23→1.00`；三段窗口重叠 RMS 仍为 `0` | [修复前后审计](../bvh_output/long_validation_trials/so3_release/forearm_before_after.json)；[三段汇总](../bvh_output/long_validation_trials/so3_release/metrics_summary.json) | 已复现（3 段） | 当前证据是有界长样例；正文若作普遍结论，需补全验证集关节级 SO(3) 统计 |
| C-009 | 固定 7 帧释放并非唯一合理选择；5 帧在当前长样例中更接近 GT 动态幅度，同时压低危险的前臂边界峰值 | 在典型/高强度段，`blend=5` 的速度比分别为 `0.99/0.96`，优于 `blend=7` 的 `0.85/0.82`；jerk 比为 `0.64/0.92`，而不释放时为 `1.46/1.98`；左前臂峰值从不释放的 `52.7/108.5` 降至 `30.3/31.7°/帧` | [验证记录](records/2026-08-30-transition-blend-validation.md)；[固定条件消融](../bvh_output/long_validation_trials/transition_blend_ablation.json)；[视觉材料](../bvh_output/long_validation_trials/transition_blend_ablation/README.md) | 已复现（3 段） | 不能据此声称全数据最优；安静段 `blend=5` 仍有约 `45.5°/帧` 峰值，下一步需全验证集统计、边界自适应或外推限幅，并进行去标签盲评 |
| C-010 | 同一联合流状态中以停止梯度的干净表情估计条件化手势 | 当前实现的单向信息流与两项等预算 E9 暖启动对照 | [最新近邻与证据复核](records/2026-11-16-c010-method-claims-audit.md) · [模型实现](../models/transformer.py#L799) | **已有实现与消融证据，结构优先权待核** | TalkFlow 已联合输运表情、身体潜变量并进行双向区域交互和积分输出监督。表情输入、自由区回传两项 755 步对照均未达双臂姿态改善门槛。条件方向、不同训练设置和感知收益仍待检验。 |
| C-011 | 在同步主模型及其实际 sync-v1 关节布局的全验证集上，7 帧 SO(3) release 相比 5 帧降低极端手臂边界旋转，同时几乎不改变旋转保真度 | 最大手臂边界角速度 `173.11→64.05°/帧`，异常率 `4.389e-4→3.566e-4`；rotation MSE 仅增加约 `0.08%`，PCK 下降约 `0.026` 个百分点 | [最终验证记录](records/2026-09-02-sync-v1-final-validation.md)；[blend5 指标](../bvh_output/full_validation/sync_fullval_blend5_metrics.json)；[blend7 指标](../bvh_output/full_validation/sync_fullval_blend7_metrics.json) | 已复现（全验证集、同布局内部） | sync-v1 布局不是原作者 canonical `spine_neck_141`；不能外推为严格同关节子集对比。blend7 仍存在过平滑代价，默认值需完成修正版窗口 1392/1447 盲评后冻结 |
| C-012 | 显式前缀条件与未来/边界/手臂 tail loss 可在不依赖人工平滑的情况下修复长序列小臂翻转 | 尚无训练结果；当前只有模型代码、前向冒烟与 10 帧 release 结构诊断 | [根修复记录](records/2026-09-02-root-motion-continuity-repair.md) | 待核验 | 必须完成 canonical sync-v2 的 5-epoch 纯输出准入和正式训练；E-014 不能作为该主张的模型证据 |
| C-013 | 当前E14候选的眉毛生成历史与训练时小白噪声历史条件存在结构化落差；逐点三阶差分误差不全等于绝对高频过强 | 12条已见train片的20帧历史中，均值/去均值形状误差为训练白噪声相应尺度的`254.12×/22.46×`；另选四片的入口/内部绝对三阶变化为GT的`1.506/1.112×`，仅`1/4`片两段均超`1.2×` | [历史条件审计](records/2026-09-26-v5-brow-prefix-train-gap.md)；[绝对高频与匹配误差分离](records/2026-09-26-v5-brow-phase-independent-jitter.md) | 可入正文（仅限开发诊断） | 已见train片、片内窗口重叠；只能说明本候选存在条件失配与片段异质性，不能单独认定根因、自然度或Flow Matching原理缺陷 |
| C-014 | 固定非线性眉毛历史sidecar在隔离片段检查中未通过输入门槛，表现出明显跨片迁移失败 | 32条拟合片位置MSE`0.04331→0.00331`；8条检查片`0.03282→0.03792`，匹配三阶差分误差`0.08809→0.12728`，七项门槛仅动态合并幅度一项通过 | [冻结输入筛查](records/2026-09-26-v5-brow-dynamic-input-screen.md)；[拟合—检查落差审计](records/2026-09-26-v5-brow-fit-check-gap.md) | 可入正文（仅限开发负结果） | 隔离只针对sidecar拟合，原FM已用全部train片；候选未进入FM闭环，不能解释成最终模型质量、唯一过拟合原因或所有可见状态方法失败 |
| C-015 | 流匹配条件路径沿生成时间平直不保证动画帧时间平滑 | $x_{0,k}=(-1)^k a$ 的三阶帧差分绝对值为$8|a|$，而$x_\tau=(1-\tau)x_0+\tau z$仍沿$\tau$线性 | [数学边界与源码核对](records/2026-09-26-flow-time-motion-time-boundary.md) | 可入正文（理论边界） | 反例只否定“流路径直线自动减抖”的推论；不证明本模型一定生成交替动作，更不否定Flow Matching分布建模原理 |
| C-016 | 当前架构在降低难度的两条已见短片上可学到接近GT的手臂动态 | 16重叠train窗、首窗GT20锚点、低LR后6128和6640两预定终点的8个已见案例全过线；6640自身历史手臂jerk`1.049×GT`、幅度`0.998×GT`；旧留出仍`0/4` | [可记忆性基准](records/2026-09-25-v5-memorization-benchmark.md)；[第二终点核验](records/2026-09-25-v5-low-lr-second-endpoint.md) | 可入正文（仅限局部能力） | 两个片段、一个初始化、首窗GT前缀、不同于正式训练的batch/覆盖；不能推出冷启动、充分收敛、自然度或跨片泛化 |
| C-017 | 正式训练条件下续训可降低已知链手臂jerk，但不能据此选定全面质量更好的模型 | 同E4/Adam起点、全train 5轮使自身历史手臂jerk`2.840→1.414×GT`，幅度`0.855→0.806×GT`；E9后低LR相对同预算原LR为jerk`1.406/1.691`，全脸RMSE`0.13028/0.11715`，五片手臂两项均好而全脸均差 | [全数据同起点配对](records/2026-09-25-v5-full-cache-lr-transfer.md)；[E9后LR配对](records/2026-09-25-v5-late-lr-intervention.md)；[逐片复核](records/2026-09-26-v5-training-candidate-pareto-audit.md)；[片段/说话人来源](records/2026-09-26-v5-known5-source-provenance.md) | 可入正文（仅限已知开发链） | 五条预选链仅覆盖四位说话人且反复使用；不同对照阶段须分开，不能据jerk单项晋升模型或推论正式泛化/自然度 |
| C-018 | E9到E14降LR的jerk变化伴随物理速度频谱再分配，但高频残差仍在 | 五链手臂绝对高频RMS，GT/E9/E14原LR/E14降LR=`1.008/1.498/1.715/1.438°/帧`；降LR相对原LR 5/5片更低，相对E9仅3/5片更低；降LR总速度反比E9上升 | [物理频谱逐链审计](records/2026-09-26-v5-late-lr-physical-spectrum.md)；[片段/说话人来源](records/2026-09-26-v5-known5-source-provenance.md) | 可入正文（仅限后验开发诊断） | 频谱含接缝，五链仅四位说话人且重复使用；相对E9的3/5仅2/4说话人，不能证明高频根治、独立泛化、感知自然度或单一因果机制 |
| C-019 | 已知开发链的物理三阶变化残差集中于接缝但也存在于提交段内 | E14降LR每链197个三阶位置中接缝57、段内140；接缝占相对GT超额平方jerk`63.0%`，接缝/段内RMS分别为GT`2.026/1.406×`；五片两处均超GT | [支持集及能量算术拆分](records/2026-09-26-v5-late-lr-jerk-support.md)；[片段/说话人来源](records/2026-09-26-v5-known5-source-provenance.md) | 可入正文（仅限后验开发诊断） | 不是频谱高频的因果归属或感知质量；五链仅四位说话人且重复使用，不能据小幅E9→降LR改善晋升模型或只修接缝 |
| C-020 | 固定的历史导数五次连续目标可降两类手臂jerk，却不满足联合姿态、幅度和表情门槛 | 四fit源片合并接缝/段内jerk为GT`1.21/1.07×`；全关节姿态`27.85°`、手指`25.62°`、手臂幅度`2.19×GT`、全脸RMSE`0.242`；一二阶历史差分提交区修正RMS全关节`23.05°`、表情`0.2262`，超过末帧位置项`15.42°/0.0927` | [冻结目标与fit结果](records/2026-09-26-v5-continuity-target-fit-screen.md)；[代数拆分](records/2026-09-26-v5-continuity-target-derivative-gain.md)；[综合原理边界](records/2026-09-26-v5-jitter-causal-boundary-synthesis.md) | 可入正文（仅限离线负结果） | 原FM已训练过这四段train片，12个后续窗重叠；目标使用GT构造且未进入模型训练，不能推断跨片泛化、其他连续目标不可能或FM原理错误；四check未开 |
| C-021 | 同一模型换成真实历史可降低已见链的姿态与脸部误差，但不能稳定降低段内jerk，也不支持手臂差距单调累积 | E9/E14原LR/E14降LR三终点，自身历史相对真实历史的手臂姿态、手指与全脸误差各5/5片更大；手臂段内jerk全局差分别为`−0.161/+0.137/+0.052×GT`。第二窗手臂差距三终点均5/5片为正，后段差距大于早段仅2/5、1/5、1/5；首窗已约29–31°手臂误差 | [归档配对交互审计](records/2026-09-26-v5-history-mode-interaction.md)；[逐窗差距审计](records/2026-09-26-v5-history-gap-timeline.md) | 可入正文（仅限已见开发诊断） | 真实历史是不可部署神谕；五片仅四说话人、一种随机流且反复使用。脸部时间趋势异质；jerk可与速度和幅度同降，早晚阶段不是反馈因果份额，不能认定历史失配为唯一根因或FM原理问题 |
| C-022 | 当前无历史首窗入口没有明显掩码分支错位；其质量问题随源片动态与随机源明显变化 | E-095五份核心源码哈希一致，合成全假掩码条件与零场采样路径一致；E-107四条已见train片×五固定种子首窗手臂姿态范围分别`30.5–61.0/28.4–39.0/23.9–44.6/25.3–40.2°`。安静片6100生成jerk`2.89–4.26`对GT`0.27`，活跃片14100生成`2.79–7.15`对GT`10.77`且速度仅GT`0.33–0.46×` | [首窗契约与五种子复核](records/2026-09-26-v5-first-window-contract-and-seed.md) | 可入正文（仅限源码契约与开发诊断） | 合成场不证明真实网络已学好；四片已见train片、一个低LR终点、五固定种子，无独立确认或自然度；不能按GT挑种子、把首窗问题全归于优化或FM原理 |
| C-023 | 当前E14降LR模型在四条已见train链的同一GT时间窗中，安静段相对过动、活跃段相对少动 | 每片各20重叠窗按GT手臂速度选最低/最高各5窗；四片安静组生成/GT速度及窗内幅度都`>1`、活跃组都`<1`；等窗合并速度`1.615/0.456×`、幅度`1.796/0.509×`，jerk`2.033/0.591×`但活跃逐片仅3/4低于GT | [动作强度分层审计](records/2026-09-26-v5-motion-activity-calibration.md) | 可入正文（仅限已见开发诊断） | GT动作非音频唯一正确解；四已见train片/一随机流/重叠窗不能推到自然度或人口规律。分层用不可见GT，仅用于诊断，不能认定音频信息不足或FM原理错误 |

## 新主张登记模板

| ID | 论文主张 | 当前数字/表述 | 证据位置 | 状态 | 风险与下一步 |
|---|---|---|---|---|---|
| C-XXX |  |  |  | 待核验 |  |
