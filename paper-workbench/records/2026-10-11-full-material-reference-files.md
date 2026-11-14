# 完整采样材料字节闭包与私有参考文件接线

记录：R-2026-10-11-030；实验：E-188；决策：D-141。承接[E187原CPU STOP与包装器失败](2026-10-11-direct-runtime-cpu-stop.md)，本轮完成固定16件真实材料的两次原始字节/原inode复验，以及私有合成reference独占文件发布、独立重载与timing入口关联。**两组35、39项、合计74项新CPU控制通过，80份冻结来源前后不变；真实完整reference/timing、GPU与模型调用均0。** 私有数组的解码只验证文件接线与调度，未解码真实输入bank、checkpoint或sealed holdout。

## 真实材料的当前原始字节事实

[冻结可信材料表](../../logs/e188_full_material_reference_files_20261011/trusted_material_profile_v1.json)固定config、checkpoint、bank、data card、9份model/source、legacy protocol及E176 protocol/final receipt，共16件。真实profile必须逐项等于独立固定白名单；私有fixture只能保留同角色与原路径并更换小字节，不能取得真实authority。

[唯一原始材料capture/recheck回执](../../logs/e188_full_material_reference_files_20261011/raw_material_receipt_v2.json)记录每次流式读取1894986768B，checkpoint为**1878148394B**，SHA256 `7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9`。两次均以最多1MiB分块核对原路径lstat/打开fstat、device/inode、大小、mtime/ctime及SHA，全16件原身份一致；capture耗时1.422000秒、recheck耗时1.406000秒。这是CPU原始字节读取成本，不能作为RK4采样成本或25步速度收益。文档发布时只复核已保存回执和原文件stat，没有第三次读取checkpoint。

**checkpoint未反序列化，完整encoder、device、eval/no-grad及physical bank数组内容未核验。** 原始checkpoint字节匹配不等于当前模型已加载，也不证明完整网络状态/BN buffers、设备软件或实际条件正确。CPU custody为模块私有注册对象，拒绝JSON/bool/callback/伪造对象、声明缺件与同字节换inode；失败复验使该token失效。`require_real_capability`始终拒绝，旧job admission入口没有改变。

## 私有合成reference文件与timing入口

[新CPU控制原回执](../../logs/e188_full_material_reference_files_20261011/cpu_controls_receipt_v2.json)与[私有reference roundtrip摘要](../../logs/e188_full_material_reference_files_20261011/private_reference_roundtrip_v2.json)记录一份完整synthetic reference：**6600夹具field calls/33窗/2链**，独占持久化final NPZ后由独立读取器重载32个输出窗/2条链，核对原文件binding、原inode及各自生成前缀。NPZ为 `logs/e188_full_material_reference_files_20261011/private_fixture_v1/reference/normalized_outputs.npz`，编码大小3342604B。不是实际模型reference，未发行真实reference文件authority。

随后私有timing为**8500夹具calls/51窗/3链**；在任何25步调用之前先完成**3400calls的完整50步identity gate**。bad replay对照在3400calls后拒绝，25步调用0，不把不一致reference推进到候选solver。完整窗/链、自己的历史、final文件重载、输出完整性及先50后25由具体摘要与独审关联；所有这些数字是模拟调度计数，不能计作真实NFE、实测GPU时间、质量或加速结果。

消费前独审发现原第39项控制期待的异常类型与既有时钟保护不一致：保护已在文件读取前抛出原`OwnedClockError`。原[协议v1](../../logs/e188_full_material_reference_files_20261011/protocol_v1.json)及[源码清单v1](../../logs/e188_full_material_reference_files_20261011/source_cluster_manifest_v1.json)保持原件，没有按其独立消费控制；新v2检查继承原39案例，只修正续期负控的异常预期并桥接完整回路的归档属性。当前74项在[协议v2](../../logs/e188_full_material_reference_files_20261011/protocol_v2.json)下各执行一次，生产模块与原v1检查源码保持不变。这是静态审阅纠正，未发生v1运行失败或原生重试。

真实材料读取没有数组解码；本轮解码范围仅为新创建的私有synthetic arrays。历史原件仅作流式SHA保护复验，没有解码旧研究数组或将其它候选输出引入研究比较；sealed holdout未纳入此次解码或比较。[独立来源与原始材料/文件审阅](../../logs/e188_full_material_reference_files_20261011/source_independent_review_v1.json)核对原冻结来源、两组CPU原日志、raw receipt、私有final NPZ/roundtrip和保护历史，独审不把CPU文件token升级为实际权威。

## 尚未接通的真实执行门

当前`full_backend_v1`和`job_support_v1`实际仍调用旧`job_admission_v1`，其real capability始终拒绝；`job_admission_v2`声明材料仍受32MiB单件/累计限制，不能收纳1.878GB checkpoint，本轮没有修改它。新独立材料模块只将raw输入读取界限与新导出界限分开，尚待具体material adapter接入。

future actual路径仍需fresh具体real capability、完整source/proof/material复验、实际native producer/STOP与原owner交接、finalseal issuing及独立真实完整50 reference文件issuer。旧E183/E184生产namespace与已消费TTL没有续期，不能用candidate JSON、CPU文件receipt或fixture bool替代这些门。本轮新真实reference/timing运行0、GPU/model调用0、原生Job/QPC API0、参数更新0，默认推理不变，不自动原生/GPU重试或开始训练。

## 预算、历史与论文主题

CPU raw材料**单pass≤2GiB+32MiB**，checkpoint单独≤2GiB，非checkpoint合计≤32MiB，各source/metadata≤1MiB、bank≤32MiB。它是输入字节读取上限，与原GPU执行预算不同；原900s owner、10000field calls、2GiB CUDA allocated、8GiB树RSS观察停止、32MiB新导出含256KiB父seal保留均未改变。300s目标freshness与900s原owner各自独立，不renew；8GiB仍非OS hard RSS限制。

这项工作为论文后续公平25/50纯模型质量与成本对照补齐材料身份和reference文件接线：确保读到指定权重/条件，独立50输出可以成为后续重复的比较基准，重放不一致时拒绝25步。**本轮未增加科学质量、自然度、效率或梯度结论。** quality NOT_EVALUATED、formal margin NOT_SET、旧VJP数值FAIL、完整梯度0/2与训练NO-GO保持；动作pose/speed/jerk/amplitude/fingers/expression/diversity仍须以后真实纯模型输出报告。

发布前5267个原保护路径、272337984B均保持，正式正文88504B、SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`不变。E187原STOP 2.0305381秒/清理0.0284771秒及wrapper AssertionError归档保持，不补成功driver回执、不重试原namespace。DASHBOARD与最终回执由root另行发布。

下一项保留原未完成范围，并接新的具体actual adapter/issuer：

> - [ ] `P1` 补fresh具体realcap、source/proof/material复验、finalseal issuing、独立真实完整50 reference文件authority，再准备新鲜有界reference任务。保留E186/E187原失败，不续E184 TTL，新wrapper v2已补JSON等价/5纯CPU控PASS但未实际native跑；不自动原生/GPU重试或扩预算，质量NOT_EVALUATED、训练NO-GO。见[D-140下一项](2026-10-11-direct-runtime-cpu-stop.md)。
