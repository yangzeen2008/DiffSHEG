# 有符号幅度读回：传输前STOP，原生产包结构的独立接续已就绪

2026-11-09。按[完整设计](2026-11-09-c010-current-four-corner-signed-support-design-review.md)完成实现和受影响检查后，v1入口真实执行一次，在首次源码预检读取`utils/__init__.py`时FileNotFoundError停止。**研究角色、动作/GT数组读取、原物理函数、模型/VJP/优化器/更新、完整producer及Q均未启动；没有新过幅/欠幅结果。** v1的claim/STOP、148项原来源与原授权永久保留，不再执行v1入口或复用其本地root。

当前唯一后续为**READY_REMOTE_CURRENT_SIGNED_SUPPORT_NAMESPACE_CONTINUATION_V2**。完整v2已准备并准入，本失败轮没有再次激活研究；下一轮直接执行新入口，不需要人工口令：

    .venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Run-Current-Four-Corner-Signed-Support-v2.py

若已有v2会话，只续接，不重复入口。v2本地准备根为`logs/c010_current_four_corner_signed_support_CPU_20261109_v2`，预定正式根为`logs/c010_current_four_corner_signed_support_real_LAN_20261109_once_v2`，工作根为`.lan-runtime/current_four_corner_signed_support_v2`。本轮未传输/创建这些远端根，不将尚未查询的远端预存状态说成已证明为空；入口会拒绝已有根/来源，防止重复启动。

## 直接原因、实际边界及修复

[v1直接回读](../../logs/c010_current_four_corner_signed_support_CPU_20261109_v1/preparation_direct_namespace_readback.json)通过原固定主机身份的只读SFTP逐个lstat确认：远端utils/datasets目录存在，两个`__init__.py`都不存在。v1远端准备/工作/研究root及新worker源也均不存在。失败语句在任何远端mkdir、文件写入或exec_command之前；本次没有远端研究PID，不能虚构神经worker native、RNG或物理行计数。

原成功生产闭包145源本来就没有绑定这两个初始化文件，指标依赖的叶子/包路由已经在此前真实物理producer中工作。v1额外把本机存在的初始化文件加入绑定并强制远端存在，造成不必要的兼容要求。这不是缺失原物理数学源，也不是原质量门的负结果；不复制这些文件改变远端包结构，不重装依赖。

v2只移除两项不存在文件的声明及预检，增加一个路径适配器，来源由v1的148变为147。原worker的物理循环、IO策略、完整30新/10携入样本、560行携入字节、七个原数学源、H_P_DEFICIT_ONLY和原质量/资源/阶段合同保持。适配器仅指向独立v2准备/输出根并记录新的进入时钟，不修改_physical、_amplitude、_rotation_log、原容差或任何研究默认值。v1原源码字节与入口不改。

完整修复见[continuation_control_result.json](../../logs/c010_current_four_corner_signed_support_CPU_20261109_v2/continuation_control_result.json)与[plan.json](../../logs/c010_current_four_corner_signed_support_CPU_20261109_v2/plan.json)。新控制器只传两个小worker源、plan、授权、560行携入JSON和launch脚本；不传原大输入/权重，不运行旧Run/prepare/verify或旧suite/smoke。两份worker是新主体原实现与仅路径适配器，不是两次研究。

## 已通过检查的实际范围

v1一次stdlib actor真实通过18项新增控制：600块内/3000跨块帧对及自身对、边界与归约索引、40槽/30新且拒绝D00数组、1680新/560携入元数据、实际单次写入和拒绝覆盖、旧数组/权重/未知输出/旧输入写入及目录变更拒绝。假输入只是不透明字节，不是动作数组；没有Torch/NumPy、GT、原指标或Q。actor33804/1794168613.5554228原生0并按创建身份退出，不能当物理结果或整体runtime通过。

v2只核对受影响的来源删减、路径、携入SHA、40例/数学/假说/预算不变，以及改写控制器可编译和旧路径不残留；直接复用这18项未受影响证据，不重跑。两次实际PS均只解析，各原生0/错误0，没有执行PS研究脚本。v1失败controller38788/1794168631.85004原生退出1并独立按创建身份确认退出；只读SFTP探查没有启动远端actor，不制造额外PID退出链。

这些控制解决执行阻挡，不是质量研究里程碑。1680新原幅度、2240完整行、300个新直接帧对组控制和320个例×组支持划分仍未测量；五来源过幅/欠幅解释仍UNKNOWN。v2全部准入见[admission_receipt.json](../../logs/c010_current_four_corner_signed_support_CPU_20261109_v2/admission_receipt.json)。

## 同一单位的剩余预算与执行约束

v1已发行该独立物理单元180秒，但尚未进入研究阶段，因此**原研究180秒未消费，v2新研究授额0秒**。这只是同一未启动单元经确定条件改变后的独立接续，不是重新授予180秒，更不借此前2700/3小时余额。SETUP10/CPU_PHYSICAL120/最终读回退出标量分析50仍保持，总截止夹取；actor自身140秒上限更紧地约束setup/physical/actor-final。

原准备/传输另有180秒。失败工具wall=1.1266952秒、直接SFTP探查工具wall=1.1401235秒；失败控制器内部精确准备时长没有发布，UNKNOWN保留。两项分别保守扣2秒，共4秒，v2仅剩176秒准备/传输，不把未知值补成0。原float与扣账见v2 plan.continuation_accounting；初始180与失败来源不覆盖。

只在授权192.168.50.158/Administrator研究，固定ED25519核对、CPU树RSS2GiB、可用RAM4GiB、磁盘16GiB、CUDA不初始化、新标量4MiB/单JSON1MiB、旧当前新family合计32GiB和更严子限均保持。只读30个当前bundle及必要当前JSON，D00只用560行已认证原测标量，不重读旧数组。最终必须核对精确原1680绝对误差、直接分组恒等式、真实CPU RNG/grad flag及CUDA状态、输入输出SHA和本次所有创建身份自然退出；读回/观察/标量分析也计入同180秒。

若新的真实研究再技术失败，先当前直接日志，保留STOP/部分物理计数/未知及实际耗时，不在同失败轮再启动。若冻结欠幅解释被反例否定，保留完整U/O/方向/支持，不改门或自动加测。原六组REGRESSION_STOP、17340成本/30核心、自然度NOT_MEASURED、协调NOT_ESTABLISHED、过去host UNKNOWN与当前32MiB清理限制均保持，不用成功CPU读回修补旧neural生命周期。

## 本轮减少的不确定性与唯一下一步

完整无模型实现已经可执行，阻挡来自新入口对不存在初始化文件的额外要求，非数据、物理公式或科学质量失败；该要求已被精确去除，受影响来源/路径控制和实际PS解析已完成。**本轮没有减少动作幅度方向的不确定性。** 唯一下一步是在后续轮启动上述v2一次接续，完成全部物理读回与同预算收束，不再做准备版本或重复已过检查，不询问开始/继续。
