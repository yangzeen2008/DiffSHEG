# 原生入口接线与当前CPU准入负结果

日期：2026-10-12；实验：E-236；决策：D-190；记录：R-2026-10-12-079。

本轮补齐九个当前角色、绑定协议的私有入口令牌和关闭后的保护回执门；唯一当前CPU验证未通过。完整54项为46通过、8错误，独立IO12项为7通过、5错误，两组均0断言失败/跳过。主组43.963秒、IO组16.208秒，运行主体及最后回读观察60.8330981秒。原始[主日志](../../logs/e236_native_entry_wiring_cpu_20261012/controls_stderr_v1.txt)、[IO日志](../../logs/e236_native_entry_wiring_cpu_20261012/producer_io_stderr_v1.txt)、[实际结果](../../logs/e236_native_entry_wiring_cpu_20261012/actual_outcome_v1.json)保持FAILED_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY。没有重跑、拼接通过项或改写冻结源码。

## 已完成的接线

17个新源包括bootstrap/parent/worker/admission/monitor/target/outer v18、backend19、loader20、activation gate1、compiler8、reader6、producer4、STOP4、main checks3、IO checks4及CPUdriver1。原owned/custody/guard等无关组件保持。STOP4仅迁移源码身份与预留目录，原停止算法和预算不变。

角色入口改为消费精确注册的私有令牌，角色、协议、完整源码身份、发行PID和原owner期限绑定；CPU fixture令牌不能进入真实入口，旧ACT=true或回执字典不能代替许可。运行消费与终态归档消费分开，过期后的归档权限不能续期或启动模型。未来显式授权的模型初始化范围仅允许三项协议字段覆盖，不修改源码bool，不授采样、训练或完整梯度权限；实际发行正例尚未执行。

worker与parent的关闭验收检查forward零尝试、完整恢复、无冲突/错误及平台探针恢复；两个已知Torch原生别名不宣称受控Python入口保护可覆盖。失败保存首因与部分回执，查询关闭、所属资源清理和终态归档保持可达。当前54项中的终态分类是1个脚本元数据正例和11个负例，只有两个unsupported条目取自已保存E235原件并核对SHA，不是本轮Torch或保护器执行证据。

## 两个实际错误与未到达区间

主组8个错误均首先落在当前bootstrap18的_check读取sys.modules：移植当前函数的历史脚本叶环境仍使用缺少modules的SimpleNamespace。current_guard没有同步新activation gate环境，八项的预定STOP、采样/预算及异常保留分支未到达。这是测试夹具依赖迁移遗漏，不能通过删掉生产入口验权修复，也不能把46通过记为完整当前proof。

IO组5个错误均首先落在reader6的_current_baseline_join：它仍要求旧E229的960份历史文件，返回字段也固定960；当前绑定原件是H1126。这是生产读取器的当前保全范围迁移遗漏，不能伪造H960或只把常数改成新常数。完整原件绑定、唯一排序、文件声明与五字段身份、正式正文和前一已归档范围的关系都必须继续检查。

IO的builder正例、政策保持及三个stage案例未到达预期结果。两组FAIL使driver在真实producer.stage_protocol之前拒绝；实际stage消费标记、staged协议和摘要均未生成，四个真实reader正例尚未执行。脚本化stage调用不等于默认IO的实际暂存。CLI进程退出0表示负结果已保存，不能解读为准入通过。

## 证据范围与保全

54项分类为contract10、raw8、cap8、guard10、cleanup8、entry6、activation4。cap/entry/activation负例直接调用当前canonical入口或私有类型；guard使用当前AST算法配历史脚本叶环境，cleanup使用当前控制流配模拟资源/时钟/ledger，均无新物理回收证据。contract/raw正例检验纯元数据和模拟named日志；IO12为capture6、builder3、stage3，使用注入provider或publication mock，不是硬件现场查询。旧50项、E235的14项及历史组件17项均不计当前次数。

准备阶段另一次真实默认输入捕获保存REAL_DEFAULT_IO：回读8份运行时文件、stdlib shell源码及NVML文件字节，不加载DLL；16份材料只观察stat，未读取checkpoint或解码数组。GPU目标只保留政策声明，没有新查询或硬件就绪结论。[准备原件](../../logs/e236_native_entry_wiring_cpu_20261012/prelaunch_inputs_v1.json)和[独立源码复核](../../logs/e236_native_entry_wiring_cpu_20261012/source_peer_review_v1.json)保存。

冻结源码79份/1,926,972字节；compiler的静态合同为其中75份，二者不是完整OS/DLL依赖闭包。H1126/49,196,805字节包含前轮E235 closed15、三份新源及不可变R078；运行前后源码与历史raw/SHA/五字段身份保持。两个预留native目录均缺失；Torch导入、原生进程/Job创建、GPU查询、模型调用、更新、权重内容读取和sealed输出读取均0。

原owner900/diagnostic240/outer270/cleanup2秒、source128/单项1MiB/总16MiB、output32MiB加1MiB保留不变；实际native角色上限仍3。CPU180秒是同步边界观察，不是OS硬超时。准备窗口从输入捕获到材料回执保存；前置纯源码准入及最后协议保存不计入该预检窗口；运行窗口包括两组控制与最终回读。

原件绑定：protocol52,403字节/SHA4175b1cf38b82c540877a685a1df8764441b2371d77fdc7812bedd56c9480221；actual25,658字节/SHA7191526dacf39f2d90fe5374e5f43d43bede279e143062f213d1b80f712b9852；主receipt45,326字节/SHAd2084b069bc0f835e3abe16b7203c9f72a2f8827c5e849a94d383d5c0d760152；IO receipt5,762字节/SHAa92c6d671850885c82e5bb5020b6175fb55cc766e3af34397396caee83fbdf52。[独立实际复核](../../logs/e236_native_entry_wiring_cpu_20261012/actual_independent_review_v1.json)保留同一负状态；归档审查通过不升级执行结论。

## 论文关系与下一步

本轮为同权重、同音频25/50步成本比较补执行入口，实际验证发现两处迁移错误并阻止无完整CPU proof的启动。它提供执行可信性与故障定位证据，没有新增动作/表情质量、加速比或梯度等价结果。正式正文仍88,504字节/SHA35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。

下一步在独立新源码和新协议补齐脚本fixture的验权叶依赖，保留生产真实gate；reader改为依据当前绑定保全协议和前轮归档关系验证范围。完整重验54与IO12，不拼接本轮46/7通过；两组通过后才实际暂存并核四reader，再在原预算内零forward初始化真实模型。完整50步reference、25/50 GPU成本和两组完整梯度仍待。

工作台update/status/check --strict各一次；包装器在后续错误前已通过退出码0/0/1、三份stderr为空、27开放/216完成、正文标记0、断链0及strict列缺致谢/27开放任务的断言。生成总览显示298份Markdown。随后根代理包装器的首条替换正则写成双反斜杠，n==1断言失败；已退出进程内捕获的三份原stdout/stderr尚未持久化，现不可用，不能当作独立原件核验，也不重建或重跑三命令。错误输出、执行包装器源码及上述parent-observed断言边界保存于[工作台回执](../../logs/e236_native_entry_wiring_cpu_20261012/workbench_check_v1.json)。根代理随后仅按字节离线校正总览首条并绑定八份当前文档；生成器与实验源码保持，E236负状态不变。
