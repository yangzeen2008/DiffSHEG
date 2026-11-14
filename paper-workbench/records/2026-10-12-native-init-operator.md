# 同进程初始化执行器与代码对象验权负结果

日期：2026-10-12；实验：E-238；决策：D-192；记录：R-2026-10-12-081。准备、CPU控制及唯一实际尝试均在12日晚完成；复核与工作台归档跨至2026-10-13，保留原绑定日期和路径。

新增独立同进程执行器，保持E237的80份CPU源码和76份原生源码原件。八项生命周期CPU控制一次全部通过；唯一实际尝试在原生授权签发前，由held模块的顶层代码对象序列化一致性判据拒绝。保存[实际负结果](../../logs/e238_native_init_operator_20261012/actual_outcome_v1.json)，状态FAILED_BOUND_NATIVE_INIT_OPERATOR_PRE_RESOURCE。没有产生原生目录、真实入口令牌、Job/Popen、Torch导入、模型加载或GPU查询；初始化正例仍未完成。

## 新增执行器及范围

[执行器源码](../../assets/probe_development_sampling_native_init_operator_v1.py)和[八项检查](../../tests/regression/development_sampling_native_init_operator_v1_checks.py)作为两份新源码单独冻结，分别50,143字节/SHA60d7c377492b2c04680da91a635d09887c48d07ea1146a582f4f7b0134f4657b、19,373字节/SHAfd3ac7c33459984ebb13408064b9f67faa2c20de7b1613d042be7b74c09172ff；不并入原80/76，不宣称完整OS或DLL闭包。

执行器设计在同一个真实base Python进程中依次重核E237归档、raw加载canonical gate2、签发MODEL_INIT_ZERO_FORWARD范围、消费outer令牌、raw加载outer19并调用其原run。真实argv和__file__保持；原函数代码、globals、类和私有registry分别设原件锚点。原Native链继续拥有运行时/材料/目标/ABI检查、三角色进程上限和所属资源清理。实际本轮只到达gate2源码顶层定义加载后的代码对象核验，后续设计步骤未执行，不能按设计声称接线通过。

新执行器单独离线保存并重读原Native原件及嵌套activation_gate.protocol_binding；不调用旧outer.archive或Gate终态archive，不修补旧R057文档关系或伪造原actual顶层字段。完整Native JSON只用于临时分类，外置回执仅保存原件绑定、五字段身份、成员集合和必要摘要。原Native32MiB加1MiB保留不变；外置操作器元数据有单独同额上限，两目录预算不池化，外置元数据不属于原Native76或OS输出闭包。

## 八项CPU实测

[控制回执](../../logs/e238_native_init_operator_20261012/control_receipt_v1.json)和[原始named日志](../../logs/e238_native_init_operator_20261012/controls_stderr_v1.txt)保存8/8 fresh、retained0、0失败/错误/跳过及attempt1；唯一Ran 8 tests in 0.213s / OK。含最后源码与历史回读的观察窗口0.6074435秒，未超过180秒；该上限为同步边界观察，非OS硬超时。

控制覆盖纯默认/未知CLI、原预算和owner字段类型、回调顺序、期限算术与脚本PID、验证/签发/加载失败的首因与partial回执、run首因和capture次因、成功/失败后重放拒绝、fixture模式与终态取证失败。全部使用显式CPU合成回调；没有实际canonical raw loader、真实owner时钟、Native令牌、模型或物理资源停止正例。不能把这些8项PASS推成实际入口成功。

## 唯一实际尝试与失败边界

按原base解释器、-I -S -B和真实绝对操作器argv执行一次。原owner PID7304，nonce b10f3cf7-527f-4ffd-b64f-1a40a10d31ee，start190415484000000、diagnostic截止190655484000000、outer截止190685484000000（monotonic ns），原240/270秒未续期。run marker已消费，失败后不重试。

原始保存事实：verify_cpu_archive回调attempt1但未返回；首因ValueError / Original held top-level module code。失败发生于load_held_source的顶层code锚点，尚未调用gate2._verify_cpu_archive；publish_authorized_scope、load_outer_token、load_outer_source及run_outer均attempt0。finally capture attempt1并返回，发现原Native namespace仍缺失，raw_membership为空、native_actual_binding与native_protocol_binding均null。源模块顶层定义加载不等于发行授权或完成原CPU归档门。

实际gate/outer held_verified均false，terminal_failures与secondary_failures均空；没有partial资源回执或模型完成证据。原stdout/stderr两件均空，异常首因保存在绑定的actual JSON中。actual5,235字节/SHAa1e2de5cc09aa5a68cb36d41a9fae49eb4c3555dd79e9c4b0c3a697b9497af34。UNKNOWN_NATIVE_ACTUAL表示没有原生actual可分类，不是原生成功或资源释放证明。physical_cleanup_verified保持false；本轮未进入资源创建阶段。

## 复核、保全及下一步

独立[源码复核](../../logs/e238_native_init_operator_20261012/source_peer_review_v1.json)绑定protocol28,228字节/SHAbe9f8ef3f96aa5a2d07be48654b19590299cbabcbfdb0b56efafa496c86f5a54及新两源；源码peer43,438字节/SHAad83699841639e3144a76f887b00cbaa677478f7ed0e6628a43e99f2e9ffc40a。后续[实际复核](../../logs/e238_native_init_operator_20261012/actual_independent_review_v1.json)依据原日志和负actual，不重跑控制或入口；归档复核可以通过，执行负状态保持。

历史范围逐路径并集推导为H1206/53,800,885字节，包含前代H、CPU80、E237 closed23和不可变R080，重叠raw/身份必须完全相等。本轮prepare、controls、run前后均核raw SHA与五字段身份不变；原E23754/12 PASS、所有更早负结果和正式正文保持。正文88,504字节/SHA35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a。

单独标准库合成模块已复现：同源码compile的代码对象内容相等，执行合成模块增加常量引用后，marshal序列化可因引用标志变化而不同。另对原Gate只compile、未exec：初始两份code及22,222字节marshal相同；仅额外保留co_consts[0]模块docstring，就结构仍相等、marshal第548字节从0x61变为0xe1，差值为引用标志0x80。合成函数docstring也产生同类差异。现场actual没有保存比较双方marshal字节，故此为与拒绝判据一致的独立机制证据，第548字节不是本轮现场导出；没有第二次执行当前原生链、模型或GPU。

静态定位operator、outer19、parent19、worker19、bootstrap19共15处相关marshal取码点，其中10处为比较、5处为候选code收集。单用CodeType相等也不足，纯标准库微控显示它忽略filename、lnotab和stacksize；下一项在独立新源码/协议核全部16个code字段，按精确类型递归常量，区分True/1和正负零，同时保留canonical module、原函数/globals/private registry身份锚点。补真正held loader的CPU覆盖后再评估实际入口；不调marshal全局、不调引用计数、不伪造argv/__file__，不编辑冻结E238或在已消费目录重跑。

这一步为同E9权重、同音频的25/50步成本比较定位了实际入口故障，尚未产出GPU成本、质量提升、加速比或梯度科学结果。原owner900/diagnostic240/outer270/cleanup2秒、source128/单项1MiB/总16MiB与Native输出预算保持。quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO；完整50步reference与两组完整梯度仍待。离线归档完成只表示负结果和证据闭合。


工作台update/status/check --strict各执行一次，退出码0/0/1；三份stdout/stderr原字节、Base64、长度与SHA保存于[工作台回执](../../logs/e238_native_init_operator_20261012/workbench_check_v1.json)，stderr均空。27开放/218完成、扫描300份Markdown、正文标记0、断链0；strict仅列缺致谢与27开放任务。生成器源码保持，自动总览首条在原命令完成后按本轮负结果校正；八份最终文档raw另行绑定，后续独立文档复核不重跑CLI。
