# C-010：最小更新单次启动、MINSTEP 监督与完成交接准备

2026-11-07，承接 [独立训练角色与双微批主体](2026-11-07-c010-minimum-update-role-cpu-preparation.md)。本轮完成默认关闭的独立一次性 owner／child、bootstrap／注册、MINSTEP 阶段监督及更新完成核验；**9 组新增 CPU 合成检查通过，没有启动真实研究 worker、导入 Torch、查询 GPU、执行 VJP 或更新。** 原7组角色检查及 v5 零更新验收均未重跑。

## 新接线的实际内容

新增 `c010_antithetic_minimum_update_once_v1.py`，只接受新的 `ONE_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE` 上下文：总8根前向／8整网VJP／2更新，生成／质量评分0；当前持续执行指示、训练条件、原准备 plan、已通过的 v5 回读与新角色 CPU 结果均须绑定。定义只允许在原50份来源上增加本启动桥及对应读取路径，不允许改预算或借用旧 probe 合同。

Owner 从进入函数时固定总时钟；只创建一个新 root／claim。**通过来源与范围核验后，预检失败也消耗这个身份**：落盘 STOP、0 worker、0更新，不可原样重试。实际 GPU／主存／磁盘预检仍保留10／16／8 GiB门槛，GPU查询最多10秒，准备阶段在120秒内；本轮所有相关执行均被CPU mock替代，没有真实 GPU 查询。

I 完成且登记身份全部退出后才接 AT，每组使用新的 nonce、根目录、实际PID／创建时间，grant 使用新 schema 和 `ONE_ORIGINAL_ADAM_UPDATE` scope。注册函数仅改变原已验收函数的两处 grant 常量，bytecode 及其余身份、祖先、配额和截止逻辑不变，不重新发行旧零更新权限。

监督仅将原阶段准入 tuple 映射为 `MINSTEP_I／MINSTEP_AT`，AST 掩蔽核验要求其它逻辑一致。沿用真实进程身份、整树 RSS、共享输出上限、单调遥测、原 CUDA 上限、60秒新鲜度、阶段／总截止和创建时间匹配的定向清理。没有新增自动恢复／重试或扩大资源。

Child 先绑定当前 bootstrap／来源／指示，再登记并等待当前 grant。随后安装独立 MinimumUpdateServices，通过已准备的双微批主体执行；继承 v5 经验，在解释器分派前及 Popen 环境显式设置进程级 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，不修改系统环境或关闭确定性要求。

## 完成核验与失败计数

每组只接受精确原生回执：2完整微批、4 root／4 VJP尝试及完成、1 clip／1 step尝试及完成、无 possible_partial_step；API 构造1、grad4、clip1、Adam1、save1、failed=false。

还须匹配实际登记worker、family／arm、原Adam1510锚点及更新后的1511；model、Adam和**仅参数**三类哈希均改变，两处BN各增2；快照只能是当前组拥有的精确文件，必须标注干净更新边界、未完成epoch、无自动恢复；生成／评分0。两组完成后还要检查共同恢复锚点完全一致。

如果 step 抛错，owner 保留 `known_completed_updates` 与 `possible_partial_step`，`actual_updates_certified=null`，不把native completed_steps=0解释为参数未变。没有native回执时也保留null，不制造零更新证书；预检没有启动worker时则可明确记录0更新。所有 STOP 保持，不能因清理完成而升级为PASS。

## 本轮新增 CPU 证据的边界

首次6组检查覆盖：当前定义／旧scope／未激活／扩限拒绝，两处grant常量投影保持，精确合成完成回执，6种完成回执替换拒绝，MINSTEP合成交接，以及旧阶段不能进入新监督。

随后只强化 owner 的预检身份消费，并定向验证该分支：模拟预检拒绝时写 STOP／claim，第二次调用因身份已消费拒绝，Popen实际调用0。原6组不受此分支改动影响，没有重跑。

再用2组全mock owner路由覆盖：成功时先I后AT、不同nonce／root、同一原总时钟、共同父点与两次合成完成更新；模拟首组可能部分step失败时只接I、不启动AT，实际更新认证为null。Popen、登记、进程控制、GPU及主存探针均为替身。CPU fixture中的“REAL_BRANCH_HOOKS”字段、PASS标签或计数是**明确的合成packet内容，不是实际模型、VJP或训练证据**；这些文件位于独立CPU fixture子目录，不是拟真实运行root。

共9组新增检查；旧7组角色控制、旧零更新／噪声／接口套件未重跑。51份候选来源冻结，原50份全部保持。新旧运行根、v1–v4 STOP、v5 PASS、旧质量评分均不改写。

## 当前状态与下一步

状态 `PREPARED_BOUND_SINGLE_MINIMUM_TRAINING_NOT_ACTIVATED`：定义、单次scope和来源已具备激活准备，当前上下文 `user_instruction=null`、`standing_user_instruction=null`、`activation_created=false`，真实运行root不存在，未发放训练grant或创建真实claim。

固定合同仍为I／AT各独立E9／Adam1510恢复，epoch10前两个batch128微批各双分支、原FP32／完整九项／LR2e−5／clip0.5及第一分支BN／RNG提交，各一次Adam；总8／8／2、两份部分epoch诊断快照、生成／评分0。总1200秒，RSS16 GiB／CUDA10与11 GiB／输出8 GiB／单文件3 GiB／60秒遥测保持。

下一轮仅核对准备工件与当前条件、以新的当前身份执行**这一单次有界最小训练验收**，不再追加相同准备或重跑本轮9项。用户已允许依证据追加有界训练，当前更新通路验收是必要缺口；不要求反复发送“继续”。实际执行仍须新鲜源绑定、可用资源与独立训练角色，失败停止且保留可能部分更新。

当前仍没有真实clip／Adam／更新保存的完成证据，不能宣称训练准入已实测通过，更不能推出动作改善或AT质量有效。各755步及完整风险／生成／质量的大对照仍未准入，不从本次准备自动扩大。

证据：[6组新增接线CPU结果](../../logs/c010_antithetic_minimum_update_bridge_CPU_20261107_v1/result_v1.json) · [预检失败身份消费定向验证](../../logs/c010_antithetic_minimum_update_bridge_CPU_20261107_v1/preflight_delta_v1.json) · [两组mock owner路由](../../logs/c010_antithetic_minimum_update_bridge_CPU_20261107_v1/owner_routing_v1.json) · [单次启动计划](../../logs/c010_antithetic_minimum_update_bridge_CPU_20261107_v1/bridge_plan_v1.json) · [未激活上下文](../../logs/c010_antithetic_minimum_update_bridge_CPU_20261107_v1/context_NOT_ACTIVATED_v1.json) · [原50来源保全](../../logs/c010_antithetic_minimum_update_bridge_CPU_20261107_v1/preserved_bindings_v1.json)
