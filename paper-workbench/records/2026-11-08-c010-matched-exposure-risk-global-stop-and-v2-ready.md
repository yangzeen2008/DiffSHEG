# 同目标曝光剩余评价：真实copy全局缺失STOP与v2就绪

本轮已按既有授权实际执行一次`Continue-Matched-Exposure-Risk-Metrics-v1.py`，session58746；没有重训或重新采样。控制器33760/1794128254.2392135，当前评价worker283148/1794128258.3930016。原生退出1，本轮没有第二次神经研究启动。唯一下一步改为独立v2剩余评价，不再运行v1入口或轮询已退出session。

## 实际结果及直接原因

当前正式根`logs/c010_matched_exposure_remaining_evaluation_real_LAN_20261108_once_v1`已完成原字节复用all30，比较计数携入24000，新增生成0。原十份E9指标全部经过真实IO导入；停止后又逐大小/SHA核对十份JSON与认证E9输入完全一致。因此前一个worker的E9写角色故障已在真实路径解除，不能再把它列为当前阻塞。

直接worker日志是`NameError: name 'copy' is not defined`，位于动态编译的原风险`run`里新增的`states=[copy.deepcopy(...)]`。新状态初始化表达式引用`copy`，但该方法编译命名空间来自原风险模块，未携带新表达式的模块绑定。此前只编译函数体的控制不会发现这个运行时名称错误。它不是风险或质量门负结果。

此时风险phase已进入，原E9的标量行正在不透明携入；目录留下14个carried E9风险分片。尚未到`compile_original_helpers`、`_input_data`或`_models`，没有新的风险前向或20个候选物理指标producer。这里的0是直接控制流推导；原生risk终态计数仍null/缺失，不能改写成认证0。当前十份导入指标和风险分片是旧E9证据，不是新增质量测量。生成GT0只描述生成阶段，all30后评分资料合法开放，不能扩写为整个评价无标签读取。

历史两臂各30更新、合计240训练前向/VJP、60认证更新和四窗剂量、固定update0030端点保持，`possible_partial_step=false`。本次评价额外更新0；固定新风险512、20个producer及原JSON消费者仍未完成。失败评价worker没有成功终态host RNG/flags见证，UNKNOWN保留；之前生成失败worker及更早neural的UNKNOWN也保持。新角色将来的恢复成功不得回填这些历史未知。

## 退出、SHA与预算

新owner实际耗时**29.063000000081956**秒；累计研究**1646.688000000082**，累计评价**1381.798000000068**。owner末尾E9及两个固定update0030端点完整文件SHA均与前次相同，无final_readback_error；不再重复读取旧十个权重。

一次只读创建身份探针独立核对六个远端身份：owner、venv launcher、PowerShell wrapper及本次stage三个身份全部退出；本地controller也退出。探针保守扣1秒。随后直接日志/十指标SHA读回保守扣1秒，故最终累计研究**1648.688000000082/7200**，余**5551.311999999918**；累计评价**1383.798000000068/4200**，余**2816.201999999932**。原float与原回执保持。

SETUP和只复制的GENERATE_ALL30阶段均保守再扣整个本次owner耗时及两次探针，分别余**65.79429408255965**和**751.311999999918**秒；原risk600/score900及其它阶段继续由累计总截止夹取。材料/传输实际增至**627.0251792116647/900**，新小文件转传继续累计，不重授900、7200或4200。所有已声明旧/新family/partial合计32GiB，原RSS16GiB、CUDA allocated10/reserved11GiB及更严评价子限不改。

## 精确修复与验证边界

原104份研究源、所有claim/STOP及部分输出不修改。新增`c010_matched_exposure_remaining_risk_scope_v2.py`只向完整原`Adapter.run`补入`copy`模块；要求原未绑定LOAD_GLOBAL集合恰为`{'copy'}`，新集合为空，完整函数code对象不变、其余全局对象身份不变。整个评价方法只替换风险工厂全局引用，原风险、物理指标、五核心及全部2890成本数学保持。另一新源提供新owner/root及累计停止证明绑定，复用既有CPU角色与全部IO保护。总绑定106=原104+2。

定向无模型控制保留两份fixture STOP：第一份已通过2项完整code/global检查并真实复现原NameError，但fixture误用Python3.9不存在的`NameError.name`导致STOP；第二份只接未运行部分，已通过3项，包括补绑定后原prefix携入相同状态及深拷贝独立性，随后因比较两次动态生成函数的自绑定对象身份而STOP。该断言混淆了重新编译产生的namespace自引用，不是运算变化。最终仅验证剩余3项：对同一个原函数对象比较工厂替换、v2 owner/child/CPU路径绑定、无Torch/NumPy或新研究根，原生0。前面已通过检查没有重跑，原prefix复现没有重放；8项覆盖及各raw STOP/PASS、创建身份退出分别保存，不声称最初两份完整PASS。

新STOP来源/递减余额元数据门通过，额外赠还1秒的反例被拒绝；PowerShell只解析、原生0及创建身份退出。原IO11项、累计时钟14项及此前39项均复用，不重跑。以上均是假数据/代码与权限证据，不是动作质量、根因份额或runtime admission。

## 唯一下一步

冻结接续交付在`logs/c010_matched_exposure_remaining_evaluation_CPU_20261108_v2/`，含definition/start_AUTHORIZED/admission/preparation、聚合的all30原始来源证明、最新STOP证明和退出证明。新正式根为`logs/c010_matched_exposure_remaining_evaluation_real_LAN_20261108_once_v2`，新远端根及launcher claim尚未创建。

下一独立研究轮直接执行`.venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Continue-Matched-Exposure-Risk-Metrics-v2.py`一次；已有新claim/session时只续接。只传两份新源、五份小控制JSON及launch脚本，不重装、不重传大输入、不重训、不生成。仍复用原当前all30，经新逐SHA门后完成新增512风险前向、20个原物理producer及一次原JSON；携入E9风险256/3712行与十指标，完整比较24768前向/11136行/30指标、六个预注册signed own-minus-other幅度/姿态对比不变。

终态保留全部收益与退化，并核对新角色实际RNG/flags、21 CPU自然退出、E9/两个固定端点全SHA及所有新创建身份退出。NO_GO按科学负结果报告，不调阈值、自动加训或推广默认推理。自然度NOT_MEASURED、协调NOT_ESTABLISHED、主要根因未唯一识别。此轮减少的是风险执行故障的不确定性，尚未产生新的候选动作质量结论。

证据位于v1本机目录的`remote_owner_result.json`、`stop_direct_readback.json`、`independent_final_exit_readback.json`及`stop_direct/`；v2目录的三份`risk_global_*control_result.json`、对应actor raw输出/退出、`v2_metadata_control_result.json`、`PS_parse_result.json`和`preparation.json`。既有I/AT完整负结果与讨论v5保持。
