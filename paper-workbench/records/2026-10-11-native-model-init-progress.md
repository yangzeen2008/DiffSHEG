# 原生初始化阶段观察与材料核验耗时定位

日期：2026-10-11；实验：E-201；决策：D-154；记录：R-2026-10-11-043。

本轮把当轮目录去重接入新的原生初始化执行器，并加入有界阶段日志。唯一实际尝试仍在原240秒期限失败：父端240.0332298秒，外层241.3250137秒。保存的11条阶段事件首次把主要耗时定位到两轮完整材料核验，分别115.4150559秒和115.5128290秒，合计230.9278849秒，约占240秒预算的96.22%。随后bank加载阶段入口被记录，但没有AFTER。该入口位于bank/card原始文件前置核验之前，解码callback是否进入或完成均未知。这个结果定位了初始化前的实际瓶颈，尚未取得模型初始化正例。

两个Job均清空并checked关闭；原parent和worker的held Popen/native句柄都核实退出码2并物理关闭，内层备用进程kill计数为0，外层没有独立备用kill计数。worker_done缺失，实际GPU查询、Torch导入、E9/encoder加载、bank解码是否进入或完成、实际forward计数及worker QUERY finally均为UNOBSERVED。不能把阶段回调返回、低RSS或ready文件改写为整段初始化成功。

## 新版本实现与原约束

- [bootstrap v3](../../assets/development_sampling_native_model_init_bootstrap_v3.py)、[parent v3](../../assets/development_sampling_native_model_init_parent_v3.py)和[worker v3](../../assets/development_sampling_native_model_init_worker_v3.py)保留原PID、native出生、owner QPC、Job、STOP、RSS和固定request/ready关联；新的文件元数据检查使用[当轮身份检查](../../assets/development_sampling_identity_pass_v1.py)。只在同一次调用内去重目录检查，每个文件仍执行原两次plain检查和source五项/runtime四项身份比对，不跨调用缓存，也不跳过原始内容SHA。
- [窄准入 v3](../../assets/development_sampling_model_init_admission_v3.py)、[Monitor v3](../../assets/development_sampling_actual_model_monitor_v3.py)和[源绑定后端 v3](../../assets/development_sampling_source_bound_model_init_backend_v3.py)在材料捕获、复核、后端动作及清理前后记录固定阶段。原科学initializer和初始化事实AST保持；[目标GPU v3](../../assets/development_sampling_native_gpu_target_v3.py)与[精确源码加载器 v4](../../assets/development_sampling_inference_source_loader_v4.py)仅作版本引用迁移。E9加载、encoder完整SHA、strict load、eval、requires_grad=False、grads=None、RK4/50及关闭后处理的实现约定保持。
- 阶段API仅允许22个固定名称的BEFORE/AFTER，最多44条，每条不超过2048 ASCII字节，原stderr直接写出。日志不签发权限，不改变原时钟、清理期限或首因；没有fsync承诺。AFTER记录的是该位置回调已返回，仍需原后置检查和完整终态验证。事件中的worker出生是原registry关联值，未声称每条都重新执行native出生查询。
- [驱动 v3](../../assets/probe_development_sampling_native_model_init_v3.py)仅在原进程物理退出后读取保存的stderr，复核序列、固定字段、PID/birth/nonce/Job、协议、源码manifest和原QPC域。允许保存失败时的部分阶段日志；部分日志不补成worker_done。framework_enable的返回只表示框架搜索路径设置回调返回，不能据此认定Torch已经导入。
- 原完整预算900秒、10000 calls、2GiB allocated、8GiB RSS、32MiB export保持；窄初始化仍240秒、4GiB RSS、0 field，外层270秒和首次清理入口起的共同2秒等待保持。无自动重试、预算扩展或旧TTL续期，默认推理链未修改。

## CPU控制与冻结

[协议](../../logs/e201_native_model_init_20261011/protocol_v1.json)冻结104份源码2,171,967字节，原8件运行时文件和NVML DLL身份保持。原历史保护6,833件2,231,389,634字节在控制及实际前后保持。

[六项新控制](../../tests/regression/development_sampling_model_init_progress_v1_checks.py)仅执行一次，全部PASS，失败/错误/跳过均0，内部计时0.2565449秒。它们覆盖固定有界阶段契约、伪造入口拒绝、动作返回与后置检查顺序、材料/清理接线及科学初始化AST保持。再关联E200保存的19项PASS和唯一新eval项PASS，共26个不同有效覆盖；没有重跑旧20项。E200首版原20控19 PASS/1 FAIL及其原始字节仍明确保留，不能把26项有效覆盖称作原失败套件被重跑后通过。见[当前控制回执](../../logs/e201_native_model_init_20261011/control_receipt_v1.json)与[原失败](../../logs/e200_native_model_init_20261011/control_receipt_v1.json)。

[源码同行审查](../../logs/e201_native_model_init_20261011/source_peer_review_v1.json)独立复核104源、8运行时、NVML及全部历史原字节，没有执行模型、GPU或重复控制。本轮源码作者与控制作者的检查属于实现验证；现场离线事实复核和最终文档复核分别记录实际参与角色，不将自审称作独立源码审查。

## 唯一实际阶段事实

以下秒数均由同一保存事件的原QPC tick相对owner起点换算。配对耗时只表示两个日志位置之间的整体时间，不提供磁盘读取、SHA、文件身份或native资源guard的分项计时。

| 保存阶段 | BEFORE（秒） | AFTER（秒） | 配对耗时（秒） | 可支持的结论 |
|---|---:|---:|---:|---|
| worker_ready | 2.0646656 | 2.0866805 | 0.0220149 | ready回调返回，不能证明模型初始化 |
| material_capture | 2.1251261 | 117.5401820 | 115.4150559 | 第一轮完整材料捕获回调返回 |
| material_recheck_before_init | 117.6522981 | 233.1651271 | 115.5128290 | 初始化前完整材料复核回调返回 |
| framework_enable | 233.3876673 | 233.4525373 | 0.0648700 | 搜索路径设置回调返回，Torch导入未知 |
| bank_decode | 233.5228379 | 未观察 | 未知 | bank加载阶段入口，含原文件前置核验；解码是否进入/完成未知 |
| entry_retire | 240.0082777 | 240.0139229 | 0.0056452 | 失败后的retire回调位置返回，完整QUERY关闭未知 |

原[worker stderr](../../logs/e201_native_model_init_20261011/worker_stderr_v1.txt)11,449字节，SHA256为`3c4ae8594ed979a1c4d99223d8fcf728c94c78088479b40694e3d2144550cc4c`；[实际结果](../../logs/e201_native_model_init_20261011/actual_outcome_v1.json)保存11条事件和原日志绑定，状态为FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT。两个材料回调共230.9278849秒，不能因两个AFTER就宣称完整初始化或后续材料终态复核通过。bank_decode BEFORE只对应包含前置核验的阶段入口，未提供prepare.load_bank调用已发生的记录。

父端两条ReferenceError保留：原inclusive 240秒初始化/owner期限到达，以及最终时钟观察包含清理后超过初始化期限。后者不能替换原首因。外层所属树峰值RSS为72,306,688字节（68.95703125MiB），父端所属树观察峰值41,992,192字节（40.046875MiB）；观察范围不同，不推导GPU成本、模型显存或初始化已完成。见[原父回执](../../logs/e201_native_model_init_20261011/parent_receipt_v1.json)。

只有一次parent、一次worker、一次外层watchdog Job和一次内层Job尝试；没有新的forward、模型成功或GPU清理终态证据。实际forward_calls保留null。清理回执中model_calls=0属于关闭观察器本身的范围，不能替代worker实际前向计数。原request/ready以及原退出身份都保留，缺失的worker_done也保持缺失。

## 与论文主线的关系及下一步

论文当前需要把E9的25/50步开发比较推广到新来源，先取得完整50步参考，再在同来源、同物理帧、同随机条件下比较质量和实际成本。E201服务于这条实验链的初始化阶段：现在已经知道，真实执行在模型加载之前，被材料核验的总体开销耗尽预算。继续重复GPU尝试，或者把控制PASS写成质量提升，都不能补齐这段证据。

下一项应分解原材料读取/SHA、文件身份和native资源guard的CPU开销，针对实际高频检查实现更便宜且保持原保证的方案。当前16件材料共1,894,986,768字节，每次完整核验仍读原内容并验证SHA/inode；当前执行器的每块检查及前后复核保持，不能直接删guard、复用跨轮身份缓存或放宽240秒来掩盖瓶颈。分项结果尚未观察，因此本轮不宣称native查询或磁盘是唯一根因。新方案完成CPU验证、源码复核及新协议冻结后，再做一次fresh、原预算、授权0 forward的模型初始化；成功后才接完整50 reference、科学Journal/coordinator及独立issuer。

E199停止支线保持收束。质量NOT_EVALUATED、formal margin NOT_SET、旧VJP科学FAIL/完整0/2及训练NO_GO保持；没有训练、sealed holdout读取、默认推理改动或新的质量/加速/梯度结论。正式正文原88,504字节和SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`保持。

## 离线归档口径

[本轮原始目录](../../logs/e201_native_model_init_20261011/)保留协议、控制、阶段日志、实际失败及同行回执。[原归档helper](../../logs/e201_native_model_init_20261011/seal_documentation_v1.py)仅检查保存字节和工作台，不重复native/GPU/模型或控制。actual_independent_review_v1.json只复核此次失败、阶段和清理事实。首份documentation_workbench_check_v1.json检查通过后，文档同行审查指出bank阶段入口和内层备用kill的观察范围需精确表述；原check和helper字节保留，追加seal_documentation_v2.py及documentation_workbench_check_v2.json检查修订文档，再以documentation_independent_review_v1.json和final_receipt_v1.json关联最终八份文档及失败归档，不把现场FAIL改为科学PASS，也不重复控制或现场。

文档阶段预期工作台27开放/180完成/262 Markdown、0正文标记、0断链；原致谢缺失和严格检查退出1保持。新增完成任务是本轮实现、控制、唯一失败定位和保全，不代表模型初始化或正式实验已经完成。
