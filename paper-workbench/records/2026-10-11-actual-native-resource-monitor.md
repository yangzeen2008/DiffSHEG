# 实际原生资源监测与元数据写入

日期：2026-10-11；实验：E-197；决策：D-150；记录：R-2026-10-11-039。

本轮接通实际Windows Job/QPC资源会话、Monitor和Journal元数据写入。最终v3的21项控制一次PASS；唯一原生任务15.5086992秒完成，2,327字节资源记录独占写入并fsync，原QUERY/Popen关闭与Job空及checked关闭完成。范围仅为原生资源观察，没有签发GPU、模型、材料或科学reference权限。

## 实现与实际结果

- [原生资源会话v3](../../assets/development_sampling_live_native_session_v3.py)：当前进程的私有注册表绑定原NativeJob、原Popen/Handle、双方native出生、直接argv、原QPC、源码inode及8份运行库文件。入口只消费一次；require返回同一Observer，不再次消费或续期。原父消费ACK的原字节和inode加入worker独立关联；JSON本身不授予权限。
- [Monitor v6](../../assets/development_sampling_live_monitor_v6.py)：独立实际构造器，固定读原Job RSS、原QPC和所属typed STOP，不接受替代reader；模型forward/hook/cleanup入口仍直接拒绝。首步exacttype guard阻止子类先消费合法会话。
- [Journal v3](../../assets/development_sampling_live_journal_v3.py)：独立实际构造器，首步拒绝子类，保持原目录inode、独占open、原fd及偏移write、fsync和finally close。只允许native_observation.json元数据；科学数组、窗口和链的接口拒绝。
- [worker v3](../../assets/development_sampling_live_native_monitor_worker_v3.py)只投影必要的资源字段；完整Session/Monitor/cleanup证据保存在worker_done，不重复嵌入Journal。Journal原128KiB、完整行政JSON原2MiB及目录原32MiB上限不变。
- [驱动v3](../../assets/probe_development_sampling_live_native_monitor_v3.py)与[21项控制](../../tests/regression/development_sampling_live_native_monitor_v3_checks.py)：固定原协议/源码及控制marker关联；新版本各控制、父子和native Job只执行一次，没有覆盖或重试旧失败。

| 项目 | 最终v3实际事实 |
|---|---|
| 控制 | 21/21 PASS，失败/错误/跳过0，内部计时0.2241339秒 |
| 冻结与运行库 | 23份正字节源码413,527字节；8份原CPU运行库文件身份及SHA保持 |
| 真实新增子进程/Job | 一个直接parent、一个直接worker；一个外层watchdog Job、一个内层原NativeJob |
| 原始时间 | 外层15.5086992秒；parent15.279276秒；原owner900秒，诊断60秒、外层90秒均不续期 |
| RSS观察 | 外层所属进程树峰50,524,160字节（48.184MiB）；parent读内层Job峰26,226,688字节（25.012MiB） |
| 最终Monitor | fixture_only=false；18次资源检查、153个累计guard事件；原Job RSS实际观察，CUDA未观察 |
| Journal | 一个2,327字节JSON，原inode3659174700028141；3项成功same-IO操作摘要，元数据IO重试0 |
| Journal原SHA | 1f37f4e4c8538755abfcbfdaeec6c43247d0583e16c4831c6b07d5499b3a1563 |
| 原生清理 | worker QUERY原handle4、flags0、checked CloseHandle后invalid-handle错误6；两原Popen各8阶段观察、exit0与物理关闭；两个Job均空且CloseHandle成功 |
| 原历史 | 6,672份、341,899,809字节raw SHA不变，包括前两版失败、旧源码和E196封存证据；科学数组解码0 |
| 正文 | 原88,504字节、SHA35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a不变 |
| 科学范围 | GPU/模型调用/优化器更新0；quality=NOT_EVALUATED，formal margin=NOT_SET，旧VJP FAIL、完整梯度0/2、训练NO_GO保持 |

RSS为所属Job进程树的轮询读数，不是整个宿主机内存，也不是操作系统硬内存限额。Monitor中的CUDA数值0是冻结整数契约的占位值，不能作为显存实测。CPU runtime原fixture_only=true、execution_ready=false标签未改；新私有原生资源会话不把旧CPU capability升级为GPU权限。

## 保留的两次失败

原v1唯一18项控制为17PASS/1ERROR，整体FAIL，native父子及Job0。错误是测试AST赋值目标Store与Load节点键不一致产生KeyError；[原失败封存](../../logs/e197_actual_native_monitor_20261011/final_failure_receipt_v1.json)与21份原源码保留。原v1构造子类可能先消费/创建固定目录的局限也保留；后续新构造器用首步guard修复。

新v2的20项控制PASS，但唯一原生任务8.8606188秒整体FAIL：实际Monitor已构造，Journal在编码后拒绝超过128KiB的嵌套完整回执，出版0。QUERY、两Popen和两Job清理事实通过[失败与原生清理离线复核](../../logs/e197_actual_native_monitor_20261011_v2/actual_independent_review_v1.json)，这个审核PASS不提升[原native FAIL](../../logs/e197_actual_native_monitor_20261011_v2/actual_outcome_v1.json)。原22份源码不变。

最终v3在新目录/新协议/新源码中增加纯资源投影与第21项字节检查，原20项按新版本接口适配后各一次执行。三个版本的控制结果分别报告，不把重复适配的检查相加为不同有效控制。没有复跑或续期v1/v2，未重复E195完整合成调度。

## 保存证据与复核边界

- [最终v3冻结协议](../../logs/e197_actual_native_monitor_20261011_v3/protocol_v1.json)、[源码同行审查](../../logs/e197_actual_native_monitor_20261011_v3/source_peer_review_v1.json)
- [唯一21项控制](../../logs/e197_actual_native_monitor_20261011_v3/control_receipt_v1.json)、[实际原生终态](../../logs/e197_actual_native_monitor_20261011_v3/actual_outcome_v1.json)
- [原parent事实](../../logs/e197_actual_native_monitor_20261011_v3/parent_receipt_v1.json)、[原worker事实](../../logs/e197_actual_native_monitor_20261011_v3/worker_done_v1.json)、[资源JSON](../../logs/e197_actual_native_monitor_20261011_v3/worker_journal/native_observation.json)
- [实际结果离线复核](../../logs/e197_actual_native_monitor_20261011_v3/actual_independent_review_v1.json)：保存结果与原文件身份/SHA关联通过，没有重跑现场。

源码同行审查由Monitor/Journal作者独立核对Session、原父子接线、根驱动及投影；其自有两实现仅报告绑定与版本差异。Session作者和根代理核对Monitor/Journal；控制作者独立核对源码接线及保存的实际结果，但不自评其控制实现为独立审查。文档由Session及父子收尾作者审查，披露其实施参与。

Journal只保留3项same-IO成功摘要及其aggregate SHA，不保留3份完整原IO回执；不能独立重算该摘要digest。153个累计guard事件只保留64个尾事件；不能独立重算完整累计digest。文件fd close依冻结finally执行且没有关闭异常，没有单独native文件fd关闭观察回执。QUERY与两Popen的完整关闭观察可以逐项关联；Job empty及checked CloseHandle不扩写为完整系统句柄盘点。离线复核确认保存事实与源码关联，不回溯证明未保存的现场观察。

本轮没有强制STOP案例；固定typed STOP接线和已有资源停止实现保留，正常完成的清理不是强制停止性能实测。只约束可信、固定原源码执行路径，不宣称防恶意monkeypatch的Python沙箱，也不宣称框架、DLL或ABI完整闭包。

## 与论文的关系及下一步

本轮移除了完整50步参考执行前的资源Monitor与元数据落盘断点，使后续有界采样能关联实际原进程、时间、所属资源及失败清理。它支持实验执行可信性，没有新的生成动作、25/50步GPU成本、模型质量或梯度等价结果，因此不新增效率或质量图。

下一步接通fresh六阶段proof/final seal、原native worker材料与GPU/model权限、受限的模型Monitor/科学Journal、真实coordinator及独立完整50步reference issuer。当前resource-only对象不能通过full v3的旧exact类型门，不能直接启动模型。旧proof和CPU文件不作为新GPU/reference authority；默认推理、训练准入和论文正文未改变。上一项见[原字节推理源码加载](2026-10-11-exact-inference-source-loader.md)。
