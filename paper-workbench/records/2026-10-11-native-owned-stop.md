# 实际原生工作进程的所属STOP与关闭复核

日期：2026-10-11；实验：E-198；决策：D-151；记录：R-2026-10-11-040。

本轮完成一次真实Windows原生资源停止诊断。10项新增CPU控制一次通过；唯一parent/worker任务为PASS_NATIVE_OWNED_STOP_DIAGNOSTIC，外层原QPC计时17.6287639秒。STOP发布前原tick起计，worker在0.0526336秒被观察为已接受所属STOP，父进程在0.1198538秒确认其退出；两个事实均在原5秒协作窗口内。停止后的动作回调进入0次，原ResourceStop/OWNED_STOP首因和QUERY/Popen/Job关闭事实保留。

诊断PASS表示请求停止和关闭链符合预期。任务执行结果是STOPPED_BY_OWNED_REQUEST，scientific_completion=false；它没有完成模型采样或科学对照。

## 修复的执行断点

E197已实测资源Monitor和元数据Journal的正常完成，但parent看到STOP后立即清理Job，可能先杀死worker，使其STOP首因和QUERY关闭回执来不及保存；原Session也只保存stop_observed布尔值。本轮新namespace和新版本增加以下接线，原E197源码、正常完成及两次FAIL不变。

- [Session v4](../../assets/development_sampling_live_native_session_v4.py)：原PARENT会话消费后才允许生成一次所属STOP五字段metadata；原nonce/PID/native出生关联必须成立。worker首次接受STOP保存原字节SHA、inode、严格metadata及前后原QPC样本。失败不记为accepted，首次失败保持。
- [Monitor v7](../../assets/development_sampling_live_monitor_v7.py)和[Journal v4](../../assets/development_sampling_live_journal_v4.py)仅做schema/import迁移，构造器、资源上限与科学权限拒绝保持。STOP后Monitor仍抛同一原异常；Journal不负责停止后的失败落盘。
- [新parent](../../assets/development_sampling_live_native_stop_parent_v1.py)在原worker就绪后出版STOP，给worker固定5秒协作退出子限额，锚定出版前原tick并取原60秒诊断deadline与900秒owner deadline的较小值。等待循环及退出观测均检查同一deadline，不续期。超限或缺损回执为FAIL并尝试原清理。
- [新worker](../../assets/development_sampling_live_native_stop_worker_v1.py)先构造实际Monitor/Journal、完成一次资源JSON，再发布ready；接受OWNED_STOP后只尝试一次受限动作，确认callback未进入且抛同一原首因，随后finally关闭原QUERY。完整停止事实用原support行政JSON保存，不重新开启Journal或执行模型。
- ACK、request、ready及STOP均先在固定pending路径独占写入和fsync，再用Windows同目录非覆盖rename公开。原写入fd、pending捕获、最终文件及worker观察按inode/原字节关联，避免读到半写JSON。没有overwrite、same-task retry或目录fsync声明。
- [驱动](../../assets/probe_development_sampling_live_native_stop_v1.py)独立复验STOP、ready和worker_done原文件，关联原owner/worker/context、首因、deadline与两层实体关闭；[10项新增控制](../../tests/regression/development_sampling_live_native_stop_v1_checks.py)覆盖纯metadata阴性、一次性门、黏性首因、原子公开顺序和终态严格拒绝。旧21项控制与旧原生任务未复跑。

## 唯一实际结果

| 项目 | 观察事实 |
|---|---|
| 控制 | 10/10 PASS，失败/错误/跳过0；内部计时0.2807013秒，唯一一次 |
| 冻结 | 31份正字节源码576,031字节；原8份CPU运行库文件4,867,917字节的身份及SHA保持 |
| 原生启动 | 一个直接parent、一个直接worker；一个外层watchdog Job、一个内层NativeJob；各一次 |
| 原QPC总时长 | 外层17.6287639秒；parent17.3910297秒 |
| 所属RSS轮询峰 | 外层52,215,808字节（49.797MiB）；内层26,308,608字节（25.090MiB） |
| STOP文件 | 184字节，原inode281474979500356；SHA c4ad32394f9fa98204462ee1965d3e20a3860d04a760bd317d729609282d6789 |
| 出版与响应 | 出版前至rename后0.002688秒；至worker接受STOP0.0526336秒；至父进程观察worker退出0.1198538秒 |
| 固定响应窗口 | 原出版前tick945874956488；原deadline945924956488；worker退出观察tick945876155026；原频率10,000,000Hz |
| 原首因 | Monitor primary_failure=ResourceStop/OWNED_STOP，secondary=[]；Session failure=None，stop_observed=true |
| 停止后动作 | attempts=1、callback_entries=0、same_primary_failure=true；模型forward入口及field_calls均0 |
| 资源Journal | STOP前唯一2,326字节JSON，SHA be3ff95a16487bdf0563d0c290a32132e0716a5bdd88d1d9ac568cb3b69b4a0f；3项same-IO成功摘要，重试0；STOP后无Journal调用 |
| 清理 | 原worker QUERY handle4、flags0、checked关闭后invalid-handle错误6；两原Popen各8阶段API观察、exit0和物理关闭；两个Job空且checked关闭成功 |
| 历史与正文 | 6,705份、343,965,955字节raw SHA保持；原正文88,504字节及SHA35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a保持 |
| 科学状态 | GPU/模型调用/优化器更新0；quality=NOT_EVALUATED、formal margin=NOT_SET；旧VJP FAIL、完整梯度0/2、训练NO_GO保持 |

两个响应时长从STOP出版前样本计起，包含文件出版和调度时间；119.8538毫秒是父进程轮询确认退出的时长，不是精确的OS退出时间。worker可能在parent取得rename后样本前已观察STOP，不能强加跨进程采样先后。本轮只有一个案例，不建立延迟分布或最坏时延保证。

## 证据与复核边界

- [冻结协议](../../logs/e198_native_owned_stop_20261011/protocol_v1.json)与[源码同行审查](../../logs/e198_native_owned_stop_20261011/source_peer_review_v1.json)
- [唯一控制回执](../../logs/e198_native_owned_stop_20261011/control_receipt_v1.json)与[唯一实际终态](../../logs/e198_native_owned_stop_20261011/actual_outcome_v1.json)
- [原parent事实](../../logs/e198_native_owned_stop_20261011/parent_receipt_v1.json)、[原worker事实](../../logs/e198_native_owned_stop_20261011/worker_done_v1.json)、[所属STOP](../../logs/e198_native_owned_stop_20261011/STOP.json)及[STOP前资源JSON](../../logs/e198_native_owned_stop_20261011/worker_journal/native_observation.json)
- [实际结果离线复核](../../logs/e198_native_owned_stop_20261011/actual_independent_review_v1.json)：只核保存的原文件/源码/运行库/历史和实际身份及时序关联，不复跑现场。

源码同行审查者为Mon7/J4迁移作者，其自有适配只核迁移绑定；Session、actor、root驱动及控制由其独立审查。根代理与Session/actor作者核对Mon7/J4仅指定schema/import迁移，原资源与权限门未改。控制作者独立复核实际保存结果，披露自身控制实施参与，不自评控制实现为独立审查。文档由Session及actor作者复核，实施身份披露。

本轮验证的是worker接受所属请求后协作停止。清理组件在正常退出后也调用Job hard_stop，因此stop_attempted=true不能证明活进程强制终止；本轮没有测试不响应STOP后被OS强制终止的案例，也没有测试新的wall/RSS超限案例。原STOP首因和完整QUERY关闭观察不能由“进程已消失”替代。

Monitor保存153个累计成功guard事件的摘要及64个尾事件，另保存实际失败guard；不能独立重算未保存的完整累计digest。Journal的3项same-IO只有aggregate摘要，不能独立重算3份完整IO回执。文件fd按finally关闭，没有单独native文件fd关闭观察；没有目录fsync或断电后持久性实测。QUERY、Popen完整API观察和Job empty/checked关闭不能扩写为系统所有句柄盘点。

RSS是所属Job进程树的轮询读数，没有OS硬内存限额保证。CUDA的0是冻结整数契约占位值，CUDA未观察。原CPU runtime的fixture_only=true/execution_ready=false不变；实际资源会话不签发GPU/model/reference权限。范围是可信、固定原源码的执行路径，不宣称防恶意Python monkeypatch或框架/DLL/ABI完整闭包。

## 论文关系与下一步

本轮补齐后续有界实验主动停止时的首因保存、停止后拒绝和关闭证据，降低实验超时或资源异常时丢失终态的风险。它支持实验执行可信性，没有新的生成动作、25/50步GPU成本、模型质量或梯度等价结果，不新增效率或质量图。

下一步仍需fresh六阶段GPU proof/final seal、原native worker材料与GPU/model权限、模型Monitor/科学Journal、真实coordinator及独立完整50步reference issuer。当前resource-only对象仍不能通过完整执行器的旧exact类型门；旧CPU停止证据不能作为fresh GPU准入或开训许可。默认推理和论文正文不改。上一轮见[实际资源Monitor与Journal正常完成](2026-10-11-actual-native-resource-monitor.md)。
