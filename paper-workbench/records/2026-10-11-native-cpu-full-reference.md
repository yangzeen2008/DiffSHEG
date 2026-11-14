# 原生监督下的完整CPU参考调度

日期：2026-10-11。R-2026-10-11-037，E-195，D-148。

本轮将完整reference调度接入真实Windows父进程、原Job与独立worker。此前E193只在当前进程使用合成墙钟，E192已验证真实CPU资源STOP但未跑完整调度；本轮补齐两者之间的接线。输入和输出均为新生成的NumPy合成数组，body为stdlib CPU函数；没有Torch、DiffSHEG推理或数值RK4积分。这里的reference是CPU调度夹具，不签发真实模型reference权限。

首版69项控制为68 PASS、0 FAIL、1 ERROR、0 skipped，整体FAIL：reparse测试的模拟lstat对象缺少Path.is_symlink所需的st_mode。该版本原生任务0启动；源码、协议、原FAIL及其同行审核全部保留。新目录v2只执行修正的reparse控制与namespace/source标签等价控制，两项PASS；合并原68项构成70项不同有效检查，未复跑原68项。三份生产副本只改变目录和源码标签，parent另更新29文件闭包；raw/AST等价控制与同行审核确认其执行逻辑保持。schema合同仍为v1，原namespace不重试。

v2绑定29份项目/测试源码、8份直接Python及psutil运行时文件、105份NumPy模块及2份本地OpenBLAS文件。Python包源码直接compile，不读pyc；扩展使用exact-path loader，导入前后重核原inode/raw SHA。NumPy finder保持到调度结束，未绑定模块拒绝；唯一显式缺失的可选distributor模块仍须不存在。OpenBLAS DLL为38168576B，采用独立64MiB输入上限，不复制进32MiB导出目录。这不是完整stdlib、ABI或OS DLL依赖闭包。

parent在第一次实际QPC sample后进行完整源码/运行时复验、启动和调度监督。启动前小型协议、support及冻结QPC源码加载属于前置bootstrap；不把这部分扩称已纳入owner计时。parent与worker共享同一host/boot/frequency、nonce、原owner PID/birth及900秒整数deadline；120秒/512MiB是CPU诊断子限，从原owner开始计算，worker不续时。原上限900秒、10000调用、2GiB CUDA allocated、8GiB RSS及32MiB raw export保持，另预留256KiB封印空间。

直接base Python使用-I/-S/-B和最小CPU环境，不经过venv redirector。父进程先创建suspended原Popen，复制原Job QUERY-only、非继承handle并保存原Popen/handle/native birth，独占fsync发布请求后assign/resume。worker独立核验Job类型、仅自身PID的membership、原native birth、父PID/birth、实际exe/argv及handle非继承flags。权限mask4由已绑定producer的真实DuplicateHandle参数授予，worker没有独立读取GrantedAccess；JSON或CPU事实不构成GPU capability。

唯一原生CPU任务结果如下：

| 观察项 | 原始结果 |
|---|---:|
| 原hook计数 / 独立CPU body | 6600 / 6600 |
| 完整窗口 / 完整链 | 33 / 2 |
| warmup / 两链窗口调用 | 200 / 3200 + 3200 |
| parent原QPC观察耗时 | 68.5460017秒 |
| parent独立Job RSS峰值 | 56451072B，53.8359375MiB |
| parent资源检查次数 | 2363 |
| stop到cleanup end原QPC差 | 0.0004049秒 |
| worker / parent exit | 0 / 0 |

上述耗时包含CPU原生时钟检查、文件复验、调度及导出等开销，不能作为GPU采样成本或模型加速数据。所有窗口steps50，每窗200次synthetic body/hook；首窗warmup，随后两条16窗口自身历史链，固定种子144123/244123及seed_base+window_index。Journal共有102件文件，包括33个新NPZ；完整输出仅在worker内存保留形状/字节/SHA，不虚构aggregate NPZ。离线独立复核只解码这些新合成NPZ，重构step_50并验证30处previous[:,10:30]到current[:,:20]位级前缀连接，不读取旧科学数组。

Monitor v3一次合法ACTIVE→CLOSING→CLOSED并解绑自身hook强引用，frozen CPU backend仍保留model/hook到worker退出，未冒充E194真实Torch完整引用释放已接通。worker的原QUERY duplicate实际执行关闭前noninherit、checked CloseHandle及关闭后INVALID_HANDLE三阶段；parent独立核实原Job为空、原Popen对象/handle/birth一致的8阶段物理关闭和原Job checked CloseHandle。cleanup等待共用2秒时限，正常原QPC差亦在2秒内；时钟或错误记录失败时仍尝试物理清理，首错与secondary保留。

本轮实测正常终态，没有重新注入原生wall/RSS STOP；E192的旧STOP仍按原证据保留。120秒是响应中parent/worker检查阈值，外层parent deadlock watchdog尚未实现，不能称OS强制墙钟。冻结helper枚举临时handle的CloseHandle未逐个确认。本次同行复核还独立验证原24文件snapshot不变，补齐v2 prepare再捕获旧源码而非自行检查原snapshot的边界；该原snapshot连续性由必经source-peer门核验。

与论文的关系是让后续零更新25/50步比较具备可追踪的完整窗口、自身历史、进程资源和退出证据。当前只新增实验执行可靠性，没有新动作质量、真实GPU速度或梯度科学结果。质量NOT_EVALUATED、formal margin NOT_SET、旧VJP FAIL/完整梯度0/2及训练NO_GO保持。6451原历史扩展为6468份保护文件，共329761977B，全部raw SHA前后核验；正文88504B、SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`保持，正文和默认推理未改。

下一项是fresh GPU六proof/finalseal、完整当前source/material闭包、原生parent/worker具体GPU capability、actual Monitor构造及独立真实50 reference issuer。CPU完整reference、原生关闭事实和旧E184期限不授予这些权限。

证据：[首版整体FAIL](../../logs/e195_native_cpu_reference_20261011/control_receipt_v1.json)、[v2协议](../../logs/e195_native_cpu_reference_20261011_v2/protocol_v1.json)、[29源同行复核](../../logs/e195_native_cpu_reference_20261011_v2/source_peer_review_v1.json)、[两项新控制](../../logs/e195_native_cpu_reference_20261011_v2/control_receipt_v1.json)、[68+2关联](../../logs/e195_native_cpu_reference_20261011_v2/control_union_receipt_v1.json)、[原生parent终态](../../logs/e195_native_cpu_reference_20261011_v2/parent_receipt_v1.json)、[实际结果](../../logs/e195_native_cpu_reference_20261011_v2/actual_outcome_v1.json)、[独立实际复核](../../logs/e195_native_cpu_reference_20261011_v2/actual_independent_review_v1.json)。上一轮：[R036](2026-10-11-owned-backend-cleanup.md)。
