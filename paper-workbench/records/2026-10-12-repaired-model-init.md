# 修复后的真实初始化与退出等待实测

日期：2026-10-12；实验：E-210；决策：D-163；记录：R-2026-10-12-052。

本轮消费一次原240秒、4GiB观测树RSS、零forward预算的真实初始化。[实际结果](../../logs/e210_repaired_model_init_20261012/actual_outcome_v1.json)为FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT，outer耗时155.6355408秒，parent耗时154.8467000秒。首因是Torch导入期间的CMD命令行前缀校验；本轮没有触发240秒期限。材料重复门修复已得到本次真实阶段计时，退出等待在同原两清理期限内取得完整返回账。模型加载成功正例仍未取得。

## 一次新接线与一次原生尝试

[协议](../../logs/e210_repaired_model_init_20261012/protocol_v1.json)为MODEL_INIT_ZERO_FORWARD/native_execution_authorized=true，只授权一个parent与一个worker；原240秒、观测RSS4GiB、field_calls=0、outer270秒与清理2秒不变。bootstrap/parent/worker/admission/monitor/target/backend使用v7，source loader为v8；pump v2、roles v2与singleton barrier v1保留。真实执行由另行冻结的E210协议启动，E209的CPU_REPAIR_ONLY协议没有修改。

[控制回执](../../logs/e210_repaired_model_init_20261012/control_receipt_v1.json)为33项证据PASS：只运行[一个新AST接线检查](../../tests/regression/development_sampling_repaired_init_chain_v1_checks.py)，耗时0.2273858秒，failures/errors/skipped均0。E209的12项与原E200的20项仅关联保存原件，共retained32；原历史suite FAIL继续保留，不重复旧检查。独立源码审查先于CPU控制和原生Job。原生尝试标记parent/worker各1，automatic_retries=0、budget_extension=false。

## 材料阶段的真实计时

以下为[原worker阶段日志](../../logs/e210_repaired_model_init_20261012/worker_stderr_v1.txt)的配对QPC观测，均沿用同parent原owner起点；[提取账](../../logs/e210_repaired_model_init_20261012/saved_runtime_diagnostic_summary_v1.json)绑定原始actual和parent回执。

| 阶段 | 本次秒数 | 既有E208秒数 |
|---|---:|---:|
| material_capture | 54.3205137 | 50.2890766 |
| material_recheck_before_init | 54.4127302 | 50.0627357 |
| bank_decode | 10.0258788 | 9.2842058 |
| model_material_read | 27.4208090 | 123.5371395 |

前三个材料核验阶段（capture/recheck/model raw，不含bank_decode）合计136.1540529秒。模型材料阶段本次27.4208090秒，既有E208为123.5371395秒；原两轮完整capture/recheck、全部raw SHA/身份和内部逐回调原native检查保持。Torch导入本次始于owner 152.5883604秒，剩余87.4116396秒；E208始于238.9469629秒，剩余1.0530371秒。这是两次诊断的阶段观测，源码闭包由106变为128，不能作为GPU采样加速比、统计收益或质量结论。backend_initialized只有BEFORE，torch_import也只有BEFORE，没有AFTER或worker_done。

## 当前阻断来自命令行前缀

[parent原始回执](../../logs/e210_repaired_model_init_20261012/parent_receipt_v1.json)保存183个debug事件（正常156、清理27）。只有ROOT和CMD两个CREATE，未观察到conhost CREATE。正常seq156在原Job内暂停取得同held-query完整快照：QueryFullProcessImageNameW返回绝对image C:\Windows\System32\cmd.exe；parent_pid等于当前worker，原生birth、RSS、Job成员与命令行UTF16原字节均有记录。NtQueryInformationProcess内部class60实际命令行为`cmd.exe /c "ver"`，未使用fallback。

[roles v2](../../assets/development_sampling_native_process_roles_v2.py)已通过绝对System32 image检查，随后切出CMD suffix前的prefix `cmd.exe`，把它交给仅接受绝对盘符路径的_path，触发RoleValidationError: Absolute bounded Win32 image path, without relative components。此定位来自保存事件和源码控制流，不是原native image为相对路径，也不是NT/device/extended path问题。该CMD没有通过角色准入；失败后仅为清理Continue一次，EXIT seq183/code2后owned query564检查关闭。ROOT EXIT seq182/code2/query748关闭；数字只标记历史回执，不能单独作为当前进程权限。

下一步先用已保存的seq156做有界CPU复放，并核对封闭worker环境缺失COMSPEC与显式System32 COMSPEC绑定是否能保留现有严格argv0规则。若评估CMD角色的精确basename候选，仍须独立native image严格等于System32、同原Job/parent/birth/完整调用账，拒绝路径替换、额外参数与未知子进程；全局_path不放宽。当前没有保存具体Torch调用栈，不断言是哪一个导入callsite触发版本查询。取得CPU证据并冻结新协议后才安排下一次真实初始化。本轮未修改roles或环境，未自动重跑。

## 原期限内等待与资源关闭

原held process清理等待真实返回依次为：Wait(0)=258，Wait(10ms)=258，Wait(10ms)=0，随后终核Wait(0)=0；四次LastError均保存为0，没有异常。每次before/after均保存原QPC stop+2秒和调用方原monotonic期限，timeout不超过剩余额度；没有重置或延长horizon。debug_drain为ORIGINAL_DEBUG_CLEANUP_DRAINED，debug_original_exit signaled=true，native_exit_code=2；旧首因仍保留，所以debug总状态保持FAIL。

原worker Popen及outer parent Popen都有完整物理handle关闭账，primary_failure=null、secondary_failures=[]；内外两个Job均empty=true且close_handle_checked/closed=true，cleanup failure_facts为空。内层峰值观测RSS 362328064字节，外层397983744字节；这是本次观测，不是新增kernel commit limit。资源关闭没有覆盖整体初始化失败，CUDA回收和模型终态仍未知。E208的缺失Wait值仍缺失，不用E210回执补写历史未知项。

## 证据保护与论文主线

[保护基线](../../logs/e210_repaired_model_init_20261012/preservation_baseline_v1.json)冻结128源码/2989069字节，保护281件/14862416字节；包括E209全部118源码、250原保护、17artifact加final和不可变R051，SHA及五字段物理身份复核保持。R049/R050/R051与旧FAIL不修改，七索引按本次终态更新。正式正文88504字节及原SHA保持，未读取sealed输出。

本轮价值是减少真实初始化的重复校验预算，并实证同原期限的等待和资源关闭；完整50 reference、25/50同条件成本比较及梯度主线仍未完成。worker_done缺失，actual_model_initialized/forward_calls/CUDA终态未知；optimizer_updates=0，scientific_completion=false，quality=NOT_EVALUATED，formal_margin=NOT_SET，full_gradient_scientific_completions=0/2，training_admission=NO_GO。工作台严格检查仍有既有27个开放任务和缺失致谢，不能写为论文整体通过。
