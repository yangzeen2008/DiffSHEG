# 原Job实时调试事件与零forward初始化准入

日期：2026-10-12；实验：E-208；决策：D-161；记录：R-2026-10-12-050。

本轮将E207角色账本接入原Job与实时CREATE，恢复模型初始化入口。论文主线是完整50步参照、25/50比较、真实GPU零更新成本与梯度复核；执行器检查不提供质量、速度或梯度等价证据。

唯一CPU fresh12通过，retained20仅关联保存结果。唯一native尝试失败，首因是原owner起240秒期限，无重试或预算扩展。本轮定位了初始化前开销与清理证据缺口，未取得初始化成功或采样比较。

## 当前终态与阶段事实

[实际终态](../../logs/e208_debug_model_init_20261012/actual_outcome_v1.json)为`FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT`，outer耗时240.6684726秒；[原parent](../../logs/e208_debug_model_init_20261012/parent_receipt_v1.json)为`FAIL_NATIVE_MODEL_INIT_PARENT`，耗时240.0457057秒。parent首因是`Original inclusive 240-second initialization and owner budgets`，随后保存两项debug清理条件失败及最终期限失败。parent/worker、outer/inner Job均只启动一次。观测RSS峰值outer为335126528字节、parent树为304373760字节。

原QPC频率10000000Hz，16条phase如下；间隔仅由成对BEFORE/AFTER计算，不代表整体初始化完成。

| phase | 保存的阶段 | 间隔秒 |
| --- | --- | ---: |
| worker_ready | BEFORE、AFTER | 0.0197538 |
| material_capture | BEFORE、AFTER | 50.2890766 |
| material_recheck_before_init | BEFORE、AFTER | 50.0627357 |
| framework_enable | BEFORE、AFTER | 0.0267275 |
| bank_decode | BEFORE、AFTER | 9.2842058 |
| model_material_read | BEFORE、AFTER | 123.5371395 |
| backend_initialized | BEFORE | unknown |
| nvml_target | BEFORE、AFTER | 1.6336154 |
| torch_import | BEFORE | unknown |

材料两遍100.3518123秒，加model_material_read共223.8889518秒。torch_import BEFORE位于owner起238.9469629秒，期限剩1.0530371秒；缺AFTER，Torch总耗时及唯一慢因不能确定。NVML phase返回不等于完整GPU目标回执或CUDA模型成功。worker_done缺失，模型构造、forward及worker自身QUERY终态未观察；actual的`forward_calls=null`，不能写“实测forward为0”。

实时事件175项，正常150、清理25。三角色观测如下，unknown不由历史PID补齐。

| 角色 | 本轮身份与CREATE | EXIT/关闭及边界 |
| --- | --- | --- |
| ROOT | PID16604，birth134362180361600775，parent14832；CREATE序号1、Continue一次 | 清理EXIT序号175、同birth native exit2、Continue一次；owned query740关闭后invalid6 |
| CMD_VERSION_QUERY | 无保存CREATE；PID/birth unknown | unknown |
| CONHOST | 无保存CREATE；PID/birth unknown | unknown |

正常角色回执为`METADATA_NATIVE_PROCESS_ROLES_PENDING`、complete=false。清理绕过正常角色准入，EXIT与关闭事实不能回填正常角色PASS。原Job stop返回真，但debug drain与held-PI退出核验均报`Original held process is signaled without a new wait horizon`；`original_held_exit=null`，其失败处的局部Wait0返回值/last_error未保存，原因保持unknown。

后续原Popen八步ledger核对同PID/birth、Wait0=0、native exit2、CPython原Handle.Close、closed=true及invalid6。worker原handle556和outer parent原handle724均物理关闭，两个Job均空、checked close=true，inner fallback kill=0。释放事实不消除debug清理证明失败，总终态仍FAIL。

## 当前CREATE角色门与worker边界

新canonical链迁移bootstrap、parent、worker、driver、admission、monitor、target和backend到v5，loader到v6。模型组件仅闭合版本引用，原E9初始化、checkpoint、原16份材料银行、实际NVML逻辑及清理保持；正式模型和默认推理源码未改。

[事件泵](../../assets/development_sampling_model_init_debug_pump_v1.py)借用原注册Job/Popen，在原创建父线程处理当前事件。ROOT CREATE先暂停核对，request原子出版后才Continue。每个CREATE在Continue前核对同owned query的PID、native birth、存活夹持、完整映像路径、NT0父PID、内部NT60原始UTF16命令行及原Job归属；未知、partial、失败查询或fallback拒绝。

[角色账本v2](../../assets/development_sampling_native_process_roles_v2.py)允许当前实际出现的1至3角色：ROOT、可选的一个`System32\cmd.exe /c "ver"`及它的一个`System32\conhost.exe 0x4`。新child要求同次已验证live parent出生关系；已验证conhost可在cmd退出后收尾。每个实际角色须完整配对CREATE/EXIT/Continue/owned query关闭，空Job不能替代事件。账本只提供元数据，不签发模型权限或认证映像内容。

worker注册仍要求原Job只有自己。[singleton barrier](../../assets/development_sampling_worker_singleton_barrier_v1.py)周期读取原QUERY完整、typed、排序唯一且最多3项的PID名单，root必须在内。辅助成员只等待；新鲜查询恰为`[root]`才返回。查询前和等待前核对原QPC/STOP/RSS/导出预算，固定sleep 0.001秒，最多240001轮；不缓存旧singleton、不续期，父角色JSON不提供模型能力。

## 原预算、停止与证据保留

本轮权限仍限owner起240秒、4GiB观测RSS、0个field/forward；outer为270秒、4GiB观测RSS、0.01秒轮询。没有新增kernel commit limit，不能声称物理内存/commit从未越限。原总CAPS为900秒、10000个field、2GiB CUDA allocated、8GiB host、32MiB导出，保留且未扩大。

父Popen requested worker flags为13，原八文件runtime profile仍为12；effective flags没有独立测量。默认describe不启动目标，初始化一次消费，失败/超时/STOP不能自动重试。

清理保持首因并绕过正常模型准入：原Job物理停止、暂停CREATE先停止再释放，父线程drain后核对同birth Popen退出、wait、close原Handle，再检查Job空并关闭。所有动作共用原stop+2秒monotonic/QPC期限，不重启2秒计时。部分启动保留实际Popen；owned query首个close前标记，尾部观察失败不重关数字handle；末EXIT/Continue后不多Wait。本轮此协议的held-PI正例未完成。

事件10000分为正常9000、清理1000；成员查询为正常64000、清理4096，仅保留最后64份完整census及计数。本轮native query总计15223，其中cleanup1，保留64份；未保存全查询ledger，也不认证全运行时/DLL闭包或每次内存原件。

## 唯一控制、来源审查与材料保护

[源同行](../../logs/e208_debug_model_init_20261012/source_peer_review_v1.json)入口前非作者静审一次，18项无阻断；106源2388322字节为原93+新13。旧源/历史失败不覆盖，PASS只覆盖源码准入。

[新12项控制](../../tests/regression/development_sampling_model_init_debug_chain_v1_checks.py)覆盖singleton/typed拒绝/原STOP期限首因、可选1/2/3角色及conhost收尾、缺失partial未知拒绝、flags/引用、ROOT出版次序、末EXIT不多Wait、关闭尾失败不重关、部分Popen清理；只用纯组件/mock。

[控制回执](../../logs/e208_debug_model_init_20261012/control_receipt_v1.json)：CPU一次、fresh12 PASS、失败/错误/跳过0、0.5184394秒；retained20复核raw关联，原suite仍FAIL，未重跑32项；无预跑或重试。

[保护基线](../../logs/e208_debug_model_init_20261012/preservation_baseline_v1.json)绑定210份去重材料共12067441字节，运行前后完整SHA与device/inode/size/mtime/ctime五字段一致；覆盖E207的190项、3源、15件artifact、final及R049，七索引可更新。正式正文88504字节，SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`保持；未读取sealed输出。

## 论文边界与下一项

quality为`NOT_EVALUATED`，formal margin为`NOT_SET`，完整梯度科学完成0/2，训练`NO_GO`。下一项先做有界CPU开销分析与同一清理剩余期限下held-PI正例协议，缩减重复合法检查以争取原240秒内完成初始化；不扩预算、不自动重复本次native。完成初始化与资源证据后再回到完整50步reference、25/50比较及梯度主线。本轮没有采样、质量、GPU速度或反向成本结论。
