# 材料读取与高频检查的CPU分项实测

冻结及实测日期：2026-10-11；复核及归档日期：2026-10-12；实验：E-202；决策：D-155；记录：R-2026-10-11-044。

本轮完成一次CPU分项诊断，找到了应优先优化的具体操作。原16件材料完整读取、SHA/inode验证及复核两轮合计2.9741884秒；每轮都读取1,894,986,768字节。原源码/运行时身份检查平均10.7227毫秒，当前已归档目录统计8.2032毫秒，单进程原观察6.1396毫秒，其中父进程ID查询占96.89%。目录遍历候选在64组交替顺序配对中，累计耗时0.5001679→0.1603003秒，下降67.9507%，每次总字节完全一致。

这些结果支持优先优化高频检查，不能把它们写成E201原现场耗时的逐项复算或GPU采样加速。测量使用当前缓存状态、当前诊断进程和已经归档的目录，未测原owner/worker对、原Job、STOP或执行权限；操作系统缓存和现场并发状态没有控制。目录候选尚未接入生产。E201原初始化240秒期限FAIL、worker/GPU/model终态未知及所有旧失败保持。

## 实现与冻结

- [分项工具](../../assets/development_sampling_guard_cost_v1.py)在固定64轮中运行原身份检查、原QPC样本及receipt、原当前进程观察器和原目录统计，分别记录组件与嵌套操作。原显式query句柄的Open/Close路径保持，异常保留首因及部分事实；原runtime按完整原字节加载，canonical registry共享，24个函数代码与冻结原字节编译结果一致。私有副本仅用于原操作的计时，不构造Job、owner期限、原entry或GPU权限。
- [原材料计时工具](../../assets/development_sampling_material_cost_v1.py)仍调用原full_material_v2的capture和recheck。它在单次作用域包装原io.open、SHA、plain检查和每文件reader，分别计时，finally恢复原引用。原1MiB分块、原16角色、原内容SHA、原fstat/path身份及全部检查回调位置保留；回调替换成小CPU计时/RSS检查，因此这里测的是原材料读取成本，不是完整原生guard成本。没有解码checkpoint、bank或数组。
- [目录候选](../../assets/development_sampling_export_size_v1.py)只在一次调用内复用已检查目录，不保存跨调用缓存，不去重文件。每个枚举文件保留lstat、第二次不跟随链接stat和最终stat三次新鲜观察，最终size计入总量；两次拒绝link/reparse的条件略严于原实现。目录重复观察策略改变，不能宣称与原逐文件重复祖先观察严格等价或原子快照。'.pending'文件观察中任何FileNotFoundError沿用原文件名例外，不区分其是否来自祖先；直接目录遍历/检查错误传播。
- [驱动](../../assets/probe_development_sampling_guard_cost_v1.py)将冻结、源码同行审查、唯一CPU控制和唯一测量分开，独占记录消费标记，不自动重试。固定60秒组件、60秒配对以及60秒材料读取预算是各范围的协作式检查，不能打断阻塞系统调用/读取，不是OS watchdog。512MiB RSS仅在明示观察位置检查，组件setup没有连续RSS监测；材料检查的起点在runtime setup之后。Python线程数量检查也不是OS隔离保证。

[协议](../../logs/e202_material_guard_cost_20261011/protocol_v1.json)冻结110份源码，测量使用原E201的104源/8运行时身份；旧source的五项身份与原字节保持，没有用重新捕获消除same-byte replacement。原空utils/__init__.py仅按固定0字节例外处理。保护6,868件2,234,584,299字节原始历史及E201整个归档，正式正文88,504字节保持。[独立源码审查](../../logs/e202_material_guard_cost_20261011/source_peer_review_v1.json)通过后才执行诊断。

## 唯一新控制与测量

[目录控制10项](../../tests/regression/development_sampling_export_size_v1_checks.py)和[材料计时控制6项](../../tests/regression/development_sampling_material_cost_v1_checks.py)一次全部PASS，0失败/错误/跳过，内部0.4545610秒。控制覆盖三次文件观察顺序、目录单调用缓存、fresh链接/reparse及类型拒绝、最终size变化、pending消失范围、原16材料字节/SHA/身份及回调公式、异常关闭、首因和计时引用恢复。未重跑E200的旧20项或E201的6项。见[控制回执](../../logs/e202_material_guard_cost_20261011/control_receipt_v1.json)。

[唯一CPU测量](../../logs/e202_material_guard_cost_20261011/cpu_cost_receipt_v1.json)为PASS_CPU_MATERIAL_AND_GUARD_COST_DIAGNOSTICS_ONLY，三个固定范围合计5.4200339秒，errors为空，执行前后原110源、8运行时与完整保护历史保持。这个计时不含驱动前后完整历史SHA检查，不是原生模型初始化或GPU任务的总耗时。

### 原材料两轮实测

| 计时范围 | capture（秒） | recheck（秒） | 观察范围 |
|---|---:|---:|---|
| 整轮原reader | 1.4969629 | 1.4772255 | 含原材料逻辑及计时/CPU回调开销 |
| 原始块读取 | 0.5662495 | 0.5501130 | 各1821次，共1,894,986,768字节/轮 |
| SHA update | 0.8134579 | 0.8125879 | 原始内容SHA更新，各1821次 |
| 材料plain元数据检查 | 0.0074430 | 0.0071096 | 各147次原plain函数 |
| 小CPU预算回调 | 0.0297442 | 0.0284119 | 分别3790和3789次 |

两轮原read+SHA update合计2.7424083秒，不含所有元数据、guard、哈希构造/结束、打开/关闭及其余Python逻辑。整轮、每文件和总测量时间是包含关系，不能与内部组件相加。每轮16文件、原SHA/inode完整核对，原receipt为2 raw passes；32次Python stream打开/关闭。instrumentation_restored是保存的结果标志，恢复行为由源码finally及控制验证，不扩写为未另行记录的OS句柄或运行后指针审计。材料过程观测峰值27.05078125MiB。

原源码每文件7次固定回调、每1MiB块2次，16材料1821块得到stable部分3754次；加整轮边界及最终逐文件身份检查后，capture3790、recheck3789，与本次计数一致。E201每个这些回调还运行全部104源+8运行时身份、两个fresh进程观察、前后完整QPC、目录统计及其他native门。因此在两轮材料核验中，高频操作会被约7579次回调放大。这里的放大次数来自原源码公式与本次CPU回调计数；E201没有保存完整逐call计数回执，不能补成现场原guard终态证明。

### 原检查组件

| 组件 | 次数 | 平均（毫秒） | 中位数（毫秒） | 使用范围 |
|---|---:|---:|---:|---|
| source/runtime identity_pass | 64 | 10.722700 | 10.672550 | 原104源+8运行时，每文件两次新鲜身份；每轮245次lstat |
| 原export_bytes | 64 | 8.203167 | 8.177400 | 当前E201归档目录，24文件/2,961,657字节 |
| 原self process observer | 64 | 6.139595 | 6.123650 | 当前诊断进程，不是原owner/worker对 |
| 其中psutil.ppid | 64 | 5.948584 | 5.941550 | 已含在上一行，不能重复相加 |
| QPC sample before | 64 | 0.267006 | 0.195300 | 单独原NativeQPC，不创建owner/TTL |
| QPC sample after | 64 | 0.113298 | 0.104150 | 同域单调性及原receipt核对 |

identity_pass保留源五项/runtime四项身份，当轮目录去重而不跨轮缓存，单轮224文件lstat加21目录lstat。进程原观察每轮新建Process，父进程ID查询在当前Windows psutil实现中包含整机ppid_map；本次该嵌套操作占单进程观察96.8889%，是另一个明确优化点。不能以跨轮复用Process的exe/create_time/ppid缓存代替每轮fresh观察。

64个原显式self query句柄均通过原checked CloseHandle，无剩余owned handle或cleanup失败；这里只覆盖工具显式打开的query句柄，不声称审计了psutil内部全部句柄。128个完整QPC样本保持域与单调性。组件self RSS观测峰值25.359375MiB，未监测原GPU/Job/CUDA资源。

### 目录候选配对

64组采用原版→候选、候选→原版交替顺序，每组两次统计均为2,961,657字节。原版累计0.5001679秒，候选0.1603003秒，下降67.950702%；各自中位数7.74600→2.45855毫秒。此配对与上表的原组件64轮属于同一测量中的两个预声明范围；不能把不同计时范围的均值混用。

候选只证明当前已归档目录的统计结果和单次CPU耗时差异。目录policy减少了同轮重复检查，尚未接原native guard；并发出版、STOP、现场不同文件数及原owner/worker没有参加配对。不能据此认定初始化将满足240秒，不能作为论文正式GPU加速比。

## 下一步与论文关系

现在可以把优化聚焦到三处：逐轮fresh父进程ID查询、完整source/runtime身份遍历，以及已测到有效的目录遍历候选。下一项先实现更便宜的父进程ID获取并与当前值和原出生/活动状态关联，继续保留每轮exe、argv、RSS和原native出生/Job/QPC/STOP门；任何静态路径计划只能存不可变路径与声明，不缓存文件身份、大小、hash或进程值。目录候选需在新的声明和原生接线复核中明确接受其观察策略，再决定接入。

优化方案完成后，以新协议、fresh owner和原240秒/4GiB/0 field预算取得初始化正例；原900秒/10000 calls/内存/导出上限不放宽，也不续旧TTL。此后才接新来源完整50步reference和同条件25/50步质量/实际耗时比较。E202没有GPU查询、模型、数组解码、forward或参数更新，质量NOT_EVALUATED、formal margin NOT_SET、旧VJP FAIL/完整0/2和训练NO_GO保持。E199停止支线不再扩展。

## 保存与归档口径

[本轮证据目录](../../logs/e202_material_guard_cost_20261011/)保留协议、源码同行审查、16控制、两消费标记和唯一CPU结果；cpu_cost_independent_review_v1.json只独立复算保存的计数、计时、字节、关闭和边界，不重复执行。guard工具作者在该事实复核中披露作者范围，独立源码审查由另一参与者完成；最终八文档及driver另外复核。workbench_check_v1.json、workbench_check_v2.json、documentation_independent_review_v1.json及final_receipt_v1.json用于原字节关联和归档，不能提升为模型或科学权限。

第一次管理检查的临时加载代码漏了模块登记，在检查器运行前抛出AttributeError。workbench_check_error_v1.json保留该错误；补齐登记后工作台检查通过。日期及本说明更新后另存workbench_check_v2.json并关联原v1，不覆盖历史检查，不重跑控制或测量。

本轮工作台检查得到27开放/181完成/263 Markdown、0正文标记、0断链；原致谢缺失和严格退出1保持。新增完成项仅为CPU瓶颈分解及未接线目录候选，正式模型初始化和论文比较仍待完成。
