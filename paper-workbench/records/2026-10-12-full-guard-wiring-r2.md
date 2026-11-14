# 完整guard候选R2版本比较修正与合成CPU复核

日期：2026-10-12；实验：E-221-R2；决策：D-175；记录：R-2026-10-12-064。

E221 R2只修正测试canonical import版本归一化，原九canonical+计时库10件核心保持；新8项CPU控制一次通过，native入口staging disabled、reserved native namespace未创建；97冻结源/658历史保护。 [保存原件](../../logs/e221_full_guard_wiring_r2_20261012/actual_outcome_v1.json)状态=PASS_CPU_FULL_GUARD_WIRING_ONLY。本轮只执行新CPU控制与保存事实核对；不启动native Job、worker/Popen、Torch、模型或GPU，不读checkpoint payload、sealed输出，不执行优化器更新。E220原EMPTY Job实测不重跑。

## 源码迁移、STOP与诊断接线

[接线计划](../../logs/e221_full_guard_wiring_r2_20261012/integration_plan_v1.json)绑定bootstrap、parent、worker、admission、monitor、target、backend、outerdriver的v11及inference loader v12；原版本冻结保留。五叶只改canonical imports，其实际运算、两原state hash、loaded/terminal scope与全部callbacks/gates保持。bootstrap无计时比较clone与去除timing包装后的instrumented body按原AST复核；原fresh QPC、身份、sys.path、birth/image/argv、Job、singleton budget/成员/wait、query flags、RSS、export及typed STOP顺序保持。

19个stage是闭合源码标识。diagnostic endpoints仅显式perf计时，不调用额外entry.sample或完整worker gate；原QPC仍是期限authority。owner900秒、初始化240秒、outer270秒和原cleanup共享两秒monotonic horizon保持。已返回remaining/facts在后续诊断健康否决前保留；不把未知interval写成完整样本，不把timer/collector/recording故障遮住原operation异常，也不重跑原操作。

GuardTiming每次使用fresh SpanCollector，固定19项stage统计和最近64条完成顺序raw timing窗口；同stage完整elapsed累计不加父子inclusive区间，窗口不是全API ledger。合成W0/W2源绑定控制核对原leaf序列与QPC/STOP/export/member/wait计数，129次正常观察核对不因每collector128行cap提前结束；逻辑timer/ticks与nested10/5均是脚本值，不能作为本地或真实native经验耗时，也不能乘callback数投影E215成本。原QPC authority sample次数不增加，不表示Windows perf_counter_ns底层API总数已经量测；合成native叶counter为0不是完整Windows API调用次数实测。

parent/outer候选将原cleanup函数体与原两秒horizon保留，ledger callback错误作为secondary，原execution/cleanup首因及已返回事实保留。计时适配器故障仍尝试原cleanup恰一次；同token拒绝重试。合成过程不证明真实debug、PI、Popen或worker资源已释放。

## 新CPU控制与禁启动边界

[新8项CPU控制](../../tests/regression/development_sampling_full_guard_wiring_v2_checks.py)一次通过，failures/errors/skipped=0；只使用冻结selected函数和合成叶，记录源码迁移、序列/失败prefix、异常对象、诊断故障、清理一次性及staging拒绝边界。完整context validation、live registration、model issuer和完整native执行未重放。

V1一次8控保存7ok/1FAIL，只因第474行直接比较新旧monitor.action AST时未归一化必要admission v11→v10导入名；失败后未到达assertions与缺失CASE_FACTS保持unknown。[V1失败原件](../../logs/e221_full_guard_wiring_20261012/actual_outcome_v1.json)和closed19完整保全。R2只新增新测试与CPU驱动，在相同8methods中对ImportFrom.alias按精确九canonical映射逆归一化后仍比较whole AST；其余运算/检查要求不放宽。原九candidate和GuardTiming10件core raw/五身份保持，V1源码/协议/日志/FAIL不改不重跑。

所有新native入口在文件读取/资源创建前拒绝activation，reserved native目录保持不存在；本轮CPU协议native/model attempts=0。candidate source wired只表示候选代码接线，当前执行链保持原样、候选未采用。本轮CPU8项不能替代历史50项native control准入，也不生成可启动模型的native协议。

## 原件保全与论文关系

冻结97项目source/2289775字节，7份stdlib raw参考/370111字节，runtime8原raw与字段；[保护基线](../../logs/e221_full_guard_wiring_r2_20261012/preservation_baseline_v1.json)658件/30475604字节原SHA/五身份保持。V1 closed19、旧source95、历史626、R063与更早原件保留；正式正文88504字节/原SHA保持，只接续R064和七mutable索引。[源码独审](../../logs/e221_full_guard_wiring_r2_20261012/source_peer_review_v1.json)与[保存事实独审](../../logs/e221_full_guard_wiring_r2_20261012/actual_independent_review_v1.json)PASS限候选源与合成CPU事实，不是完整native、质量或论文PASS。

本轮让论文所需零更新成本/梯度执行器的完整guard版本候选具备可复核源码闭包、STOP/期限和故障记账协议；没有补模型初始化、25/50采样、reference或梯度科学结果。E215原240秒失败、无encoder hash AFTER/worker_done保持；E218组合均值未获益仍保留，CPU基线serial identity V1+export V2，现有执行链保持原样。

针对九canonical新候选重新制定完整native验收协议与control调用闭包，不能用本轮CPU8项替代历史native50项准入；经新协议独审后才有界执行原240/900及外270秒预算内零forward完整guard正例，不自动启动native或GPU。随后仍需完整50步reference、25/50同条件GPU成本及两组梯度复核；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。

quality=NOT_EVALUATED、formal_margin=NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training_admission=NO_GO。原27开放任务和缺失致谢保持。
