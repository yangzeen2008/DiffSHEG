# 保留串行identity的export路径CPU隔离对照

日期：2026-10-12；实验：E-218；决策：D-171；记录：R-2026-10-12-060。

E218新6项CPU控制一次通过，一次384项串行CPU ABBA诊断通过；identity_control 32完整块，candidate均值变化-0.49%；export_pair 32完整块，candidate均值变化-6.02%；combined_serial_proxy 32完整块，candidate均值变化0.56%。变化=(candidate/baseline−1)×100%，正值较慢；两variant同serial identity，v3未采用。75冻结源/554历史保护。 [实际原件](../../logs/e218_serial_export_pair_20261012/cpu_pair_receipt_v1.json)状态=PASS_CPU_SERIAL_EXPORT_PAIR_DIAGNOSTICS_ONLY。本轮不创建Pool或新线程，不导入Torch/NumPy、不构造模型、不执行native/GPU，不读checkpoint payload、sealed输出或执行优化器更新。结果只用于检查成本的CPU工程证据。

## 冻结串行对照与全部保存样本

[协议](../../logs/e218_serial_export_pair_20261012/protocol_v1.json)声明32个block，每block依identity_control、export_pair、combined_serial_proxy三scope执行baseline→candidate→candidate→baseline，合计384观察。每scope每variant声明64项；全部已完成行按原调度前缀保留。失败不续跑、补样、重选或删除较慢值；没有trim、噪声扣减或事后校正。

baseline和candidate均调用identity_plan_v1；只有export分别使用v2和v3。identity始终63 source+8 runtime，21目录首用+2×71file=163 fresh lstat，source原五字段/runtime原四字段与link/reparse否决保持。编译只复用不可变lexical声明，不缓存观察。每个export_pair含两次串行fresh目录统计，固定E215归档31文件/2099574字节；它不代表原worker实时出版或STOP目录。combined_serial_proxy按identity→export→export执行，identity失败立即否决、不调用export；首次export失败不调用第二次，第二次失败保存首次返回值和原exception对象。

| scope | variant | 保存次数 | 均值ms | 中位数ms | 最小ms | 最大ms |
|---|---|---:|---:|---:|---:|---:|
| identity_control | baseline | 64 | 5.742883 | 5.458150 | 5.026000 | 12.315000 |
| identity_control | candidate | 64 | 5.714620 | 5.381000 | 4.999800 | 13.606600 |
| export_pair | baseline | 64 | 5.906330 | 5.354150 | 4.945800 | 13.691500 |
| export_pair | candidate | 64 | 5.550519 | 4.955350 | 4.653500 | 13.489900 |
| combined_serial_proxy | baseline | 64 | 11.376202 | 10.902550 | 10.153300 | 27.061100 |
| combined_serial_proxy | candidate | 64 | 11.440205 | 10.706800 | 9.673600 | 27.263800 |

同scope、同block四项完整返回时才统计：baseline=(A1+A4)/2，candidate=(B2+B3)/2；完整块均值再取均值。candidate变化=(candidate均值/baseline均值−1)×100%，正值较慢、负值较快，分母为0则unknown。每variant所有保存elapsed样本及全部完整块的两均值、差值和变化均在[派生摘要](../../logs/e218_serial_export_pair_20261012/saved_cpu_pair_summary_v1.json)中；失败缺失块不补齐，声明384项不冒充全量完成。

| scope | 完整块数 | baseline块均值ms | candidate块均值ms | candidate变化% | 更快/更慢/相等块 |
|---|---:|---:|---:|---:|---:|
| identity_control | 32 | 5.742883 | 5.714620 | -0.49 | 22/10/0 |
| export_pair | 32 | 5.906330 | 5.550519 | -6.02 | 29/3/0 |
| combined_serial_proxy | 32 | 11.376202 | 11.440205 | 0.56 | 23/9/0 |

export_pair局部均值改善，但combined_serial_proxy均值未改善，因此拒绝当前采用v3，本轮基线保留serial identity V1+export V2，现有执行链保持原样。中位数或多数块更快不能替代全部样本均值，较慢尾部和原始观察均保留；不按identity_control噪声扣减差值，不把局部改善写成整体获胜。

identity_control两侧实现完全相同，只用于观察本轮噪声，不扣除它来矫正export或组合。中位数、多数块与均值分别描述保存数据，不能删除较慢尾部来改写均值或宣布整体获胜。组合是实际独立计时的serial wrapper，包含分项，不与独立scope相加。

## 计时与路径边界

本轮端点包含execute_operation及返回facts的闭合验证成本；它不是纯os.stat成本，也不与E217含submit/join/聚合的区间直接对比。setup计时3.249400ms，总协作区间2.936608秒。原60秒协作预算只在主线程操作边界检查，阻塞metadata调用不可作为OS watchdog中断；没有实际self RSS观测或cap。mandatory source/history custody预检仍触碰元数据，OS缓存未控制，不能称冷缓存；没有额外计时预热、跨机器复现或统计显著性结论。

export v3只在普通walk leaf拼字符串并直接os.lstat/os.stat派发，特殊name仍Path join，seen目录保Path keys平台大小写语义，ancestry tuple限同call首用。原lstat→stat(follow_symlinks=False)→ancestry→final stat fresh读序、pending任意origin FileNotFound规则与否决保持；final stat仍只按原类型规则处理。custom Path accessor、subclass、monkeypatch及trusted-module修改不在派发等价声明内；不是原子filesystem快照或native安全权威。

## 原件准入、失败保存与后续

完整调度观察=384/384；returned-before-veto partial=0项，按原facts和elapsed单列。None、非dict或缺闭合facts不能算完整样本，即使API已经返回；after-budget veto也保返回事实但不append完整行、不补完整block。未观测内容保持unknown。原错误列表：

- 保存错误列表为空。

新[6项CPU控制](../../tests/regression/development_sampling_serial_export_pair_v1_checks.py)一次通过，失败/错误/跳过0，未重跑旧suite。[源码独审](../../logs/e218_serial_export_pair_20261012/source_peer_review_v1.json)与[实际原件独审](../../logs/e218_serial_export_pair_20261012/actual_independent_review_v1.json)PASS只表示源码/保存事实符合冻结CPU协议，不表示候选获胜或论文整体PASS。

冻结75项目source/1703776字节与7份stdlib raw参考，参考不构成stdlib/ABI闭包认证。[保护基线](../../logs/e218_serial_export_pair_20261012/preservation_baseline_v1.json)554件/27892918字节原raw SHA/五身份不变，runtime8仍原四身份/raw SHA；E217 R2完整19件、73旧source、R059及更早历史保留。正式正文88504字节及原SHA不变，七mutable索引由本轮R060接续。

停止同目录微基准迭代，转入完整guard的source/调用闭包、STOP与计时分项协议准备；保持现有执行链和全部fresh读/否决，本轮serial V1+export V2基线保留，候选v3未采用。原240秒期限内真实初始化正例、完整50步reference、25/50同条件成本及两组完整梯度复核仍待后续独立GPU零更新实测。本轮不追加native尝试、不延长预算、不开启训练。

candidate_adopted=false、production_wired=false、real_native_guard_measured=false；CPU局部计时不乘callback数量回填完整gate或E215现场因果成本。E215原240秒失败、无encoder hash AFTER/worker_done仍保持。quality=NOT_EVALUATED、formal_margin=NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training_admission=NO_GO。原27开放任务和缺失致谢保留。
