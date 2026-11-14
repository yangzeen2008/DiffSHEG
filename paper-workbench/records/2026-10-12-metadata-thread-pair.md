# 新鲜元数据检查的线程与字符串路径CPU对照

日期：2026-10-12；实验：E-217 R2；决策：D-170；记录：R-2026-10-12-059。

E217 R2新8项CPU控制一次通过，一次384项CPU ABBA诊断通过；identity 32完整块，candidate均值变化8.97%；export_pair 32完整块，candidate均值变化-7.13%；combined_proxy 32完整块，candidate均值变化0.94%。变化=(candidate/baseline−1)×100%，正值较慢；候选未采用，跨file读取顺序和串行fail-fast均不等价。73冻结源/526历史保护。 [实际原件](../../logs/e217_metadata_thread_pair_r2_20261012/cpu_pair_receipt_v1.json)状态=PASS_CPU_METADATA_THREAD_PAIR_DIAGNOSTICS_ONLY。本轮只观测CPU文件/目录元数据，不读checkpoint payload，不导入Torch/NumPy，不构造模型或执行native/GPU、采样、sealed读取、优化器更新。结果只服务工程检查成本定位。

## 一次冻结对照与完整样本

[协议](../../logs/e217_metadata_thread_pair_r2_20261012/protocol_v1.json)声明32个block，每block依identity、export_pair、combined_proxy三个scope执行baseline→candidate→candidate→baseline，合计384观察。每scope每variant声明64项；全部已返回行按原调度前缀保存，失败不续跑、补样、重选、删除较慢值或丢弃首次读。本摘要不预设候选胜出。

baseline=identity_plan_v1+export_size_v2；candidate=identity_threaded_v2+export_size_v3。identity始终63 source+8 runtime，21目录首用+2×71file=163 fresh lstat，每file两读、原字段/链接否决均保留。编译只复用lexical声明，不存跨pass观察；热点identity不重读完整内容SHA。export_pair每项两次fresh完整目录统计；固定E215归档31文件/2099574字节，与原worker实时出版/STOP目录不同。

初R1在冻结后源码独审发现submit可能已enqueue却未返回Future，原实现不能证明完整drain和实读计数，因此[source review](../../logs/e217_metadata_thread_pair_20261012/source_peer_review_v1.json)为FAIL，控制执行0、measurement观察0，未运行其行政helper草稿。[R1关闭原件](../../logs/e217_metadata_thread_pair_20261012/final_receipt_v1.json)与原6件文件/70冻结source按原SHA保存，不修写旧档。R2以新identity_v2、control_v2、driver_v2和独占namespace重新冻结，只有当前source审通过后进行当前唯一控制/测量。

| scope | variant | 保存次数 | 均值ms | 中位数ms | 最小ms | 最大ms |
|---|---|---:|---:|---:|---:|---:|
| identity | baseline | 64 | 5.499523 | 5.439800 | 5.069900 | 6.375100 |
| identity | candidate | 64 | 5.992564 | 5.906850 | 5.192700 | 8.035300 |
| export_pair | baseline | 64 | 5.284934 | 5.248000 | 4.920400 | 6.004500 |
| export_pair | candidate | 64 | 4.907994 | 4.853800 | 4.632700 | 5.842300 |
| combined_proxy | baseline | 64 | 10.830047 | 10.788300 | 10.040400 | 11.927800 |
| combined_proxy | candidate | 64 | 10.931336 | 10.787100 | 10.221400 | 12.518100 |

下面仅同scope、同block四项完整返回时纳入：baseline=(A1+A4)/2，candidate=(B2+B3)/2；分别对完整块均值再取均值。candidate变化=(candidate均值/baseline均值−1)×100%，正值较慢、负值较快。分母为0时unknown；失败缺失块不补齐。每个完整块的两均值、差值/变化，以及每variant全部已保存elapsed样本均保存在[派生摘要](../../logs/e217_metadata_thread_pair_r2_20261012/saved_cpu_pair_summary_v1.json)，原始调度前缀由原件绑定，声明384项不冒充全量完成。

| scope | 完整块数 | baseline块均值ms | candidate块均值ms | candidate变化% | 更快/更慢/相等块 |
|---|---:|---:|---:|---:|---:|
| identity | 32 | 5.499523 | 5.992564 | 8.97 | 4/28/0 |
| export_pair | 32 | 5.284934 | 4.907994 | -7.13 | 32/0/0 |
| combined_proxy | 32 | 10.830047 | 10.931336 | 0.94 | 16/16/0 |

本机保存完整配对显示identity均值变化8.97%、combined_proxy变化0.94%，并行identity较慢、组合未见均值收益，因此不推进该并行identity候选。export_pair变化-7.13%，只支持将字符串路径候选与保留的串行identity/原fail-fast放入隔离新协议验证；当前任何候选均未采用，不声称统计显著或GPU/完整guard收益。

ABBA对照只描述本机固定声明与归档下的CPU区间；没有额外计时预热，mandatory source/history custody预检仍触碰元数据，OS缓存未控制，不能称冷缓存。没有冷启动分组、跨机器复现或统计显著性结论。不得把差值写成GPU速度比、完整native guard收益或原E215现场因果耗时。combined_proxy包含一次identity与两次export，不能再与独立scope相加，也不包含QPC、STOP、owner/worker出生/映像/argv、Job/singleton/query或RSS。

## 并行与路径优化的边界

identity候选只在连续file段按最多4项一批并行；目录始终主线程原序检查，目录/批次之间设屏障。各file内部仍first lstat→原plain/字段否决→second lstat→原plain/字段否决。已登记Future完成join且事实聚合完成后，按原logical ordinal选最早exception对象；失败不提交下一batch，当前batch晚序file可能已观察。全局跨file读取顺序与原串行fail-fast不等价，不能据成功core dict相同宣称失败/时序完全等价。

主线程join中断仍保原首因并drain同Future，不重提任务/重跑文件读；若已完成Future的事实无法取回，该task及aggregate attempted/returned标unknown，同时保存已取得事实的小计，不虚构0。组件计时包含submit、join和事实聚合；worker不并发调用共享CPU budget。原60秒为setup起算的协作期限，join/shutdown阻塞不可中断，没有OS watchdog或实际self RSS观测/cap。

任何submit异常或submit返回后登记前异常，都可能留下一项未返回/未登记任务：实际readcounts及全batch drained保持unknown，已取回Future的物理done单独保存，pool poisoned并禁止复用直到唯一owned shutdown。聚合中断则不声称logical首因选择已完成，primary ordinal为unknown，保存边界首exception及已取得事实。关闭后无线程可继续工作仅证明final custody closed，不能倒推未返回任务执行次数或否决完成。

FilePool构造固定启动并drain四个纯readiness任务，该任务不读文件元数据；setup计时4.360200ms，关闭区间0.134900ms，总协作区间2.812763秒。它们分别保存并纳入总预算，不伪装成首次candidate内lazy thread成本。唯一shutdown(wait=True)返回后必须无存活线程、无active pass；首次启动失败和关闭失败均保首因/partial，无自动重试。本轮关闭状态closed=true、final_custody_closed=true、shutdown_returned=true、threads_alive=0。

export候选在普通walk leaf拼字符串并直接os.lstat/os.stat派发；特殊name仍Path join，seen directory仍Path keys保平台大小写语义，ancestry tuple仅同call首用。lstat→stat(follow_symlinks=False)→ancestry→final stat的原fresh读取顺序、pending任意origin FileNotFound处理及原否决不变；final stat原只验证类型，未增加reparse规则。stdlib Path accessor/monkeypatch差异明确不等价，未据此获得通用路径或native安全权威。

## 保存失败、保护与下一项

完整调度观察=384/384；returned-before-veto partial=0项，单列并保持其原elapsed/facts，不补成完整调度行或完整block。未返回API/readings及缺失pool终态保持unknown。错误原件：

- 保存错误列表为空。

新[8项CPU控制](../../tests/regression/development_sampling_metadata_thread_pair_v2_checks.py)一次通过，失败/错误/跳过0，未重跑旧suite。[源码独审](../../logs/e217_metadata_thread_pair_r2_20261012/source_peer_review_v1.json)与[实际原件独审](../../logs/e217_metadata_thread_pair_r2_20261012/actual_independent_review_v1.json)PASS只表示本次源码/保存事实符合冻结CPU协议，失败结果也原样保留。

冻结73项目source/1660739字节及7份stdlib raw参考，参考不是stdlib/ABI闭包认证。[保护基线](../../logs/e217_metadata_thread_pair_r2_20261012/preservation_baseline_v1.json)526件/27020317字节及原raw SHA/五身份不变，runtime8仍原四身份/raw SHA；E215归档31件、E216归档20件和R058保持。正式正文88504字节及原SHA不变，七mutable索引以R059接续。

依据本机分项不推进并行identity：保留serial identity和原fail-fast/目录屏障，仅将export字符串路径候选放入隔离新协议，验证其新鲜读序、否决/失败首因及与串行identity的组合成本；候选当前仍未采用。先收敛检查成本与接线证据，再取得原240秒期限内真实初始化正例，随后准备完整50步reference、25/50同条件成本及两组完整梯度复核。本轮不追加native尝试、不延长预算、不凭CPU局部收益开启训练。

本轮candidate_adopted=false、production_wired=false、real_native_guard_measured=false；不把CPU局部计时乘callback计数回填真实完整gate下界/因果耗时。E215原240秒初始化失败和无encoder hash AFTER/worker_done事实保持；完整50步reference、25/50成本和两组梯度复核仍未完成。quality=NOT_EVALUATED、formal_margin=NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training_admission=NO_GO。工作台严格检查仍有原27开放任务和缺失致谢，不写为论文整体PASS。
