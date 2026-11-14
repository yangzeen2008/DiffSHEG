# 采样元数据生产接入与停止计时拒绝

记录：R-2026-10-11-022；实验：E-180；决策：D-133。承接[E179前门与共享元数据修复](2026-10-11-development-sampling-preprobe-and-shared-metadata.md)，本轮把共享读取、有界同文件重试及pending扫描接入新的生产源码。最终283项生产CPU控制通过，19项行政guard控制由严格源码等价复核转移。唯一真实顺序链在wall停止准入处拒绝，尚未启动成本worker；模型前向0，仍无新的采样时间或质量结果。

## 当前源码与失败历史

六个生产core v4模块、六套回归及[shared metadata v5](../../assets/development_sampling_shared_metadata_v5.py)在新固定目录冻结。资源canonical首次发布使用exclusive pending、fsync、first link和unlink；后续替换只对Windows 5/32/33进行同一I/O最多5次尝试，累计请求等待75ms，沿用原绝对deadline并直接读取所属STOP。请求等待不保证调度耗时。异常与已完成I/O事实先保存，首次发布后的中断保留失败原始文件。资源仍是7键，成功worker产物闭集仍是4文件。

初次279项CPU控制277通过、2项ERROR：报告发布错误类型没有桥接；共享opener提前导入utils包，使独立推理加载器拒绝包命名空间。该轮没有启动GPU或模型，全部v3/shared4、测试、日志及独立FAIL均保留。新shared5在私有模块内执行绑定的原生helper字节，避免utils包及pyc缓存污染；cost v4桥接保留cause和I/O回执，取消异常保留原类型。新增首次资源发布到独立加载器的集成负控。

新CPU套件一次通过52/58/46/53/18/56，共283项；当前16份core绑定及原始日志前后精确一致。[CPU汇总](../../logs/e180_development_sampling_metadata_integration_20261011/cpu_controls_rollup_v2.json)与[独立源码审查v3](../../logs/e180_development_sampling_metadata_integration_20261011/source_independent_review_v3.json)通过。源码审查v2因审核脚本过宽的版本名归一化误报FAIL，原FAIL与helper保留，新审查只修正精确token比较，没有重跑CPU或改生产源码。

行政guard本轮前阶段实际运行19项一次通过；随后fresh helper仅迁移core版本、路径及审查引用，关键函数字节一致，独立复核转移这19项证据，追加guard实跑0。因此302是283当前生产控制加19项等价转移控制的覆盖总数。[最终行政复核](../../logs/e180_development_sampling_metadata_integration_20261011/administrative_source_review_v3.json)绑定32份当前/历史源码，[最终freeze](../../logs/e180_development_sampling_metadata_integration_20261011/source_freeze_v1.json)保持原预算与300秒TTL。未改E176/E175输入、历史材料或模型。

## 唯一实际链

| 阶段 | 原生执行 / 清理 / 总墙钟 | 所属树RSS峰值 | 结果 |
|---|---:|---:|---|
| metadata准备 | 外层行政0.625秒 | 不作模型内存统计 | 新protocol/request/dispatch写入成功 |
| GPU target | 2.546 / 0 / 2.546秒 | 428,101,632B | RTX4070 SUPER身份检查成功，Job空 |
| 生产wall停止 | 2.015 / 0.031 / 2.046秒 | 32,075,776B | WALL_DEADLINE与清理成功；时长准入拒绝 |
| RSS、preprobe、cold200、complete review/verify | 未调用 | 未测 | 在第一次拒绝后停止 |

原wall准入为2.000秒至2.010秒（2秒加10ms轮询容差），实际execution_elapsed_seconds为2.014999999999418，超过约5ms。cleanup另计0.031秒，不能用总时长替代执行时长或将清理时间从失败测量扣除。原始producer输出NOT_ADMITTED，未写规范wall证明；已有owned_capture与stop_requested、原始stdout/stderr完整保留。

整链行政墙钟6.312秒，进入3阶段，返回码0/0/2；原namespace已消费，没有target/worker重试、续期或扩预算。没有cold200 attempt、数组解码、checkpoint加载或模型forward；shared5资源发布已通过CPU集成检查，真实成本worker尚未验证该路径。target记录按原300秒到期；缺wall/RSS/preprobe证据使当前整体准入为false。

[独立实际终态复核](../../logs/e180_development_sampling_metadata_integration_20261011/actual_terminal_review_v1.json)核对阶段前缀、原始字节、所属PID/create_time和原生Job空状态。root额外只读GPU查询没有所属PID；既有桌面进程未终止，查询时GPU仍有21%利用率和1840MiB使用，不宣称整个GPU空闲。

## 停止计时复核与下一项

[独立计时契约复核](../../logs/e180_development_sampling_metadata_integration_20261011/wall_timing_contract_review_v1.json)在本地Python3.9观察到monotonic使用GetTickCount64、分辨率15.625ms；tiny CPU观察实际15/16ms跳变。该分辨率大于原10ms轮询容差，构成计时量化风险证据；单次观测不能排除调度、扫描或其它耗时，也不能唯一归因。原边界合成复核2.000/2.010通过、2.015拒绝，当前实际FAIL保持。

下一项按[CPU时钟协议](../../logs/e180_development_sampling_metadata_integration_20261011/owned_clock_protocol_v1.json)准备并验证共同高精度时钟：优先原生Windows QPC ticks/frequency、跨进程共同epoch与boot身份、原deadline和STOP/中断事实；不假设Python3.9 perf_counter天然跨进程共用起点。协议尚未实现或派发；原2秒、900秒/200calls、2GiB allocated、8GiB RSS、32MiB导出、2秒清理和300秒TTL保持。先CPU实现和复核，再在未来新目录重新取得完整准入；本轮不追加实际链。

## 对论文的作用

本轮补充可核验的采样执行与资源拒绝证据，为同条件质量/效率比较准备可靠入口。它尚未填补论文的四来源采样成本表；2.015秒是停止检查执行时间，不能写成RK4/50推理耗时。无新生成质量评价、加速或泛化主张，无完整50参考或完整计时，formal margin仍NOT_SET；原VJP科学FAIL及旧完整参考0/2保持。训练NO-GO、优化器更新0、默认不晋升、sealed holdout未读，正式论文正文SHA保持。
