# C-010 零更新内存归因：LMDB映射驻留形成约9.10 GiB的RSS增量

2026-11-06。接续v4配对的12 GiB RSS STOP，本轮只做一次有界只读训练缓存复现，未加载模型、优化器或追加训练，不改变原RSS门槛。

## 最小实测与方法

[独立探针](../../assets/probe_c010_lmdb_rss_attribution_v1.py)沿原epoch10的seed620935，用当前Torch生成38468窗相同定义的随机顺序（摘要0c3fb859d98f437755e931ba1943119473997c03ba8d4afb7cfd123172aa1c49）。逐项readonly事务、txn.get返回bytes；读取全部38468条原始训练LMDB记录，复制原始值共9764332440字节。另有1次buffers=True的首记录查询，仅用于确定所选映射地址。没有解包pickle、读取HuBERT文件、构造模型、前向、反向／VJP、参数更新、生成或新评分。

这是真实研究缓存读取，不能写成“载荷读取0”。读取的原始记录包含打包字段，本轮不解释或重算字段。文件大小9770000384字节，前后大小／mtime相同；readonly且lock=False，无数据库写入，未重新计算整文件哈希。

探针安装实际v4 IO、空模型／标签许可、唯一所选LMDB读取许可，CUDA_VISIBLE_DEVICES为空，CUDA未初始化；正式训练入口仍默认关闭。总180秒、worker150秒、清理15秒，沿用16 GiB启动可用主存门、4 GiB运行可用门和12 GiB所属树RSS上限，输出64 MiB。没有正式训练permit、自动重试或队列。

驻留页由[Windows适配](../../assets/c010_windows_mapped_residency_v1.py)在当前进程内查询：从只读value buffer识别allocation base，GetMappedFileNameW确认选定data.mdb，随后使用[QueryWorkingSetEx](https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-queryworkingsetex)逐页读取Valid／Shared位；[位布局](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-psapi_working_set_ex_block)与[MBI结构](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-memory_basic_information)按官方定义，指针／结构大小及偏移断言通过，4 KiB页大小另与本机mmap.PAGESIZE核对。以所选文件长度覆盖2385254页，不将VirtualQuery的某个region大小或memory_maps字段误当实际驻留量。

每次保存查询前后RSS、private commit和USS，页查询是约1秒的区间测量而非原子快照；探针期间没有并发训练。Windows private commit和USS单列，两者不等同于Python堆或RSS，也不用于替换原资源门。

## 实际结果

[完整owner回执](../../logs/c010_lmdb_rss_attribution_20261106_v1/owner_result_v1.json)为PASS_ZERO_UPDATE_LMDB_ATTRIBUTION：15.812秒，所属树采样RSS峰约9.515 GiB，3个记录身份均退出，清理错误为空，IO拒绝0，模型／更新／反向／新评分均0。

下表使用各快照查询后的进程值，GiB：

| 位置 | 记录读取数 | 进程RSS | 所选LMDB驻留 | private commit | USS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 导入及顺序准备后 | 0 | 0.371 | 尚未映射 | 1.048 | 0.225 |
| 打开LMDB后 | 0 | 0.371 | 0.00025 | 1.065 | 0.225 |
| 同旧停止前访问量 | 35968 | 8.879 | 8.508 | 1.065 | 0.256 |
| 完整首轮读取后 | 38468 | 9.470 | 9.099 | 1.065 | 0.256 |
| 关闭本探针LMDB映射后 | 38468 | 0.371 | 所选映射已消失 | 1.048 | 0.226 |

完整读取后，所选映射2385247页驻留，9769971712字节；这些有效页的Shared位均为1，表示可共享，不表示当前已有多个训练进程共同映射。关闭这个只读环境后，RSS减少同量级约9.099 GiB，私有提交回到打开前水平；没有清空系统缓存、修剪其它进程工作集或更改系统设置。

因此，在这次数据通路复现中，RSS增长由所选LMDB文件映射驻留直接解释，未出现同量级私有内存增长。原训练停止前同样本访问量下，此单一数据映射已约8.508 GiB，会显著挤占12 GiB总预算中其它状态的余量。

## 可以与不能归因的部分

这使长期持有训练LMDB映射成为当前首要内存干预方向，证据不再只是“文件很大”的猜测。它没有复现模型／Adam／HuBERT／反向及监护子进程的实际内存成本；不能补造旧停止瞬间的分类时序、排除其它留存，或声称旧12 GiB越限完全由唯一因素构成。此次原始LMDB扫描也不等于完整Dataset输出或训练时内存峰值。

## 下一步只选一个候选

值得验证的方向是**有界持有只读LMDB映射，在固定访问块边界关闭并重开**。保持原样本顺序、bytes和后续浮点变换；归档Dataset使用readonly txn.get返回独立bytes，再从解包数组copy构造输出，这为在不持有活动事务的边界释放映射提供了源码依据，但尚未完成实际候选实现／等价性／内存验证。

下一应做一次零更新的原读法／候选读法内容与顺序一致性及RSS对照，选择一个事前固定块长，不作调参搜索；通过后再接入默认关闭的独立执行器。不能仅因关闭映射后RSS下降就提前宣称训练会过门或模型质量改善。不放宽12 GiB上限，不用USS替代RSS，不追加训练，不从旧140更新的不完整状态续跑，也不重复已完成的兼容／接口／模型恢复检查。
