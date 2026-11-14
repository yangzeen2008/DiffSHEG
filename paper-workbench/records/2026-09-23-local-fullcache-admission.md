# R-2026-09-23-004：完整缓存下载与本地五轮准入准备

## 2026-09-24 续传修复

9 月 23 日下载在 02:10 后不再更新，进程退出，02:13 准入流程以 `Download progress stale` 停止；当时没有启动预检、smoke 或训练。没有完整退出日志，不能断言该次退出根因。9 月 24 日重新确认相同数据实例、缓存路径及无训练进程后续传，保留已完成载荷与 LMDB 的 4,927,258,624 字节断点。

下载器将整份 LMDB 的 SFTP 预读取替换为 **256 MiB 有界 SSH 字节流**，每段独立连接、4 MiB 读取缓冲；最多三次网络错误重试。保留源文件大小/时间戳检查与最终整文件 SHA-256，不修改远端文件。小文件重试不重复累计已校验进度，新增持久化传输事件与失败日志。原下载进程单核 CPU 接近满载、约 3.7 GB 内存是此前观测，不等价于已经证明所有减速均由预读取引起。

首两段各约 11 秒（约 24 MB/s），只是局部测量，不保证全程速度。新增精确字节数、截断续传、额外数据拒绝、路径逃逸测试，全部回归 **110 项通过**。训练源码指纹仍为 `9cd16bb385e69d26db4c800ad66341318741c4388e51b2e5bed873b53a3c4cfb`，未改模型、损失或超参数。

**21:10 完整下载通过**：43,101 个文件、30,884,716,979 字节全部核验一致，缓存从 staging 原子重命名到正式目录。此轮补传 4,906,169,472 字节，下载阶段 198.922 秒，平均约 24.66 MB/s（包含旧文件重新哈希）；没有远端写入。21:11 已进入完整缓存预检。[完成收据](../../bvh_output/root_motion_validation/local_v5_probe/full_cache_download_complete.json)中的清单 SHA 为 `f74efc096bfbca19432fd141b20e4b227f6bea2f036c907568bf3f55e603460a`。

**21:12 五轮试训已实际启动**：完整 train/val 计数 38,468/4,609、绑定与抽样数值检查通过；单进程和两个 Windows 子进程各读取三批通过。smoke 完成一次有效更新、8 个纯推理样本及 checkpoint 回读/有限值检查，独立试训未加载 smoke 权重。实验 `beat_FM_aa_principal_v5_temporalA_local_pilot_v1` 于 21:12:05 开训，首轮已确认完成 50 个微批次（25 次有效更新），日志 final_loss 从前 25 微批次均值 2177.92 降至后 25 微批次均值 1639.35；这不是验证指标或自然度结论。GPU 快照 95%，整卡显存 10147/12282 MiB，包含桌面/其他应用。仍只训练五轮，完成后需独立质量审计，不自动延长。

- [完整预检结果](../../bvh_output/root_motion_validation/local_v5_probe/full_cache_preflight.json)
- [完整模型 smoke 结果](../../bvh_output/root_motion_validation/local_v5_probe/full_cache_smoke.json)
- [实际开训收据](../../bvh_output/root_motion_validation/local_v5_probe/local_pilot_started.json)
- [本地训练日志](../../logs/local_v5_run.log)

旧失败流程收据保留为 `local_pipeline_status_failed_20260923.json`，确认没有对应训练目录和活动流程后重新启动一次性准入等待。该流程仍有一小时等待上限和三分钟无进展保护，不会自动恢复或延长训练。实时结果以如下证据与活动进程为准，不将本段快照当作训练成功：

- [实时准入状态](../../bvh_output/root_motion_validation/local_v5_probe/local_pipeline_status.json)
- [传输事件](../../bvh_output/root_motion_validation/local_v5_probe/full_cache_transfer_events.jsonl)
- [传输边界测试](../../tests/regression/cache_transfer_checks.py)

## 当前状态（记录时快照）

**正式训练尚未开始。**已核实无卡服务器上的新版缓存，完整 train/val 训练载荷正在断点下载；一次性本地准入流程处于 `WAITING_FOR_VERIFIED_DOWNLOAD`。下载、数据预检与 smoke 全部通过后，才启动独立五轮 pilot。下载进度会继续变化，以链接的 JSON 与真实进程为准，不把本记录快照当实时状态。

- [下载进度](../../bvh_output/root_motion_validation/local_v5_probe/full_cache_download_progress.json)
- [一次性本地流程状态](../../bvh_output/root_motion_validation/local_v5_probe/local_pipeline_status.json)
- 计划实验：`beat_FM_aa_principal_v5_temporalA_local_pilot_v1`，仅 5 epochs，禁止自动恢复、重复启动或扩大至 20/500 epochs。
- 本轮未在服务器训练，没有启停服务器，没有删除无关数据。

## 数据准备

服务器仍为原数据实例，新缓存 `beat_4english_15_141_sync_v3_principal_v4` 约 32 GiB，未发现训练/缓存构建任务。只下载训练真正需要的 train/val LMDB、HuBERT、时间轴/运动/统计清单和归一化参数，共 **43,101 个文件、30,884,716,979 bytes（28.764 GiB）**。不重复下载源 BVH/WAV/原始表情文件，也不在服务器打包落盘。

本地启动时约有 222.74 GiB 可用空间，足够载荷与检查点余量。每个源文件已计算 SHA-256，统计及 motion/HuBERT 绑定与此前本地小包逐项核对。下载先落到独立 `.incoming-local` 目录；只有全部文件大小/哈希通过后才重命名为实际缓存目录并写完成标记。因此半套缓存不能触发训练或自动重建。

初版逐文件读取被小文件往返延迟拖慢，已保留完成文件及大文件断点，改为小文件分组 tar 流、LMDB 字节续传。之后发生一次 SSH rekey 协商超时；未丢弃已校验文件，改用独立的有界流连接，未禁用重新协商或更改认证安全设置。记录时恢复下载进程已持续产生新进度，约 8.1 GB 已完成逐文件校验；不据此承诺剩余时长。

传输完成只代表载荷完整，不替代本地 Dataset/多进程/GPU 准入。训练仍需加载完整 38,468 个 train、4,609 个 val 窗口，核验统计和缓存 ID。

## 本地容量测试

完整约 1.56 亿参数的候选 A 模型，FP32，固定有效 batch=256，每种配置做两次优化器更新；使用重复的真实小包样本，只衡量计算/显存容量，不是完整数据加载或质量测试。

| 微批次 | 累积次数 | 峰值已分配显存 MiB | 第二次有效批次更新 s |
|---|---:|---:|---:|
| 32 | 8 | 3632.77 | 1.585 |
| 64 | 4 | 4844.17 | 0.900 |
| 128 | 2 | 7234.17 | 0.657 |

均数值有限，没有触发 OOM。为 Windows 桌面和用户应用保留余量，没有继续尝试 256 微批次。选择 **128×2=256** 作为待完整数据预检的配置；workers=2，正式加载性能仍须验证。峰值 reserved 为 7942 MiB，不能把 PyTorch allocated 当整卡总占用。

计划保留原 lr=0.0002、每轮 151 次优化器更新，共五轮 755 次。128 微批次每轮有 301 次读取，所以 checkpoint 的 `total_it` 预计五轮为 1505，它统计的是微批次，**不能误判为做了 1505 次优化器更新**。

## 启动前补充修复

### 1. 梯度累积末尾按样本数加权

原代码将每个微批次均值除以微批次数。若一组包含大小不同的微批次，小批次样本会被过度加权。现使用“组内样本总数 / 当前微批次样本数”作除数。

例如最后 68 个样本按 32/32/4 分组时，应按 32:32:4 合并，而不是三组等权。新增测试证实梯度与一次性计算 68 样本均值一致，16/32/64/128/256 五种微批次都保持每轮 151 次更新。

当前选择的 128×2，在此数据量下最后一组仅一个 68 样本微批次，原处理本就等价；修复主要避免换成 64/32 等配置时出错。此前单批次训练和配对短训结果不受影响。

checkpoint 新增 `gradient_accumulation_weighting=sample_mean_v1`。多步累积恢复时拒绝没有该绑定的旧配置，避免悄悄改变训练口径。motion cache 版本不变；v4 模型推理仍可用，不能作为 v5 同实验续训。

### 2. Windows 多进程 LMDB 读取

原 Dataset 保留不能序列化的 LMDB Environment，Windows spawn worker 会失败。现在序列化时只去掉句柄，保留路径；各进程惰性打开自己的只读句柄。Linux fork 也检测 PID，避免继续使用继承句柄。不关闭父进程正在使用的句柄，不改数据载荷。

新增真实 `multiprocessing_context='spawn'` DataLoader 测试：工作进程结果与主进程一致，worker 退出后父进程仍可读取；另有 pickle/重新打开检查。**106 项回归全部通过。**

发现该问题时，曾停止尚在等下载、没有启动训练的旧流程；旧状态文件已保留为 `local_pipeline_status_pre_windows_fix.json`。修复验证后重新接回一次性流程，下载未因此停止。

## 自动推进边界

一次性本地进程按以下顺序执行，不是新建的周期自动任务：

1. 等待完整下载成功标记；超过一小时或下载进度超过三分钟未更新则停止，不启动训练。
2. `preflight`：核验完整计数、统计/缓存绑定和样本；测试 workers=0/2 的真实 128 样本加载。
3. `smoke`：全新模型，两次 128 微批次累积成一次更新；8 个无真实前缀样本的纯 ODE 采样；保存/回读单个 `smoke_only.tar`，核验参数、优化器数值与配置。它不是可直接续训的 pilot。
4. `run`：重新初始化独立模型，完整训练集 5 epochs。每轮沿用 512 个验证窗口及 64 个首窗样本检查；最终仍需原 100 窗口纯输出质量准入，不能把训练条件验证当部署质量。

任何阶段失败、已存在实验目录/日志、代码指纹变化都会阻断后续。不会覆盖旧实验、自动恢复失败训练、自动关服务器或增加训练轮数。流程完成状态仅为 `PILOT_PROCESS_FINISHED_PENDING_QUALITY_AUDIT`，不是质量通过。

## 入口与证据

- [源文件校验清单](../../bvh_output/root_motion_validation/local_v5_probe/full_cache_inventory.json)
- [批次容量测量](../../bvh_output/root_motion_validation/local_v5_probe/batch_capacity.json)
- [断点下载器](../../assets/download_local_training_cache.py)
- [本地准入入口](../../assets/local_v5_pilot.py)
- [一次性流程](../../assets/local_v5_pipeline.py)
- [末尾累积测试](../../tests/regression/accumulation_tail_checks.py)
- [Windows 子进程测试](../../tests/regression/windows_loader_checks.py)
