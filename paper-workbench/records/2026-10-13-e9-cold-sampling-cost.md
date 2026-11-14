# E9真实GPU冷启动窗口：RK4/25与RK4/50成本

日期：2026-10-13；E-249/E-250；D-203；R-2026-10-13-092。

E250实际结果为PASS_COLD_SINGLE_WINDOW_COST_PAIR。固定当前E9、开放条件bank窗口0、四位说话人、batch4、float32[4,34,192]和seed144123，两个独立新CUDA进程按50→25次序各采样一个34帧窗口，没有采样预热、GT prefix、自身历史、平滑、训练或参数更新。

| RK4步数 | 实际模型forward调用 | 原QPC采样秒数 | 全worker CUDA allocated峰值 | generated SHA |
|---:|---:|---:|---:|---|
| 50 | 200 | 6.6927047 | 674907648字节 | f75a609b56f58311c366a35a47be05f050b47ea8a0fcab1fb9d93d425e6138a0 |
| 25 | 100 | 3.2518370 | 674907648字节 | c772578d984c95ce534b8826567cad2ec2c3af71ca4e14b72de26936522e1897 |

本次观察到50/25耗时比2.05813043519709，25步用时减少约51.41%。计时在CUDA同步后的两个真实原QPC端点之间，包含首次采样kernel和forward observer预算检查；加载、完整输入SHA、条件准备、设种子、D2H、参数复核和关闭在计时区间外、整体资源期限内。未重置CUDA allocator峰值；reserved峰值均681574400字节。它是单次冷启动batch窗口实测，不是完整滚动链速度、重复试验均值、置信区间或一般性的两倍加速结论。这里冷启动指新进程中未预热采样器；固定50→25次序，GPU热状态未均衡，未做交叉重复。

## 真实运行与只读复核

RTX 4070 SUPER，实际NVML按GPU-bc4f9c40-f506-4fe8-bb2f-ece2f24edb54取得物理设备并核对名称，CUDA使用相同UUID掩码。Torch2.1.0+cu121、CUDA12.1、cuDNN8801；deterministic开启、TF32关闭。两个worker PID21672/2816，由同一parent33952先以CREATE_SUSPENDED创建、加入原kill-on-close Job后恢复执行，框架及模型在Job内初始化。

两次完整参数和buffer哈希前后均为原encoder SHA 47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5。参数requires_grad=false、grad=None；实际模型forward_pre_hook逐次计数200/100，合计300。输出均为有限float32[4,34,192]。16份原材料raw SHA/id5前后复核，1580份历史原件保持。没有读取sealed输出；默认推理及正式论文正文未修改。

整体42.516秒，parent观察的树RSS峰值1820254208字节。原实验owner900秒、每worker240秒/parent watchdog270秒、共享清理2秒、RSS4GiB、CUDA allocated2GiB、raw export32MiB+reserve1MiB保持。parent连续观察Job成员/RSS/QPC，worker在输入/Tensor/真实forward边界检查相同域与原截止点、STOP及CUDA峰值。RSS与CUDA是明确观察/allocator停止机制，不冒称OS硬VRAM上限。

两个原Popen句柄均有WaitForSingleObject=0、CPython Handle.closed=true、GetHandleInformation返回0/error6；最终Job为空且checked CloseHandle成功，cleanup failure_facts为空。没有把旧model-init-only令牌修改为采样令牌；本实验使用独立明确的300次forward上限，不发行完整reference、长训练或完整滚动采样权限。

## 本次接线负结果

E249第一次实际启动中，parent误读Job成员的rss字段；原helper返回的是rss_bytes。父监控KeyError即停止，结果FAIL、field_calls=0；Job为空、原Popen/Job物理关闭通过。新E250仅修复监控字段并用新目录运行，旧源码/七份失败原件纳入保全，不升级或覆盖旧结果。未为此扩展新的模拟异常套件。

## 与论文的关系及下一项

这为“较少RK4步数能否降低计算量”提供当前E9模型的实测依据。两个不同generated SHA只说明输出发生变化，不能证明质量相当。本轮quality=NOT_EVALUATED、formal=NOT_SET；不依据这一个成本比改默认步数。下一项应冻结完整自身历史25/50链及联合区域质量评分，复核姿态/表情保真、运动幅度和跳变；完整梯度逐参数等价仍0/2，合并反向旧失败不变、训练NO_GO。单窗口成本结果不替代梯度准入或质量结论。

作者自检，independent_review=false。原件：[协议](../../logs/e250_cold_sampling_cost_20261013/protocol_v1.json)、[真实实际结果](../../logs/e250_cold_sampling_cost_20261013/actual_outcome_v1.json)、[50步输出](../../logs/e250_cold_sampling_cost_20261013/generated_50.npy)、[25步输出](../../logs/e250_cold_sampling_cost_20261013/generated_25.npy)、[50步worker](../../logs/e250_cold_sampling_cost_20261013/worker_50_result.json)、[25步worker](../../logs/e250_cold_sampling_cost_20261013/worker_25_result.json)、[E249原失败](../../logs/e249_cold_sampling_cost_20261013/actual_outcome_v1.json)。


工作台update/status/check --strict各一次，退出码0/0/1；27开放/221完成、正文标记0、断链0。strict仅缺致谢与现有开放任务；原stdout/stderr及SHA已保留。生成器未改，总览下一项按当前成本证据校正，八份文档最终绑定；正式正文保持原SHA。
