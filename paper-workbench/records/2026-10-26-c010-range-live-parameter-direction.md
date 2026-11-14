# C-010：live损失CPU15项通过；真实参数验证在1600场后的标签元数据门停止，已修复未重跑

接续[固定12维约束定义](2026-10-26-c010-forearm-cross-range-design.md)。本轮实现同一统计的可微端点数学，新增CPU15项通过；随后按用户对明确“完整滚动零更新参数方向验证”的回复执行一次实际尝试。**完整前向1600场后，标签绑定的整字典比较错误导致有效来源误拒绝；实际模型VJP0、标签载荷解析0、参数更新0。**111.313秒后停止，资源已关闭；没有取得参数方向结果，也没有训练/自动重试。旧失败保留，元数据修复CPU7项通过，v3默认关闭且尚未运行。

## 唯一固定范围

[本次目录](../../logs/c010_forearm_range_parameter_real_20261025T203944Z)包含新单次scope和启用协议。固定完整W544端点、第一原开放训练来源`1_wayne_0_16_16`（窗口2120–2123）、原固定noise_seed。一次完整60帧候选自身历史/独立参考滚动，正常生成后才读取该训练目标。

计划读取五个固定标量对同一3096个V参数的导数：前臂范围原始辅助量、左臂/右臂段内自身jerk、右手段内jerk、合并手臂GT测地姿态RMS。5600逻辑场硬上限：1600前向、最多5×800候选重算；模型VJP最多5次，参数更新/优化器0。worker600秒、watchdog660秒、owner720秒，沿原零更新档RSS8GiB/GPU allocated6GiB/reserved8GiB、空闲GPU9GiB/主存12GiB等数值门，不自动重试/延长。实际只到1600场，未消费其余4000场/VJP预算。

完整/DC-only/AC-only负范围梯度方向只在保存的导数数组上做代数读数，按各自参数L2归一化；不创建或执行三个新参数候选，不选择系数λ。它们只描述本点一阶冲突，不能替代有限学习或原质量门。

## 新损失的CPU证据

[live损失](../../utils/c010_forearm_cross_range_torch_v1.py)与原NumPy版保持同一两前臂×六段对、原帧对权重和rad⁴原始辅助量。复用原物理转换叶函数，目标只为损失侧常量，不将目标/GT历史送入生成条件。

[新CPU验证](../../logs/c010_forearm_range_live_CPU_20261026/CPU_result_v1.json)15项通过，约1.984秒；仅覆盖新损失组合，不重复旧接口/恢复检查：两份旧训练端点的12维特征/原始损失对照、端点导数有限性、六个前臂AA坐标的直接支持、固定1e-5有限差分、π分支余量、FP32数值，以及静止单元的有限零极限。新端点AD3次，4份数值有限差分扰动，不是模型生成/参数候选；真实模型/GPU/模型VJP/训练/标签读取0。

准备运行协议时，首次v1把observable列表写成tuple，JSON回读后成为list，精确协议检查在模型/进程启动前拒绝；[该准备失败](../../logs/c010_forearm_range_parameter_runtime_20261026/preparation_failure_v1.json)、v1源和关闭协议保留。另立[v2运行器](../../assets/run_c010_forearm_range_parameter_v2.py)使用JSON稳定类型，默认模板仍关闭。本次实际scope独立，不复用旧失败。

## 实际状态

| 实际量 | 结果 |
|---|---|
| W544完整前向 | reference800+candidate800，共1600场 |
| 可微/历史检查 | 依照冻结源码次序，完整生成计数及`_verify_rollout`检查通过后才到失败的标签门 |
| 模型VJP / 训练 | 0次 / 0更新，无参数扰动或优化器 |
| 标签 | 目标文件字节已哈希，标签载荷未解析（0）；开发/封存读取0 |
| 结果产物 | 未取得五标量/参数导数，未完成终态模型状态摘要读回；本版在标签门后才保存端点，因此也没有可复用端点数组 |
| 时间/资源 | owner111.313秒，Job RSS峰值2866757632字节；worker退出1，watchdog正常结束，Job成员空 |
| 独立收尾 | 精确owner/worker PID+创建时间身份均消失，原Job重新打开为not-found错误2 |

[原worker失败](../../logs/c010_forearm_range_parameter_real_20261025T203944Z/actual_run/worker_failure_v1.json)、[生命周期](../../logs/c010_forearm_range_parameter_real_20261025T203944Z/actual_run/lifecycle_v1.json)和[停止交接](../../logs/c010_forearm_range_parameter_real_20261025T203944Z/final_handoff_v1.json)保持失败；没有completion或CPU参数读回，不能将这次前向成功写为参数方向验证成功。

## 根因与修复边界

原绑定含`path/bytes/sha256/identity`四个字段，通用`file_binding`只返回前三项。v2在完整滚动之后比较`file_binding(path)==label_binding`，必然把有效的额外identity误认为文件身份不一致。这是本轮代码的元数据比较错误，不是模型、范围目标或训练来源失效。

对原冻结source/label作CPU回读，身份完全相同，三字段文件摘要也精确相同。新增[明确分离身份与文件绑定的函数](../../utils/c010_forearm_range_label_contract_v1.py)：先严格校验四字段元数据及source/actual条件身份，再以三字段核心核验文件字节；不删除身份检查，不放宽标签角色或哈希。

[针对性CPU回归](../../logs/c010_forearm_range_label_repair_20261026/CPU_result_v1.json)7项通过：重现原误拒绝；原冻结来源通过修正检查；错哈希、实际seed交换、source窗口交换、缺identity、附加payload字段均拒绝。仅哈希既有训练标签字节，未解析目标、新建模型/进程或采样。这里的元数据回读通过不回填原运行成功，也不算模型VJP结果。

新[v3运行器](../../assets/run_c010_forearm_range_parameter_v3.py)在任何模型/资源/子进程之前检查元数据结构与source身份，生成后再核验三字段文件身份并解析目标；完整生成后先落盘端点和身份收据，再进入标签门，以免后续损失阶段失败时丢失全部前向证据。原物理损失、W544、来源、5600场/五VJP/600秒及所有资源门不变。[v3交接](../../logs/c010_forearm_range_parameter_runtime_v3_20261026/implementation_handoff_v3.json)绑定CPU15、CPU7、修复代码及旧失败；**CPU7只覆盖这次元数据回归，不覆盖尚未运行的v3五VJP和新归档路径。**

## 当前交接

下一仍是**修正版一次新的有界W544参数方向验证**，沿本次已确定的一来源/五标量，不重新做旧接口、CPU15或其他研究。原scope已消费，不复用、不恢复旧失败或自动重试。停止后没有生成新scope、重启GPU、更新参数或追加训练。

当前还不能回答“新约束能否保住已有减抖收益”：没有真实参数余切与指标斜率，就没有参数域支持或冲突结论。[修正版默认协议](../../logs/c010_forearm_range_parameter_runtime_v3_20261026/disabled_protocol_v3.json)四执行/训练标志均false、无队列，原质量STOP保持。
