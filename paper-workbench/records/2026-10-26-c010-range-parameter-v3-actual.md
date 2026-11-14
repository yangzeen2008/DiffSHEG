# C-010：W544端点与五标量已归档；参数求导因梯度上下文关闭停止，CPU修复通过

接续[标签元数据误拒绝与CPU修复](2026-10-26-c010-range-live-parameter-direction.md)。用户对修正版有界参数验证回复“继续推进”后，执行一次独立v3实际尝试。**完整1600场、端点归档、原训练标签检查及五标量构造已完成；第一次参数VJP因标量未建图而被拒绝，完成的模型VJP为0、更新0。**108.687秒后受控停止，资源全闭；没有自动重试。已从保存端点复现并修正梯度上下文，CPU16项通过，v4默认关闭、尚未运行。旧失败和scope不改写、不复用。

## 固定范围与来源

[独立运行目录](../../logs/c010_forearm_range_parameter_v3_real_20261025T204925Z)保存本次启用协议、新scope和来源绑定。固定完整W544、第一原开放训练来源`1_wayne_0_16_16`、窗口2120–2123及noise_seed241101。

一次完整60帧自身历史候选与独立参考滚动，前向1600场。标签门前先保存候选/参考端点及生成身份收据，生成后才解析一份原训练目标。随后计划读取五个标量对同一3096个V参数的导数：原始前臂跨段范围辅助量、左臂/右臂段内jerk、右手段内jerk、合并手臂GT测地姿态RMS。

总5600逻辑场、模型VJP最多5次；worker600秒、watchdog660秒、owner720秒，原零更新GPU/内存/输出门保持。完整/DC-only/AC-only负范围梯度方向仅由保存导数作代数读数，不实际应用；λ仍未选。开发和封存标签不读取，旧质量STOP保持。

## 实际状态

| 实际量 | 结果 |
|---|---|
| 完整前向 | reference800+candidate800，共1600场；完整60帧、自身历史/非手臂保护检查通过 |
| 生成归档 | 标签门前保存候选/参考端点及生成收据；与后续带目标的端点包逐元素一致 |
| 原训练目标 | 元数据修复已真实通过，生成后读取1份原训练标签；开发/封存读取0 |
| 标量 | 新范围量、左右臂jerk、右手jerk、姿态RMS均有限并保存，范围π分支余量1.788601rad |
| 参数VJP | 尝试1次，因无grad_fn在引擎前拒绝；完成0次，重算场0，无参数导数文件 |
| 训练/状态 | 更新/参数扰动/优化器0；尚未完成成功路径的终态参数/父模型摘要读回 |
| 时间/资源 | owner108.687秒，Job RSS峰值3002662912字节；worker退出1，watchdog正常结束，Job成员空 |
| 独立收尾 | 原owner/worker精确PID+创建时间身份均不存在，原Job重新打开为not-found错误2 |

[原worker失败](../../logs/c010_forearm_range_parameter_v3_real_20261025T204925Z/actual_run/worker_failure_v1.json)、[生命周期](../../logs/c010_forearm_range_parameter_v3_real_20261025T204925Z/actual_run/lifecycle_v1.json)及[停止交接](../../logs/c010_forearm_range_parameter_v3_real_20261025T204925Z/final_handoff_v1.json)保持失败，无completion或真实参数CPU读回。首次标量值如下，仅为这一训练来源的诊断点，不是新的联合质量评价或相对W32/E9改善比例。

| 标量 | 实际FP32值 |
|---|---:|
| 原始前臂范围辅助量（rad⁴） | 0.073366605 |
| 左臂段内jerk RMS（rad/s³） | 605.399109 |
| 右臂段内jerk RMS（rad/s³） | 562.395447 |
| 右手段内jerk RMS（rad/s³） | 759.037598 |
| 合并手臂GT测地姿态RMS（rad） | 0.280285299 |

## 本次直接原因：损失构造继承了加载器的grad-off上下文

[父模型加载器](../../utils/c010_repeat_parent_loader_v1.py)明确调用`torch.set_grad_enabled(False)`。已有双轨执行器只在自己的滚动块中临时开启候选图，然后恢复调用方的关闭状态。候选端点本身仍有图，own-history检查能通过；但新运行器在返回后直接构造五个标量，没有显式`enable_grad`，所以它们被算成常量。随后`autograd.grad`立即报`element 0 of tensors does not require grad and does not have a grad_fn`，尚未发生参数反向重算。

这是本轮集成代码缺少显式梯度作用域，不是范围损失数值异常、π切口或新的动作质量结论。此前CPU15项运行于默认可求导上下文，没有覆盖真实加载器的grad-off状态；本次明确补上这一新集成缺口，而不是重复旧接口测试。

## 使用实际归档的CPU回归，不重采样

[针对性检查](../../assets/verify_c010_range_grad_context_v1.py)只复用本次[端点/目标归档](../../logs/c010_forearm_range_parameter_v3_real_20261025T204925Z/actual_run/endpoint_observations_v1.npz)，不重新加载模型、运行采样器或打开标签文件。[CPU结果](../../logs/c010_forearm_range_grad_context_CPU_20261026/CPU_result_v1.json)16项通过，1.844秒：

- 模拟真实加载器的关闭模式，精确复现五标量全部不建图；显式开启作用域后五标量全部有grad_fn。
- 五个标量值与实际FP32存档逐项吻合；五个完整端点导数有限，无叶子`.grad`累积或目标梯度。
- 内外梯度上下文均按调用方状态恢复，未初始化CUDA。

此处是5次**CPU端点AD**，不是5次模型VJP；读取既有归档目标数组1份，新的原标签文件读取0。保留[端点导数归档](../../logs/c010_forearm_range_grad_context_CPU_20261026/endpoint_derivatives_v1.npz)以供复用，但不投影、不生成新动作、不用端点方向替代真实参数方向。旧CPU15/7和旧恢复原语未重跑。

## 修正版与交接

新[v4运行器](../../assets/run_c010_forearm_range_parameter_v4.py)只在完整graph_session的局部作用域显式`torch.enable_grad()`，让滚动、损失构造和五次参数求导保持连通；参考轨迹仍沿原no_grad、父参数仍冻结。构造五标量后、任何参数VJP之前，明确检查当前grad模式、候选图及所有标量grad_fn，避免再到反向入口才发现断图。

v4还将新前向与本次已保存的同W544/同source/同noise候选和参考逐元素比较，确认上下文修复不改变前向结果；不新增场调用、模型点、权重或质量阈值。原5600场/五VJP/600秒及资源门保持，终态失败计数增加completed-VJP字段，清楚区别尝试与完成。

[v4交接](../../logs/c010_forearm_range_parameter_runtime_v4_20261026/implementation_handoff_v4.json)绑定显式作用域代码、CPU16、旧CPU15/7和本次失败；[默认v4协议](../../logs/c010_forearm_range_parameter_runtime_v4_20261026/disabled_protocol_v4.json)执行/训练四标志均false。CPU16验证了新损失上下文，不代表已经验证v4真实模型重算、五VJP和前向精确比较路径。

下一仍是**v4一次新的有界参数方向验证**，使用原定一来源/五标量，不再做CPU15/7/16或旧接口检查。停止后未生成新scope、重启GPU或排队训练；本次scope已消费，旧失败不恢复为成功。当前没有真实参数斜率，仍不能判断新约束能否保留减抖收益，原质量STOP保持。
