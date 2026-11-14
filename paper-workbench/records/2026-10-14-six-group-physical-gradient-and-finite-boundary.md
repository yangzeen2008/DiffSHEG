# 六组物理梯度与真实有限步边界

R-2026-10-14-033 / E-301 / D-251 / C-049，2026-10-14。**补齐五组完整实际参数梯度、复用右手指；六组固定导数核对32/36通过，最近点提案和有限试跑按原门未启动。** 4项失配呈h²截断误差模式，事后外推仅诊断，不替代原核对。既有条带在完整参考下仍有有限越界，梯度修复不能替代真实输出验收。

## 新增的实际证据

同E9、实际B1、Scott/seed144123/cold四窗60提交帧、原RK4/50与隔离Double。使用E300已校对可执行AST的完整源码参考，保留当前条件及模型生成历史依赖；原训练/默认推理源码保持。新增左臂、左手指、右臂、嘴颌及其他脸五参数VJP，右手指直接复用E300已冻结地图，未重复它的GPU回传。各552参数/156042224坐标，新五图6.242GB完整导出；CPU复核六图936253344坐标、命名digest/分支范数/未连接零值及三张完整单位方向。只覆盖六组完整支持，没有10帧块的参数梯度。

普通800、检查点800、五回传各800，共5600次joint/audio/expression/gesture实际求值。44保存数组包含原13归档数组、普通/检查点各13数组和五输出cotangent；全部窗口、提交、生成前缀及掩码与E300原前向逐值一致。首窗Float32全零空前缀保持原语义，后续生成前缀/状态Double；内部前缀图标志[False,True,True,True]。五组输出梯度与CPU完整物理定义一致，78个已有真实参数点/组能量与独立SciPy/NumPy实现一致。

## 原固定导数门保持

仍用三张原156M单位参数方向，已保存±1e-4/±5e-5实际网络输出，未新增参数微扰、挑h或放宽abs1e-7+rel1e-4×|完整梯度配对|。

| 完整60帧活动组 | 原固定双尺度检查 |
|---|---:|
| left_arm | 5/6 |
| left_fingers | 4/6 |
| right_arm | 5/6 |
| right_fingers | 6/6 |
| mouth_jaw | 6/6 |
| other_face | 6/6 |

| 组 | 方向 | 分辨率 | 完整参考配对 | 真实微扰导数 | 绝对误差 / 原容差 |
|---|---|---|---:|---:|---:|
| left_arm | B1_activity | h | 2.22804501 | 2.227793332 | 0.000251678 / 0.000222905 |
| left_fingers | B1_activity | h | -0.04458262935 | -0.04453580716 | 4.68222e-05 / 4.55826e-06 |
| left_fingers | B1_activity | half_h | -0.04458262935 | -0.0445709242 | 1.17052e-05 / 4.55826e-06 |
| right_arm | B1_activity | h | 0.6450889167 | 0.6452414796 | 0.000152563 / 6.46089e-05 |

4项都属于B1_activity方向。左臂、左手指及右臂coarse/fine误差比分别约4.000043、4.000134、4.000218。事后Richardson组合(4D_half−D_h)/3与完整参考配对差约8.98e-10、5.23e-10及2.78e-9，支持二阶中心差分截断这一解释；没有第三尺度或误差上界，不能把事后外推当新准入门。原32/36未解决状态和E299另外4个质量尺度配对失败均保留，两者不是同一组检查。

![固定双尺度六组核对](../../logs/e301_multigroup_physical_20261014/six_group_derivative_checks_v1.png)

## 校准参考下的有限余项

从既有CFM、联合和单条带位移全文件重新求配对，共468126672位移坐标；原活动配对/位移范数完全复现。将相对原反向图的剩余分解为一阶契约错配和相对完整参考的余项，恒等式误差不超过1.74e-18；没有新位移或输出插值。

| 既有位移 | 完整参考一阶增量 | 实测有限增量 | 相对完整参考的余项 |
|---|---:|---:|---:|
| CFM | 0.01819012633 | 0.0293875094 | 0.01119738307 |
| joint | 0.01817937885 | 0.02936026583 | 0.01118088698 |
| single_strip | 0.01011282341 | 0.01312127664 | 0.003008453226 |

右手指允许增量上界0.0111104435472。CFM/联合在完整参考下的一阶项已越上界；旧条带的一阶项0.0101128234在界内，实测0.0131212766仍越界，相对完整参考余项0.0030084532。它们是已见有限位移的观测，不能当整段Hessian上界、下一步保护epsilon或缩步比例。原候选全部STOP；本例完整参考已在三方向校准，未宣称所有参数方向的独立数值验证。

![旧有限点的一阶预测与实测](../../logs/e301_multigroup_physical_20261014/true_reference_finite_remainders_v1.png)

## 具体多组实现及未启动原因

新实现[六组最近点程序](../../assets/propose_e301_six_full_group_r2.py)，沿用源Adam联合位移u及原0.125配方，求½‖v−u‖²最小、同时满足六个full活动双侧条带。3^6=729活跃集合是数学求解步骤，不是有限候选/权重/步长搜索。正范数仅作数值条件化；每解须有预定primal/dual/互补KKT证据，再对完整保存坐标复核，且原CFM及联合反向图配对严格下降、位移非零。原Adam m/v与1510计数不提交；计算容差不放宽科学质量门。

规则及源码在新梯度结果前冻结；CPU审查资源修复后，仅变更报告/路径元数据，六区间、求解法、门、配方和scale1不变。它要求六组36核对全通过，当前缺4，故[显式未启动事实](../../logs/e301_multigroup_physical_20261014/projection_not_started_v1.json)保存。没有consumed、候选位移、KKT实测或有限输出；代码仅编译，不把未执行原生actor称验收通过。拟议[唯一1600调用有限执行器](../../assets/probe_e301_six_full_finite_v1.py)及CPU173指标/42活动区复核实现也只写入、编译，未生成可运行协议/启动任务。

下一是[嵌套分辨率诊断与有限准入设计](2026-10-14-multigroup-nearest-point-and-resolution-design.md)，先建立数值导数的误差控制，再考虑唯一scale1真实有限点。六full一阶约束不提供全部42区的有限保护；最后仍用原173指标对同B1/归档CFM零容差比较，任何退化停止。此次无新质量通过、全空间可行性或泛化主张，论文增补独立保存为[六组与有限边界稿](../../article/six_group_gradient_and_finite_boundary_2026-10-14.md)。

## 成本、资源及修复边界

GPU父611.375秒，HostRSS峰4.451GiB、CUDA allocated峰2.616GiB；20分钟owner/18分钟worker、Host8GiB/CUDA6GiB/8GiB新图预算内。实际exit0/errors空，source/8buffer对象字节及模式/RNG保持，Job为空且Job/Popen handle关闭，CPU再次确认原worker停止。新优化器/源权重更新0，累计学习仍6；不读sealed或改默认精度。

第一次CPU审查在全地图循环触发固定资源预算，未导出峰值/耗时细分，保留[失败事实](../../logs/e301_multigroup_physical_20261014/CPU_review_failure_v1.json)及源码/冻结计划。r2将三张方向内存映射改为逐参数文件流，求和次序、全部坐标/36门/240秒及2GiB预算保持；GPU不重跑。r2 CPU38.969秒、峰0.568GiB通过资源检查；科学结论仍为32/36未解决。同作者复核，不是独立研究者确认。

证据：[实际协议](../../logs/e301_multigroup_physical_20261014/protocol_v1.json)、[准备审查](../../logs/e301_multigroup_physical_20261014/prepared_CPU_review_v1.json)、[原生终态](../../logs/e301_multigroup_physical_20261014/actual_outcome_v1.json)、[原CPU计划](../../logs/e301_multigroup_physical_20261014/CPU_review_plan_v1.json)、[流式r2计划](../../logs/e301_multigroup_physical_20261014/CPU_review_plan_r2.json)、[六完整地图复核](../../logs/e301_multigroup_physical_20261014/author_review_r2.json)、[事后分辨率分析](../../logs/e301_multigroup_physical_20261014/resolution_diagnostic_v1.json)、[旧有限分解](../../logs/e301_multigroup_physical_20261014/finite_remainder_review_v1.json)、[原投影冻结计划](../../logs/e301_six_full_group_projection_20261014/offline_plan_v1.json)、[报告路径r2计划](../../logs/e301_six_full_group_projection_20261014_r2/offline_plan_v1.json)、[实际执行器](../../assets/probe_e301_multigroup_physical_v1.py)、[流式审查](../../assets/audit_e301_multigroup_physical_r2.py)。
