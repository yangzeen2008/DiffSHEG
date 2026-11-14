# 真实参数微扰与停止梯度契约

R-2026-10-14-031 / E-299 / D-249 / C-047，2026-10-14。**两个参数方向的真实活动导数与原VJP配对相差约5%，且4个质量导数未过尺度一致性，物理导数契约未准入。** 实际10400次原网络求值、13个临时点及完整指标完成；数值矩阵虽有零下降余量证书，不能当真实全参数不可行结论。原训练源码保持，真实前向条件依赖参考图仅编译、未运行。

## 完整真实方向与固定微扰

复用原CFM+0.125中心化B1的源Adam提案、B1活动VJP和B1中心化VJP，各552参数/156042224坐标。仅归一化成数值方向，不重算源Adam或调loss权重。三方向完整Gram特征值0.800157/1.000410/1.199433，相互独立；完整导出三张1.25GB图，源内容保持。

看新结果前固定±1e-4/±5e-5两中心分辨率、同E9/实际B1/Scott/seed144123/原RK4/50，以及173完整质量行。起点加12微扰共13个实际点，各800 joint/audio/expression/gesture求值，共10400；每点源参数/8buffer对象和字节、RNG/mode恢复，起点60帧及173指标与归档完全相同。这里是数值求导，不是autograd JVP、候选步长筛选或学习。

## 物理活动配对出现失配

| 完整真实参数方向 | 原VJP配对 | h数值导数 | h/2数值导数 | h/2相对原VJP差 |
|---|---:|---:|---:|---:|
| 源Adam联合单位方向 | 0.0360033676 | 0.0341310727 | 0.0341310726 | -5.20033% |
| 原活动VJP单位方向 | 3.9916768509 | 3.9918189217 | 3.9918503017 | +0.00435% |
| 原中心化VJP单位方向 | 0.7958712368 | 0.8369383542 | 0.8369365563 | +5.15979% |

两条方向在h和h/2下都超出预定abs1e-7/rel1e-4的活动导数核对容差；活动法向两尺度通过。独立SciPy原旋转/有序帧对能量13值与原CPU指标最大差1.39e-17，归档原输出cotangent/VJP/Adam文件未变，不因本结果把旧内部数值等价改写成失败。

源FM-x0路径[transformer.py原799行](../../models/transformer.py)有expr_cond=(expression−t×exp_field).detach()；实际配置fm_expression_condition=x0、fm_prefix_condition=true。停止梯度保留前向值但切断反向依赖。完整468126672单位坐标分支复核显示：原活动方向表情分支74421299坐标全0，源Adam/中心化方向的表情平方范数份额38.49%/61.19%。该分布与参数真扰动改变表情条件、原图反向漏过该路径一致；尚未做真实移除截断的梯度对照，不能锁定唯一原因或直接改原训练政策。

现行解释须区分原反向图aₛ和监测函数真导数a。在可微处，ΔP−aₛ·v=(a−aₛ)·v+R_forward(v)。此前E296/E298的残差数字和有限质量失败都保持，但“全部剩余由非线性造成”的解释不充分。按本轮数值导数对联合/条带方向估计，一阶错配均约−0.001，仍不能解释全部越界；[两尺度分解](../../logs/e299_quality_directions_20261014/residual_interpretation_review_v1.json)只是局部估计，不是全梯度或曲率界。下一优先查物理梯度契约，再讨论多组/非线性，而不是按旧残差缩步。

## 完整质量数值矩阵未准入

13×173=2249个指标值，2×173×3=1038方向导数，519尺度配对有4项未达到原abs1e-7/rel1e-3收敛要求；不放宽容差、不删除这些行或另挑h。

| 未通过尺度配对的指标 | 方向 | h导数 | h/2导数 |
|---|---|---:|---:|
| amplitude_absolute_error/block/40:50/gesture_pairwise_rms_radians/left_fingers | B1_activity | -0.0835028871 | -0.0833613937 |
| component_mse/gesture_jerk/interior/all | B1_activity | -7786.4281 | -7813.57075 |
| component_mse/gesture_jerk/seam/left_arm | B1_activity | -645357.749 | -644080.065 |
| component_mse/gesture_pose/seam/left_arm | B1_activity | 0.144598325 | 0.144417301 |

两分辨率均构建173质量不增和两原反向图下降条件的齐次LP，正数行规范化只改变条件数；盒约束用于方向可行性，不定义训练步长。highs-ds/highs-ipm两算法均得共同余量0，纯文件math.fsum全1038条复算误差0、完整原始不等式通过，数值矩阵对偶余量上界9.26e-16至2.70e-15。主要数值证书涉及其他脸min范围、40:50块其他脸活动、10:20块左臂活动。四个导数未稳定、两活动配对失配，最终NUMERICAL_QUALITY_DIRECTIONS_UNRESOLVED；只保留有限矩阵条件证据，不声明全部156M空间或实际CFM loss共同下降无解。

三个活动方向的局部二阶差分有实测值，但没有混合项或整段路径的Hessian上界。旧2R/‖v‖²还受一阶契约错配影响，不能当下一位移的曲率上界。

## 源码参考与后续真实边界

已从实际模型源码生成[完整条件物理参考模块](../../assets/diagnostic_transformer_forward_condition_reference_e299_v1.py)，只移除FM-x0表情条件这一处detach，其余可执行AST逐项相同；已编译，无模型实例/GPU/梯度执行。原models/transformer.py、训练器和默认推理不改，GT固定部分及DDPM/velocity分支保持。[源码审查](../../logs/e299_quality_directions_20261014/full_forward_reference_prepared_v1.json)不等同实际前向parity或梯度修复通过，也没有准备新的可启动owned协议。

下一真实检查应固定同E9/B1/输入/seed，比较参考与原图全部真实输出，并取得参考完整物理活动VJP核对三方向微扰。只有前向parity和真物理导数契约通过，才将它用于约束；原CFM的停止梯度训练策略作为另一个契约保持。多组参数梯度、非线性上界、位移/Adam提交与正式质量仍未准入。

## 成本与保存状态

GPU父951.250秒，Host峰1.684GiB、CUDA allocated峰2.418GiB；20分钟owner/18分钟worker、Host8GiB/CUDA6GiB/10400调用上限保持，实际exit0/errors空、Job空且handle/Popen闭。新参数VJP0、优化器/源权重提交0，累计实际学习仍6。

原CPU审查完成指标/LP后在报告JSON布尔导出失败，保留[失败事实](../../logs/e299_quality_directions_20261014/CPU_review_failure_v1.json)、原源码及metrics_native_v1，不授原author review通过。r2仅把NumPy布尔转原生bool，沿用预冻结科学条件重算CPU结果，新2249指标值与原文件完全相同；没有重跑GPU、放宽数值要求或覆盖原证据。r2 CPU8.485秒，另有纯文件/分支支持复核；均为同作者，不是独立研究者确认。

![真实导数及表达分支支持](../../logs/e299_quality_directions_20261014/physical_derivative_contract_v1.png)

交付[论文契约校正稿](../../article/physical_gradient_contract_correction_2026-10-14.md)和[更新的非线性准入设计](2026-10-14-local-quality-cone-and-nonlinear-admission-design.md)，原三冻结稿与E298讨论保持；不回填主比較/效率，不读sealed、不生成候选、不开训练。PNG/PDF为数值核对与分支支持图，无置信区间或因果对照宣称。

证据：[方向计划](../../logs/e299_quality_direction_basis_20261014/offline_plan_v1.json)、[完整方向/Gram](../../logs/e299_quality_direction_basis_20261014/basis_review_v1.json)、[实际GPU协议](../../logs/e299_quality_directions_20261014/protocol_v1.json)、[预冻结CPU锥计划](../../logs/e299_quality_directions_20261014/cone_plan_v1.json)、[原生终态](../../logs/e299_quality_directions_20261014/actual_outcome_v1.json)、[13真实输出](../../logs/e299_quality_directions_20261014/finite_point_outputs_v1.npz)、[r2全指标](../../logs/e299_quality_directions_20261014/metrics_native_review_r2.json)、[r2作者审查](../../logs/e299_quality_directions_20261014/author_review_r2.json)、[纯文件对偶复核](../../logs/e299_quality_directions_20261014/cone_file_review_v1.json)、[完整分支支持](../../logs/e299_quality_directions_20261014/branch_support_review_v1.json)、[原始审查源码](../../assets/audit_e299_quality_directions_v1.py)、[r2修复源码](../../assets/audit_e299_quality_directions_r2.py)。
