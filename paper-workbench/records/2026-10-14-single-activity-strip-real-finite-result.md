# 单活动条带投影与真实有限位移

R-2026-10-14-030 / E-298 / D-248 / C-046，2026-10-14。**完整右手指一阶双侧条带有非零且两loss下降的最近点提案，但实际有限位移仍超活动上界并未过质量门。** 新参数修正实际激活，已用真实网络评估，没有模拟输出、scale搜索或训练更新；累计实际学习仍6。

## 完整参数最近点

输入为E296实际B1右手指能量梯度a、原CFM与中心化B1完整梯度，以及原CFM+0.125辅助的源Adam完整有符号提案u。复用保存1510的源Adam提案而非重算或提交优化器，552参数/156042224坐标，输入和三冻结论文保持。

P₀=0.0393351969468<G=0.0447178899574时，起点幅度误差门给出L=P₀、U=0.0504456404941。理想低活动代数把线性下界固定为0，避免平方后无关的浮点残差；这不是放宽科学门。解最小化½‖v−u‖²，约束0≤a·v≤U−P₀，投影公式为v=u−[(a·u−clip(a·u,0,U−P₀))/(a·a)]a。

真实a·a15.9334840821、原a·u0.0191766273479，上界投影乘子0.000506241055571。保存文件全坐标另一公式复算最大差0、边界配对0.01111044354724029，修正平方范数4.08343340167e-6、最终平方范数0.283683931074。原CFM配对−290.864698454、联合配对−290.865724033，满足非零和两严格下降；两配对是线性导数，不是实际loss下降量。条带最近点也在这两个半空间内，因此同样是三条件交集的最近点，不声称已经有多组求解器。

## 真网络有限结果与停止

在看新输出之前固定scale1、B1、输入/seed、RK4/50及原173指标门，唯一原生任务评估起点和新条带点。起点完整60提交帧逐值复现E296；完整新位移通过native临时参数映射参与实际UniDiffuser前向，每点800 joint/audio/expression/gesture调用，共1600。每点后源参数和buffer的对象/字节、RNG及模式恢复，没有step或候选检查点。

| 同一B1的真实临时推理点 | 右手指幅度/GT | 全身pose MSE | 左臂pose MSE | 右臂pose MSE |
|---|---:|---:|---:|---:|
| 原参数+B1 | 0.937886 | 0.3077044 | 0.5396327 | 0.4466155 |
| 原CFM提案 | 1.239680 | 0.3923171 | 0.6352240 | 0.3998178 |
| 联合提案 | 1.239434 | 0.3922842 | 0.6352874 | 0.3998260 |
| 单右手指条带投影 | 1.083076 | 0.3857914 | 0.6594614 | 0.4089747 |

新点实际右手指能量0.0524564735873，高于上限0.0504456404941；实际增量0.0131212766405、一阶预测0.0111104435472，非线性剩余/越界0.00201083309328。幅度误差0.0175677大于起点0.0131350，即目标单项有限门失败。虽然比未投影联合幅度更接近GT，全身pose也下降，但左右臂pose相对CFM/联合都变差，不能总结成保护有效或整体改善。

完整局部门：新点对未移动B1为104退化/16连续性误差降低，对原CFM为58/49，对未投影联合为68/46；各173项，共519配对行。指标相关、同一开发片/种子，数量不量化严重程度或统计显著性。科学容差仍0。独立NumPy/SciPy的126真实幅度标量最大误差5.55e-17，42组区23通过、15过量、4不足；这是参数单约束的真实输出边界，未补其余41个参数约束。

![单条带活动与姿态](../../logs/e298_single_strip_finite_20261014/single_strip_tradeoff_v1.png)

## 成本与交付

CPU提案14.375秒，峰RSS0.373GiB；完整保存位移和数学投影复核同样156042224坐标、误差0。GPU父164.890秒，RSS峰1.685GiB、CUDA allocated峰2.416GiB；两点前向49.311/51.172秒。20分钟所属时钟、Host8GiB/CUDA6GiB和预定1600调用保持，实际exit0/errors空、Job空且handle/Popen闭。CPU有限审查6.266秒；作者另一实现复核，非独立研究者质量确认。

新增[论文讨论补充](../../article/single_activity_strip_discussion_2026-10-14.md)及可导出[PNG](../../logs/e298_single_strip_finite_20261014/single_strip_tradeoff_v1.png)/[PDF](../../logs/e298_single_strip_finite_20261014/single_strip_tradeoff_v1.pdf)，不覆盖三份冻结论文或默认配置。源Adam语义hash和保存计数1510的证据继承自绑定完整提案/源checkpoint，当前没有重新加载源优化器；不能把继承事实写成新的step验收。

本固定单条带scale1提案SINGLE_STRIP_FINITE_LOCAL_REGRESSION_STOP，不追加更新、不按越界量拟合scale/epsilon或调lambda、不重跑。多组活动约束、非线性界和未来位移提交仍需具体新机制，不因单约束KKT通过而准入学习。本轮新参数梯度0、真实推理1600、优化器/源权重提交0；正式质量NOT_EVALUATED，sealed输出保持。

证据：[冻结CPU提案计划](../../logs/e298_single_activity_strip_20261014/offline_plan_v1.json)、[完整提案/KKT](../../logs/e298_single_activity_strip_20261014/proposal_review_v1.json)、[完整新位移](../../logs/e298_single_activity_strip_20261014/single_strip_displacement.bin)、[CPU源码](../../assets/propose_e298_single_activity_strip_v1.py)、[真实有限协议](../../logs/e298_single_strip_finite_20261014/protocol_v1.json)、[prepared审查](../../logs/e298_single_strip_finite_20261014/prepared_CPU_review_v1.json)、[原生实际终态](../../logs/e298_single_strip_finite_20261014/actual_outcome_v1.json)、[真实输出](../../logs/e298_single_strip_finite_20261014/finite_point_outputs_v1.npz)、[完整指标](../../logs/e298_single_strip_finite_20261014/metrics_native_v1.json)、[保存位移/126活动/质量作者复核](../../logs/e298_single_strip_finite_20261014/author_review_v1.json)、[真实执行器](../../assets/probe_e298_single_strip_finite_v1.py)、[有限审查源码](../../assets/audit_e298_strip_finite_v1.py)。
