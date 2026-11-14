# C-010 结果与讨论 v190

2026-11-10；承接[v189](2026-11-10-c010-results-discussion-draft-v189.md)。**若候选预测/目标两条世界坐标通路都满足原基点逐坐标1e−10m容差，按实数D2/RMS/绝对值传播，成本差最多约3.11769e−7m/s²，仍比扣除基点parity后的收益短缺小909.66倍。若仅靠候选坐标通路差解释该短缺，预测逐坐标误差必须至少1.81832e−7m，约1818.32个旧坐标容差。** 这是条件上界与必要阈值，**不是候选实际误差测量**；不证明浮点reduction、导数或曲率贡献。

## 源绑定与实数推导

保持唯一原成本`GT20_std002/world/RightHand/free_internal/derivative2`、实际FP32身份2e1d38d1fe4d3f17b92a66c71b6b0bc925757e3308b1541408f8fc8d0b7e7b1f。源码`omitted_scalar`采用diff2[20:]/(1/15)²，对应12个D2样本、14个贡献位置帧20..33、每位置3坐标。目标和support/单位不换，不将RMS幅值误差替换成向量残差。

原`capture_span_profile`暖分支对预测和目标坐标的Torch/SciPy最大绝对**逐坐标**差要求ep≤1e−10m（旋转另门），源码/AST/SHA绑定保留。这个门是基点资格，**不自动继承到候选**，也不是全局Frobenius norm或姿态角容差。

令预测/目标通路逐坐标差分别≤εp/εt。每个二阶差分坐标的误差由系数[1,−2,1]的三角不等式≤4ε；3D误差norm≤4√3ε/dt²。RMS为12样本向量堆叠norm/√12，反三角不等式消去相同的√12归一化；外层abs又是1-Lipschitz。因此

`|成本lane差| ≤ K(εp+εt)`，`K=4√3/dt²=900√3`。

推导只涉及实数算子与对齐数据，不依赖活动最大值，不承诺实现中的浮点diff、平方/求和/RMS或反向梯度误差受此界限控制。

## 双精度信息证书

Float向外区间与80位有向Decimal独立计算。Decimal sqrt3先正确舍入、再取80位相邻上下数并用平方资格包含3，避免把sqrt的默认舍入当有向舍入。分别计算理想有理dt=1/15和源码Float dt²字面量，两种K取包含包络。

| 量 | Float向外区间 |
|---|---|
| 两种缩放解释的K包络 | [1558.845726811989,1558.84572681199] s⁻² |
| 已扣整个基点parity后的短缺h | [.0002836041783317366,.0002836243783317369] m/s² |
| 条件εp=εt=1e−10m时成本lane差上界 | [3.117691453623977e−7,3.1176914536239814e−7] m/s² |
| h/该条件误差界 | [909.6608261285035,909.7256176587149] |
| 再容许该候选lane界后仍剩 | [.00028329240918637417,.00028331260918637455] m/s² |
| 若εt≤旧门，解释h所需εp阈值h/K−εt | [1.8183216522570072e−7,1.8184512353174295e−7] m |
| 必要阈值/原坐标门 | [1818.321652257007,1818.4512353174298] |

阈值约0.182微米是**通路间坐标误差必要量级**，不是动作幅度、抖动变化或候选实际误差。大于该阈值也不保证能产生对应成本差：界限使用最坏方向/时间模式，只给必要条件。若梯度/非线性/浮点reduction也贡献短缺，不能把全部h分配给候选坐标误差。

本轮减少的不确定性是：**在旧坐标门被条件性延用时，单纯候选坐标lane差不足以解释收益短缺**，并给出缺失测量需要关注的量级。候选实际εp/εt仍UNKNOWN，故不否证其实际数值lane解释，也不将余项归为曲率。v187的181改善/0resolved退化/3非零未分辨/122不变、一项raw pose8增加及联合门失败均保持，唯一半候选关闭，不重开旧闭域或宣称十维不可行。

## 全部代价与恢复

仅192.168.50.158固定主机账户指纹。新30whole/15worker/15退出、内部soft12预留3、CPU1/RSS256MiB/input4MiB/output总单1MiB/family32GiB/RAM16disk48/准备180秒分计，3审查hash PASS、6gate/5source-role负fixture在激活前通过。0模型AD新dot数组FKFD候选优化训练，先journal小证书再finally，实际两次全family扫描。

whole **3.297秒**、worker **1.000秒**、独立退出读回 **1.187秒**、准备传输 **2.641秒**。输入JSON12298 bytes，worker报告的采样RSS peak **21536768 bytes**、之后最终RSS **21553152 bytes**分别保留：末次记录稍大，原peak字段不覆写，两者均在上限内；全部已记录RSS样本最大为21553152 bytes。worker family峰18851481247、external峰18851440228 bytes分列，completion前输出17209、回读总17922 bytes；协调/实现/审查/发布未全计时，非零。

Python RNG未变、numeric modules未加载、最终资源PASS、native worker/launcher双0、无强停/noalive/全部输出SHA。5109条继承绑定原样保留，不读取封存输出/权重；旧v188最终RNG模块RSSfamily及计时未知不回填，原neural最终RNG/flags UNKNOWN_PRESERVED。I/AT负结果/讨论v5、全部旧权重SHA/STOP/claim与未知计数不变；自然度NOT_MEASURED、协调NOT_ESTABLISHED。无默认推理/用户改动/Git/其它服务器操作；当前运行预算关闭，无活跃worker或准备队列。

## 唯一下一步

`WARM_D2_DTYPE_SUPPORT_AND_FIXED_GEOMETRY_ENVELOPE_SOURCE_AUDIT_OR_CLOSE`：源绑定审计warm D2的dtype/support/目标/坐标预处理完整通路，并判定固定骨架结构能否给世界坐标幅值M的全局包络，以决定下一份浮点D2/RMS误差界是否有依据。只核验必要原source/registry绑定的非封存源码或固定结构元数据；不加载模型或候选输出数组、不测已关闭候选。

dtype须区分源码构造保证和运行态未知；原生输出归一化→物理角/旋转/FK→D2/RMS、两lane的12样本14位置/dt/目标必须逐步匹配。若固定root/offset和正交旋转不足以给M，则保留UNKNOWN并指出缺失前提；不得为了获得M读取封存输出。任何结构数值计算只在固定.158另冻<=30whole/15worker/15exit原资源及源hash/负fixture/journal完整合同，不当作质量实验或重开路线。本轮不发下一预算。

证据：[条件标量证书](../../logs/c010_D2_position_threshold_CPU_20261110_v1/readback/scalar_certificate.json)、[源算子证明](../../logs/c010_D2_position_threshold_CPU_20261110_v1/operator_source_proof.json)、[完整单元结果](../../logs/c010_D2_position_threshold_CPU_20261110_v1/readback/result.json)、[状态](../../logs/c010_D2_position_threshold_CPU_20261110_v1/readback/state_restoration.json)、[全部代价](../../logs/c010_D2_position_threshold_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_D2_position_threshold_complete_JSON_20261110_v1/final_state.json)。
