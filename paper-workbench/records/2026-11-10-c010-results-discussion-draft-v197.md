# C-010 结果与讨论 v197

2026-11-10；承接[v196](2026-11-10-c010-results-discussion-draft-v196.md)。**已发表的两组预测—GT D2内积不足以识别基点—候选弦径向项：所需反事实内积区间严格位于Gram补全范围内。** 本轮“现有统计能排除该径向反事实”的假说为false；统计充分性问题一次关闭，不为补旧cross启动模型。实际metric/model/FK分摊仍未知，没有新动作质量证据。

## 来源与条件

只按v196绑定读取v187完整合法结果JSON，核对226633bytes/SHA与生产源码，抽取warm `GT20_std002/RightHand/free_internal/derivative2`的baseline/candidate两行。两者target/prefixmask/Y/Z/sem/context/flowtime相同，samples12、order2、units m/s²一致。原权重、动作数组、封存输出及候选均未重跑或读取。

| 已发表量 | 基点 | 候选 |
|---|---:|---:|
| prediction_RMS | 5.642023396403606 | 5.641942417705862 |
| target_RMS | 3.919305436371053 | 3.919305436371053 |
| cross_mean_dot | 10.378159539766383 | 10.43212337052457 |
| vector_residual_MSE | 26.437064029600602 | 26.32822260722723 |

这些是已有观测，不计新样本或新metric。原identity_roundoff_guard约3.18e−7仅是producer一致性验证容差，**不是各RMS/cross实际误差的已认证界**。本单元仅将表示出的汇总数当精确抽象Gram输入，不能把下述区间直接写成真实物理向量的误差证书。

## 精确补全与否证结果

在D2/√12空间，T=||t||>0、ci=<vi,t>。分解`vi=(ci/T²)t+wi`，其中wi⊥t、`Ai=ri²−ci²/T²`。于是缺失内积满足：

`c01=c0c1/T²+<w0,w1> ∈ center±√(A0A1)`。

残余空间维数至少2时中间角度在抽象Gram中可实现；不证明骨架/模型/参数可实现。原v196径向反事实`a=−s`要求`c01=r0(r0−s)`，s仍是原实际FP32参数一阶收益区间，不偷换为实际物理弦观测。

| 量 | Float向外包络 |
|---|---|
| A0 | [24.82074190228239,24.82074190228241] |
| A1 | [24.746720539884368,24.74672053988439] |
| center | [7.048145115187776,7.048145115187781] |
| radius | [24.7837035861951,24.783703586195134] |
| 允许c01下端点 | [−17.735558471007362,−17.735558471007312] |
| 允许c01上端点 | [31.83184870138287,31.83184870138292] |
| 反事实所需c01 | [31.8303708087197,31.83037092268859] |
| 距允许上端点正gap | [.0014777786942801183,.00147789266322107] |
| 残余Gram PSD margin | [.0732474744203273,.07325312322802803] |

18阶段Float/80位有向Decimal包含一致，3次sqrt/precision各有平方上下端资格，共6项。整个反事实区间严格在补全范围内部，PSD margin也明确正，所以**现有两组pred-GT统计不能拒绝它**。

依此条件模型，a的端点约为[−8.78549821473,−.00010267667148] m/s²；norm弦余项允许范围约[.00002169797374,8.78541723603] m/s²，弦norm约[.01564760392,9.95665903766] m/s²。范围很宽且全是条件抽象范围；尤其不能把其正下端点宣称为实际metric余项下界、实际短缺贡献比例或曲率证据。

精确缺失量是`c01=mean_dot(baseline_D2,candidate_D2)`。各自pred-GT cosine、vector MSE都由自身norm和ci决定，不能提供这个cross。重算相同汇总不会缩小该自由度。**本问题已收束**：不重复补全界、不读取旧动作或重跑关闭候选补cross。当前只知道统计不足，未识别实际径向/正交分量或metric-vs-model/FK原因。

## 全部代价与保留边界

固定.158主机/账户/指纹，新30whole15worker15exit、soft12留3，CPU1/RSS256MiB/input4MiB/output总单1MiB/family32GiB/freeRAM16disk48/prep180分计。激活前fixture发现v196证书字段名应为`no_actual_candidate_reopen`，未连接或运行的v1完整保留，v2修正来源schema后3源hash/6gate/7scope负fixture通过，只激活一次，不是失败worker重试。

whole **3.250秒**、worker **0.968秒**、退出回读 **1.157秒**、准备传输 **2.719秒**分别计。输入4小JSON共20054bytes，RSS peak/final 23793664/23044096bytes，worker/external family峰 18846305631/18846252146分列，completion前输出34671、全部回读35399bytes。本机协调/选择字段/推导/实现/审查/发布未全计时非零，旧3小时不carry。

0模型/Torch/数组/AD/FK/FD/候选/优化/训练持久更新；新增empirical motion观测0。当前Python RNG未变、无数值库模块、资源PASS/native双0/无强杀/noalive/11输出SHA。5481条继承绑定逐字保留，全部旧数据权重/SHA/STOP/claim/未知计数、I/AT/讨论v5、旧306/29负结果及raw pose8增加、原收益退化/闭域不变。自然度NOT_MEASURED、协调NOT_ESTABLISHED；v194 Torch RNGflags/CUDA、v188及原neural未知不回填。无活跃worker/队列/预算余额，不改默认/Git/用户变更，不操作其它计算主机。

## 唯一下一步

`FULL_PUBLISHED30_DERIVATIVE_VECTOR_ERROR_RADIAL_ALIGNMENT_BENEFIT_DECOMPOSITION_OR_CLOSE`：转另一个可由既有合法统计回答的问题：原RMS norm误差的小收益，是否掩盖较大的GT导数向量方向一致性收益？完整读取cold12+warm18=30对、两状态60条既有world_vector记录，逐hand/support/阶次保留，不只挑warmD2。

对每行拆`radial=(rp−rt)²`、`alignment=2(rp*rt−cross)`，与原vector MSE及producer验证残差并列，Float80Decimal给各自baseline-minus-candidate变化，列全部收益/退化/未分辨，不负截断alignment、不把guard当实际输入误差界。不跨导数阶单位聚合；支持重叠、cold all/free重复不当独立样本。方向一致性是导数堆栈对GT的一致性，不等于单独时间相位、语音协调或自然度。

这只是旧结果的完整代数解释，不新增质量实验、不重开候选或据此选loss权重/加训。另冻<=30whole15worker15exit/原资源/准备分计，完整30行表与资格一次完成，0Torch模型数组AD候选训练，本轮不发下一预算。

证据：[Gram证书](../../logs/c010_D2_Gram_completion_CPU_20261110_v2/readback/scalar_certificate.json)、[两行精确来源包](../../logs/c010_D2_Gram_completion_CPU_20261110_v2/scalar_packet.json)、[补全证明](../../logs/c010_D2_Gram_completion_CPU_20261110_v2/proof.json)、[全部代价](../../logs/c010_D2_Gram_completion_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_D2_Gram_completion_complete_JSON_20261110_v1/final_state.json)。
