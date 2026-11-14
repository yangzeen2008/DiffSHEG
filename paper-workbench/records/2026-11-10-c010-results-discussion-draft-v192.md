# C-010 结果与讨论 v192

2026-11-10；承接[v191](2026-11-10-c010-results-discussion-draft-v191.md)。**坐标输入固定、各坐标|p|≤2m并满足明确binary64/basic-op/sqrt/gradual-underflow/普通归约条件时，已知有限NumPy分支的D2/RMS/abs算术误差上界为1.72666198990608e−8m/s²，剩余收益短缺至少是该界的16424.9969倍。** 仅否证这个条件性局部算术解释，不是候选M或后端实测证书，不覆盖FK/前段FP32/模型/梯度或Torch候选未知分支，也不归因曲率。

## 原始模型与适用条件

核验[Higham1993原文](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf)第784–785页式(1.2)/(2.6)：标准基本运算相对误差模型及gamma_n求和界；原文明确假设无下溢。本文没有把原文当作自定义D2/sqrt或实际库内核证明。对逐步下溢，下面自行采用保守条件`|fl(z)−z|≤u|z|+η`，u=2⁻⁵³、η=2⁻¹⁰⁷⁴；sqrt也假设满足此式，禁止FTZ/溢出。这些是**假设，不是旧候选flags/库实现的新增实测**。

固定一个条件M=2m，略宽于v191理想固定骨架右手上界1.43235745m，仍不将理想上界转换成候选literal坐标测量。输入为两条已对齐的、已给定binary64位置缓冲；本单元不加载位置数组或重做FK。只分析已经发布raw RMS=5.641942417705862、target RMS=3.919305436371053的有限NumPy分支；没有Torch候选raw RMS观测，不将界限移植到该分支。

## 自包含分层上界

令c为源码表示的`(1/15)**2`常量，M约束每个输入坐标。二阶差分递归共3次减法再除c。

`E1=2Mu+η; Q=2M+E1; E2=2E1+2uQ+η; E3=E2/c+u(4M+E2)/c+η; A=4M/c+E3`。

平方项误差`Esq=uA²+η`、计算值幅值`W=A²+Esq`。3坐标×12样本共36个非负平方项，假设普通二元归约、每项使用一次，最多35次加法，允许任意此类树序：

`Esum=36Esq+gamma35*36W+35η(1+u)^35`，

`Emean=Esum/12+u(3A²+Esum/12)+η`。

用**已发布正的rounded RMS r**控制开方敏感性：`sqrt(Yhat)≥(r−η)/(1+u)`、`sqrt(Yhat)≤(r+η)/(1−u)`；有理化后开方/求和误差≤`Emean(1+u)/(r−η)+u(r+η)/(1−u)+η`。再以RMS反三角不等式加上D2输入误差`√3 E3`，分别得到预测与目标RMS界；最后差值/abs再加`u(|rp|+|rt|)+η`。

此推导没有通过“大量实测小误差”冒充统一界，也未假设数据无抵消。普通归约、平方/除法为相应binary64基本运算、sqrt模型与M条件若不成立，则不能使用本证书。浮点FK/三角函数或不同输入导致的误差不是此输入固定模型的一部分。

## Float/80位Decimal结果

| 阶段或比较量 | Float向外包络 |
|---|---|
| D2每坐标运算误差E3 | [5.995204332975839e−13,5.995204332975855e−13] m/s² |
| 计算D2每坐标幅值A | [1800,1800.0000000000016] m/s² |
| mean12平方norm误差 | [3.992806085761922e−8,3.9928060857619434e−8] m²/s⁴ |
| 预测RMS总算术界 | [7.0780451176651865e−9,7.078045117665236e−9] m/s² |
| 目标RMS总算术界 | [1.0188573719883735e−8,1.0188573719883806e−8] m/s² |
| 最终成本总界 | [1.7266619899060665e−8,1.72666198990608e−8] m/s² |
| 扣基点parity后短缺/成本界 | [16424.996900937334,16426.166788276067] |
| 原成本guard/成本界 | [10556.310214089426,10556.310214089513] |
| 再容许该算术界后仍剩短缺 | [.0002835869117118375,.00028360711171183787] m/s² |

14个误差阶段均有80位有向Decimal对应记录，正分母/有限/溢出量级守门通过。源sum的保守幅值仅约1.1664e8，远离binary64溢出。这里的包络是**误差上界表达式的数值区间**，不是观察到真实误差落在该区间下限以上。

本轮减少的是“若按上述条件，仅有限NumPy D2/RMS标量舍入即可解释短缺”的不确定性，答案是否。它不排除FK输入、前段FP32反归一化/网络/AD、非线性或路径分支，也没有识别各项贡献占比。旧候选继续关闭；旧306的181改善/0resolved退化/3非零未分辨/122不变、1raw pose8增加不变，无新动作自然度/协调/泛化或训练证据。

## 全部代价与收束

只固定192.168.50.158主机账户指纹。新30whole/15worker/15退出、soft12预留3，CPU1/RSS256MiB/input4/output总单1MiB/family32GiB/RAM16disk48/准备180分计；3源hash审查/6gate/5assumption负fixture先通过，max2family与小证书journal。whole **3.375秒**、worker **1.032秒**、退出 **1.187秒**、准备传输 **2.156秒**。输入JSON75930、RSS采样峰/最终23719936/23719936 bytes，worker family峰18851742724及external峰18851703052分列，completion前输出26307、回读总27025 bytes；本机协调/原始文献核验/推导/实现/发布未全计时非零。0模型/AD新dot/数组/FK/FD/候选/优化/训练持久更新。

当前Python RNG未变、numeric modules未加载、资源PASS/native双0/no强停/noalive/输出SHA。5192条继承绑定逐字保留，不读封存输出权重、不改默认/用户变更/Git/其它主机；I/AT负结果/讨论v5/全部旧闭域、SHA/STOP/claim/未知计数保留。v188与原neural最终态未知不回填，自然度NOT_MEASURED、协调NOT_ESTABLISHED。无活跃worker/准备队列/预算余额。

## 唯一下一步

`BASELINE_ONLY_PREDICTION_AFFINE_PRECISION_INTERVENTION_ALL306_AND_D2_OUTPUT_VJP_UNIT_OR_CLOSE`：转向有直接干预的**不变基点预测反归一化精度**测量。最多两个原native基点root，冻结原checkpoint/YZ/语义/人物/t=.25/冷暖prefix及grad-enabled/eval；原306/原nine基点parity通过后，detach同一原生归一化预测，不改变任何参数或候选状态。固定原FP32物理target，只将预测的乘加从“先FP32 affine后double”改为“相同表示值先double再affine”，两精度都输出完整原306/逐值增减/guard分类及E/目标负控制。

暖D2最多2次相对于detach归一化output leaf的VJP，报告实现的连续扩展梯度范数/差异/夹角；不把cast backward解释为字面FP32舍入导数，不凭梯度范数选loss权重或加训。该实验只能测**基点**的精度敏感性；不能据一处大小归因已关闭候选的有限余项或历史FM抖动，也不把替代readout当质量提升。

下一单元须一次完整实现native/全部readout/VJP/控制/共同finally，另冻新<=180whole/150worker/15退出及原CPU4/RSS16GiB/CUDA10/11GiB/input8/output4MiB_single1MiB/family32/startGPU10RAM16disk48/prep180与4审查/精度角色/后端负fixture。0参数拷入、G参数VJP、新方向、候选model root或训练；旧3小时余额不继承，本轮不发下一预算。

证据：[条件舍入证书](../../logs/c010_D2_FP64_roundoff_CPU_20261110_v1/readback/scalar_certificate.json)、[原始模型/自包含推导](../../logs/c010_D2_FP64_roundoff_CPU_20261110_v1/roundoff_model_proof.json)、[源资格](../../logs/c010_D2_FP64_roundoff_CPU_20261110_v1/readback/source_qualification.json)、[完整单元](../../logs/c010_D2_FP64_roundoff_CPU_20261110_v1/readback/result.json)、[全部代价](../../logs/c010_D2_FP64_roundoff_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_D2_FP64_roundoff_complete_JSON_20261110_v1/final_state.json)。
