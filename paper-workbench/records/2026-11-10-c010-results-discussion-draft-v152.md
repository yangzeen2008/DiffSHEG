# C-010 结果与讨论 v152：新六基方向六 primary 通过，完整 native306 失败

2026-11-10。继承 [v151](2026-11-10-c010-results-discussion-draft-v151.md)、已完成 I/AT 负结果与讨论 v5。**固定的新六基方向在实际FP32有限干预中六项primary全部明确下降，但完整306项仍有15项明确退化、22项逐值增加，候选因此关闭。** 这是实际有限质量的限定证据，不以低loss/jerk或六项改善宣称联合动作改善。

## 新对象、冻结规则和控制

v151支持六目标在更广G空间中的局部共同下降存在性。本轮在同一完整单元中排重旧W544/Adam、原非负g/h六约束锥和旧中点候选，使用六个独立原目标梯度的新方向；没有推翻或重开旧关闭路线，不读取旧方向/Adam封存payload。

[事前完整合同](../../logs/c010_six_finite_CPU_20261110_v1/complete_contract_receipt.json)、[plan](../../logs/c010_six_finite_CPU_20261110_v1/plan.json)、[排重收据](../../logs/c010_six_finite_CPU_20261110_v1/route_deduplication.json)、[静态源码核查](../../logs/c010_six_finite_CPU_20261110_v1/affected_static_review.json)冻结同E9/dev0/native t=.25/34帧cold-warm、Y/sem/音频/person/context/Z/prefix/mask与原E→G detach。只有G私有262张量/74978237坐标可临时改变。

在第一次native前向前，仅从已存Gram和基点量一次求定：80位固定LDL解 `C*w=1`；六原单位梯度为u_i，方向为 `d=−sum(w_i*u_i)/sqrt(sum(w_i))`；请求范数为 `min(原G请求范数, .25*基点cold幅度误差*sqrt(sum(w_i))/H)`。后者只请求消除四分之一线性幅度差，不是有限安全半径。所有解残差、原基点身份、实际单位范数及六项符号必须通过；没有根据有限结果改变权重、符号、比例或半径。

固定w为[0.8803302292,0.9772859434,0.8282323511,1.0150838849,0.3846187844,0.5565255276]，sum(w)=4.6420767207，方向分母2.1545479156，实际单位范数1.0，无事后重归一化。一次选择的请求范数 **8.7466392338e−5**，由幅度差规则限制，低于原G cap0.0026899483。

baseline、正向、反向均从同一原始参数开始；Double构造后单次转回原FP32。反向仅控制、不选优。完整门要求正向六primary均按原 `1e−5+1e−4*abs(baseline)` 明确DOWN，且全部306逐值无增加；非零但未分辨的增加也不能通过。原full gradient、21 Gram元素、六norm/九旧dot、None、baseline整包、几何及正则性全部精确parity；六AD重建当前工作梯度是新方向实际构造所需控制，不宣称重新发现旧Gram。

## 六项实际结果

| primary | baseline | 正向 | 方向 | 反向控制 |
|---|---:|---:|---|---:|
| 混合完整九项loss | 218.2049102783 | 218.1248626709 | DOWN | 218.2851257324 UP |
| cold左腕maxspan绝对误差 cm | 0.0481388884 | 0.0361068232 | DOWN | 0.0601717570 UP |
| cold左腕world jerk向量残差RMS m/s³ | 80.6374284884 | 80.2471037633 | DOWN | 81.0284896684 UP |
| warm pose41自由14帧RMS rad | 0.0164163286 | 0.0163054819 | DOWN | 0.0165276246 UP |
| cold原加权tail | 0.3389735222 | 0.3381691277 | DOWN | 0.3397802114 UP |
| warm原加权tail | 0.6011643410 | 0.5995568037 | DOWN | 0.6027759910 UP |

六primary的实际原分辨门全部通过；反向六项全部UP。正向真实位移L2=8.7493549904e−5，量化误差L2=2.8621594590e−6；反向分别8.7493549846e−5、2.8621595161e−6。六个真实舍入位移的一阶内积正向全部负、反向全部正，均与理想Double请求满足预注册Cauchy量化界。幅度正向实际线性项−0.01203201081 cm、有限变化−0.01203206519 cm；实际maxspan为5.5799840260 cm，GT5.5438772028 cm，仍在过幅侧，没有旧中点的跨GT折返。

## 完整代价与未通过部分

正向306项为 **106明确收益、15明确退化、63非零未分辨、122精确不变**；raw增加22、减少162。反向为15/106/63/122；raw增加162、减少22。所有未分辨非零项和精确零都保留，不用较小步长隐藏增加。方向与剂量均不同于旧中点，计数描述各自结果，不能把58→15当成某一个因素的因果改善。

15个明确退化保留完整原支持，包含重复项，不当独立样本：

- cold左腕pair_RMS：all34和重复的free_internal；
- cold右腕pair_max、速度大小误差：各all34/free_internal；
- cold pose41；
- warm左腕pair_RMS和pair_max：各all34/free_internal；
- warm右腕pair_max和速度大小误差：各all34/free_internal。

其余7个raw增加未过原分辨门，不能删掉。正向全部30个world速度/acc/jerk向量残差读数均DOWN；两层原主FM、vel、tail、acc、jerk、x0和final_loss均DOWN，三表情导数loss精确不变。所有物理表情误差及导数精确相等，122精确不变项保持；这不是表情自然度或协调的证据。大小误差与向量误差可反向的旧可识别性结论不重新论证，完整15退化不能被30向量收益冲销。

幅度形状还存在具体取舍：同一cold左腕pair_RMS原为2.5358373932 cm、GT2.8195149836 cm（欠幅），正向降至2.5344464227 cm，绝对误差0.2836775904→0.2850685609 cm；同时maxspan原为略过幅并改善。warm左腕pair_RMS、maxspan在所读支持上原本欠幅，正向下降并加深误差。这里没有把未保护幅度都归成旧GT跨越问题，也尚未测量这些新未保护目标的一阶梯度或有限余项份额。

[完整finite306收据](../../logs/c010_six_finite_complete_JSON_20261110_v1/six_finite_native306_receipt.json)保存全部原值/分类、六actual线性量/Cauchy界、权重剂量、60向量响应、18支持可加性检查、baseline/正反完整结果；[原始结果](../../logs/c010_six_finite_CPU_20261110_v1/readback/result.json)原样保留。

## 减少的不确定性与因果范围

本轮从“六局部存在性、没有真实方向/有限质量”推进到“确定的新六基请求确实在同点FP32有限评估中让六primary均改善，但仍不满足完整306”。因此v151局部存在性没有被本次否证；其覆盖范围也不能自动扩大到未纳入目标的所有幅度、姿态和大小误差。

该固定六基方向/四分之一线性幅度差剂量候选关闭；不继续缩小比例、换权重或选反向。解除该候选负结果需要同点身份、计算或代价读数的直接反证，不能用另一个primary通过代替。没有证据排除整个六基或全G空间，也没有新训练/默认推理方案准入。自然度、协调、全生成、其它样本/t/优化历史、其余退化因果及原neural最终RNG/flags未知保持。旧I/AT、W544/Adam、非负两基锥和旧中点候选负结果不改变。

## 全部运行成本、恢复与继承

仅固定host/key身份核验的192.168.50.158运行一次，新180秒单元whole25.547秒，worker completion22.438秒，内部结果21.844秒；准备连接/上传/源SHA资源元数据4.204秒，heartbeat至pretransfer协调417.083177秒分计，出版wall未全计量不记零。实际6native/6完整九项/6模型AD/21Gram身份控制，12SciPyFK+2baseline TorchFK+1warm pose rotation，2临时G状态/1恢复，90world元组/60响应/18支持核验。输入哈希3773903567B，峰RSS观测5778083840B，CUDA allocated1440248832B/reserved1476395008B，原CPU4/RSS16GiB/CUDA10–11GiB、输入8GiB、输出总4MiB/单1MiB、family32GiB及原startup门保持。[完整成本账](../../logs/c010_six_finite_complete_JSON_20261110_v1/all_cost_time_and_calls.json)包含输出SHA和独立退出证据。

所有552参数/156042224坐标、buffers、requires_grad/.grad逐位恢复，整个模型SHA恢复 `47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`。当前Python/NumPy/CPU/CUDA RNG、flags、platform cache恢复，native双exit0/no-alive与独立输出SHA完成，不回填原neural旧未知。3247条继承绑定逐值保留，无优化器/持久更新，不覆盖用户改动、不改默认推理、不提交推送Git，不读封存payload。

## 唯一下一步

唯一下一 **ONE_CURRENT_COLD_LEFT_RMS_OMISSION_TANGENT_AND_SEVENTH_GRAM_UNIT_OR_CLOSE**：以新明确观察到的cold左腕“max误差改善而pair_RMS误差恶化”为对象，先复用合法精确导数；不存在时，一次完整零更新单元测原all34 pair_RMS绝对误差的G私有梯度、与已测六梯度的内积、对本次已关闭固定方向的符号及旧FP32量化界，区分遗漏目标的一阶响应与有限非线性。

同一单元应核验原pair_RMS实数扩展、SciPy/规范FK和必要的受影响几何导数，补齐该第七目标的norm/六dot及7×7 Gram资格（固定保守证书，不分辨UNKNOWN），保留其余全部306代价。事前冻结准确AD/FK数、原资源/独立时间和状态退出，完整执行一次或明确关闭，不拆准备链。该诊断不修复当前六基候选、不构造七基候选或扫剂量，也不重复旧速度大小/向量可识别性、I/AT方差/骨链实验。其它退化仍未知，下一预算未激活。
