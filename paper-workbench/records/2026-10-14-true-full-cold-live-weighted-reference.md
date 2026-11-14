# 原完整冷四窗实时损失的全参数加权参考

R-2026-10-14-011 / E-279 / D-229，2026-10-14。真实GPU执行与CPU作者复核完成；非独立审查。**新float64完整实时冷例数值比较通过，全部156,042,224坐标超差0；自身历史完整例未执行，旧float32原门0/2保持。** 无优化器对象/更新、正式训练、sealed输出读取或默认推理/训练精度改变，质量NOT_EVALUATED。

## 完整真实单位和实时目标

原Scott26/source0/seed144123，原active0..3、score0..60，真实E9全联合网络与原mel/HuBERT/speaker零基1。新生成完整1×60×192轨迹，原RK4/50、20历史/10提交/4lookahead，每物理窗seed+索引；后3窗的生成历史全梯度保留。第一窗30帧加后3窗各10帧，未缩短、填充或重复目标。

普通/checkpoint的完整60帧逐位相同，8个原目标标量逐位相同，全部前向字节与E278实测轨迹复现。目标在本轮新轨迹上由原compute_rollout_objectives实时计算，真GT0:60、dt1/15、amplitude block10。**没有使用存档cotangent作为本轮损失或反向方向。** 联合梯度的全156M内容digest也逐位复现E278一次真实联合反向。

诊断精度边界沿用E277/E278实测：原Float32实际noise和时间工厂值，初始img抽样后Double提升，known噪声Float32；原时间特征Float32公式/值仅在真实Linear入口提升Double。实际网络与轨迹/目标算术为float64；生产采样器、模型、损失代码及训练默认精度未修改。

## 联合与8分项全参数比较

同一真实checkpoint图上，执行1联合+8个原未加权标量VJP；参考按原顺序及0.125工程系数在CPU float64逐参数alpha-add。原始样本与内容digest在任何缩放前取得；只保留两份完整CPUdouble联合/参考图，组件逐参数收集后释放。没有把不同图、不同轨迹或已加权分项误当原参考。

| 全参数指标 | 实测 |
|---|---:|
| 参数张量 / 坐标 | 552 / 156,042,224 |
| 容差 | atol1e-6、rtol1e-4，以参考绝对值为参照 |
| 超差坐标 / 张量 | 0 / 0 |
| 数值不同坐标 | 148,520,302 |
| 最大绝对差 | 4.3655745685100555e-11 |
| 联合L2 / 参考L2 | 1,834,030.6521097915 / 1,834,030.6521097908 |
| 差量L2 / 相对差量L2 | 1.845529973798e-9 / 1.006269972465e-15 |
| 余弦 | 1.0（浮点汇总值） |
| None拓扑不一致 | 0 |

两份完整梯度并非逐位相同；这里通过的是冻结数值容差，未宣称数学精确一致。8分项均连接552张量、各自非零290张量，联合与参考覆盖全部原参数。0.125仍是原工程检查系数，未据梯度规模或余弦选择lambda、频率、步数或质量阈值。

## 原始值与CPU作者复核

24个实际原始数组包括完整两条前向、真GT、11条800时间点轨迹、联合/8份原始未加权分项/参考共10份梯度样本。每个552参数按预冻结均匀8坐标取4416点，共44,160个实际Double梯度值。CPU将8份原值按同序0.125重新累加，全部参考样本精确重现，样本超差0；逐值核对差值/容差及完整指标一致。

从本轮完整60帧与真GT，CPU调用原目标重算全部8标量，最大GPU/CPU差5.820766091e-11，原完整/缝/内部支持端点与计数一致。全部552指标、156M坐标覆盖、范数/差量/越界汇总、全部9重放时序与原前向对应复核完成。**全156M参数原图未导出或独立重算；固定样本与作者自检不替代独立全图审查。**

## 实际成本和资源退出

800普通+800checkpoint初始+9×800完整反向重放=8800真实联合/音频/表情/手势字段调用各。普通35.762秒、checkpoint初始51.931秒，9个同步VJP合计766.373秒；父耗时902.141秒，约15分2秒。这是反复9次参考检查，不作为每步训练吞吐。

所属树RSS峰值7,756,935,168字节（约7.22GiB），CUDA allocated峰值2,759,842,816、reserved峰值2,891,972,608字节。两份CPU梯度图2,496,675,584字节；先前保守6.45GB主机投影不足以直接复用6GiB预算，8GiB所属树预算覆盖本轮实际峰值。固定owner1200/worker1080/watchdog1105秒、6GiB CUDA和32MiB输出，未延长运行截止或自动retry。

实际完整Double参数/缓冲区hash前后相同，回原dtype全encoder内容保持E9；所有模块模式/开关与进入时CPU/CUDA RNG恢复，参数.grad全部None。原Popen句柄物理关闭，所属Job空且关闭；CPU原PID/birth复核确认GPU worker已不运行。

首版预算在native计时组件构造阶段被旧900秒硬上限拒绝，尚未创建Job/GPU worker；原失败/源码/协议保留。r2使用**独立新schema和字节绑定的1200秒时钟组件**，启动前以实际Windows QPC核合同、越界/截止修改拒绝及旧900实现保持。1200秒仅在本轮新descriptor创建时固定，没有延长已运行任务的deadline；实测总902秒也说明未应勉强沿用900秒旧上限。见[时钟及原件保持复核](../../logs/e279_live_cold_full_weighted_reference_20261014_r2/clock_and_legacy_preservation_review_v1.json)。

## 下一项与训练边界

高精度完整实时组合目前为cold通过、self_history未执行，即仅新诊断两例中的1例完成。它不能覆盖旧float32负结果，也不能证明动画质量或正式训练稳定性。下一项回到原self_history：同模型warm0图外，active1..4/commit40、prediction及target history20、GT30:70/history10:30，全保留原合同。

先实施self-history一次完整联合反向的成本检查：1000普通+1000checkpoint初始+800实际重放=2800调用、1VJP；精确允许两条初始路径各200次无梯度warm，反向不重放warm。建议owner600/worker480/watchdog505秒、6GiB主机/CUDA、32MiB输出，仅指标/固定样本，不驻留两CPU全图。该下一预算和执行器尚未签发或运行；完成后再审自身历史9VJP完整参考，不自动启动训练。

证据：[冻结协议](../../logs/e279_live_cold_full_weighted_reference_20261014_r2/protocol_v1.json)、[真实终态与资源](../../logs/e279_live_cold_full_weighted_reference_20261014_r2/actual_outcome_v1.json)、[CPU作者复核](../../logs/e279_live_cold_full_weighted_reference_20261014_r2/author_review_v1.json)、[下一自身历史完整单位成本设计](../../logs/e279_live_cold_full_weighted_reference_20261014_r2/next_self_history_full_live_cost_design_v1.json)、[首版启动失败](../../logs/e279_live_cold_full_weighted_reference_20261014/failure_before_worker_v1.json)、[真实执行器](../../assets/probe_e279_live_cold_full_weighted_reference_r2.py)。
