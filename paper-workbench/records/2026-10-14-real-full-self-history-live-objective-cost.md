# 原完整自身历史实时目标与一次联合反向成本

R-2026-10-14-012 / E-280 / D-230，2026-10-14。**真实完整40帧新提交+独立20帧历史、八实时目标及一次联合参数VJP成本检查通过，CPU作者复核通过。八分项全参数参考尚未执行。** 非独立审查；旧float32门0/2、训练NO_GO、质量NOT_EVALUATED保持。无优化器更新、长训练、sealed输出读取或默认精度改变。

## 完整单位与历史所有权

原Scott26/source0/seed144123，实际E9联合网络，原mel/HuBERT/speaker零基1。warm物理窗0在图外生成完整34帧，其10:30作为首active的20帧预测历史；真历史来自原bank GT10:30。active物理窗1..4各提交20:30共40新帧，真目标为GT30:70。原RK4/50、20历史/10提交/4lookahead保持，没有填充、重复或缩短。

普通/checkpoint的完整40帧、完整34帧warm及20帧入口历史均逐字节相同，8个实时标量相同。实际原Float32噪声/时间工厂和时间特征值保留，诊断网络/轨迹算术Double，沿用E277–279精度适配器；生产采样器和默认训练代码未改。

真实module observer与原始逐调用记录确认：两条初始路径各200次warm无梯度，checkpoint随后800次active有梯度。首active前缀为warm常量，后3窗生成历史全部Double/full-gradient；反向重放仅800active，warm重放0。初始known mask前200次为0、后800次为20；反向全20。完整原时间点及3个真实时间特征均按active逆序精确重放。首warm、首active、后3个active的历史梯度界限没有混淆。

## 实际成本和联合梯度

| 阶段 | 同步秒数 | 联合/音频/表情/手势各调用 |
|---|---:|---:|
| 完整普通采样（含warm） | 45.377134 | 1000 |
| 完整checkpoint初始（含warm） | 61.438080 | 1000 |
| 一次完整联合参数VJP | 83.931321 | 800 |

共2800真实字段调用，owner 210.984000秒（约3分31秒）。所属树RSS峰3,970,473,984字节（约3.70GiB）；CUDA allocated峰2,756,500,480、reserved峰2,871,001,088字节。固定owner600/worker480/watchdog505秒，主机与CUDA各6GiB、输出32MiB，未重试或延长截止。

原8个未加权loss按原顺序以0.125工程系数联合，本轮联合标量68876.659396590388。全部552参数张量/156,042,224坐标连接，552张量非零，梯度有限；联合L2 1927587.342406605603。这些值仅描述本例，不选择lambda、频率或质量阈值。一次联合反向尚不能判定它与8项分别反向相加的逐参数等价。

## CPU作者复核与资源

19个原始数组包括两条完整40提交、两条34warm、两条20预测历史、真目标与真历史、4416个预冻结参数坐标原值，以及实际时间/grad/prefix-grad/known逐调用记录。CPU从本轮真实40+20输入调用原compute_rollout_objectives重算8标量，最大GPU/CPU差5.820766091e-11；完整/接缝/内部端点支持均相同。逐数组shape/dtype/有限性、真GT身份、warm历史切片、实际2800调用、552指标与全部样本、总坐标/范数一致。

作者review读取完整指标与固定原值，**全156M梯度原图没有导出或在CPU独立重算**；不作为独立全图审查。实际Double参数/缓冲区hash前后保持，回原dtype源E9内容不变，所有模式/开关/进入CPU和CUDA RNG恢复、参数.grad均None。原Popen句柄物理关闭、所属Job空且关闭、原PID/birth已不运行。

## 论文关系与下一检查

此结果对应跨窗口连续性目标的可执行性与梯度所有权：本例完整自身历史链能形成实际训练方向，重算没有丢失单位内部历史，也没有把图外热身误纳入反向。它是后续连续性方法实验的工程基础，尚未证明生成动作更自然或训练效果更好。

新Float64完整实时参考当前cold通过、self_history仅成本通过，覆盖仍为1/2；旧Float32负门0/2不被覆盖。下一同一个全新self-history图执行联合1+分项8参数VJP，共1000+1000+9×800=9200字段调用，按原0.125同序CPU Double参考，全552/156M坐标原容差比较，并保存10份固定原始梯度样本。暖窗仍只在两初始路径执行，不参与任何反向。

按本轮实测与owner开销线性估计882.435秒（约14.71分钟），不是已测总成本；两CPUdouble地图共2,496,675,584字节。E279完整cold9VJP实测RSS7.22GiB，故下一建议8GiB所属树RSS/6GiB CUDA、16GiB主机free预检及独立E2791200时钟schema。owner1200/worker1080/watchdog1105仅为下一启动前固定预算建议，预算未签发、执行器未就绪；不续期本轮截止、不启动训练。

证据：[冻结协议](../../logs/e280_live_self_history_cost_20261014/protocol_v1.json)、[实际终态及资源](../../logs/e280_live_self_history_cost_20261014/actual_outcome_v1.json)、[CPU作者复核](../../logs/e280_live_self_history_cost_20261014/author_review_v1.json)、[完整原始数组](../../logs/e280_live_self_history_cost_20261014/raw_self_history_live_v1.npz)、[下一完整参考设计](../../logs/e280_live_self_history_cost_20261014/next_self_history_full_live_reference_design_v1.json)。
