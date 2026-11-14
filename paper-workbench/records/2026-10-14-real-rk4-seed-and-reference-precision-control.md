# R-2026-10-14-003：真实RK4的seed求和与参数参考精度对照

关联 **E-271 / D-221**，承接[E270真实参数回传](2026-10-14-real-rk4-fixed-cotangent-parameter-vjps.md)。真实E9/原Scott单窗完成10参数VJP、2400次真实网络调用。原输出、联合/参考及8分项完整梯度内容摘要、全部原552参数指标都精确复现。提高CPU参数参考或seed求和精度均未消除原超差，原四活动窗门仍0/2，训练NO_GO，更新0，quality NOT_EVALUATED。

## 实测设计

仍使用原E161银行source0/window0、seed144123、Scott外部speaker2/银行零基1、真实mel/HuBERT、34帧冷窗、全部30提交帧×192通道，实际E9 eval-mode float32和原RK4/50。非重入checkpoint每次重算完整真实速度场，普通与checkpoint输出逐位一致，也逐位重现E270本机输出。保存cotangent来自同一E269归档60帧，未在新输出上重算实时loss；不是原完整四活动窗或质量评价。

8个已cast float32的分项输出seed和工程系数0.125保持。两种联合seed分别为原CPU float32固定顺序alpha-add，及相同已cast分项用CPU float64求和后一次cast float32。真实网络始终float32，没有把高精度endpoint重算为新目标，也未改变生产模型/推理默认。

先执行8个真实分项参数VJP，针对同一批实际float32参数梯度同时累加CPU float32和float64参考。再执行原联合seed与新联合seed的2个真实VJP。共10次参数VJP，每次200真实速度场/子模块调用；普通采样200+checkpoint初始200，总2400。

## 六组完整参数对照

所有对照包含552参数张量、156,042,224坐标，无None拓扑不一致；沿用atol1e-6/rtol1e-4、参照右列梯度绝对值。新精度对照只是描述性检查，不替代原参数门。

| 比较值 | 参考值 | 超差坐标 / 张量 | 最大绝对差 | 差量L2 |
|---|---|---:|---:|---:|
| 原seed VJP | CPU float32分项和 | 64,226 / 351 | 0.01171875 | 0.4052220682 |
| 原seed VJP | CPU float64分项和 | 64,227 / 351 | 0.01097453288 | 0.4036611042 |
| 新seed VJP | CPU float32分项和 | 65,009 / 355 | 0.01171875 | 0.3957195812 |
| 新seed VJP | CPU float64分项和 | 65,027 / 355 | 0.01097453288 | 0.3941270690 |
| 新seed VJP | 原seed VJP | 22,609 / 299 | 0.0078125 | 0.1439314702 |
| CPU float64分项和 | CPU float32分项和 | 0 / 0 | 0.001323279168 | 0.03462520513 |

第一行全部原逐参数指标精确复现，原联合、原参考、8个原分项完整内容digest也全部重现；不是仅计数接近。改变VJP执行顺序后仍重现，未观察到该次顺序改变带来的原梯度漂移。

CPU参数参考提高精度后，两参考相互在原数值门内（0超差），但联合与高精度参考仍64,227超差。输入seed提高求和精度后也没有通过：同时使用新seed/高精度参考时65,027超差。**这两种外部求和精度改变不能单独作为当前梯度超差的修复**，本轮不采用它们作默认或通过声明。

参数梯度参考总L2约1,360,626.876；原路径整体差量/参考L2约2.9782e-7，新seed/高精度参考约2.8967e-7。整体范数差小与逐坐标失败同时成立；整体L2不替换逐坐标门，不能据此忽略近零坐标、恢复训练或宣称动画质量提升。不同路径误差向量有相关性，不把各L2比例当可相加的因果贡献比例。

## 仅6个seed值变化，仍需精确差量回传

两种求和配方最终float32 seed只有6/5760坐标不同，最大差4.768371582e-7；两者相对已cast分项float64和的最大误差都为6.019656485e-5，最终float32表示仍有限。联合seed相对原未cast float64终点参考的最大误差仍为E270所记0.0001209268694。

这6个变化由预设求和配方自然产生，没有挑选失败坐标；真实参数VJP差量仍有22,609坐标/299张量超原门。当前不能把这些差异全部判定为数学雅可比的敏感性或某个反向kernel误差；其中包括实际float32回传的计算路径与最终seed表示。

CPU准备了完整1×30×192的`delta=control-baseline`，先float64相减再cast float32，逐坐标回读证明delta在float32中**精确表示**。保留全部坐标和自然零值，只6项非零；delta/原seed的L2比为3.880033944e-11。这个相对变化不是数学条件数的估计，也不是网络导数精确oracle。

下一项缩为同一真实窗口的3次VJP：原seed、新seed、完整精确delta。原/新梯度要求重现本轮内容digest，再比较真实VJP(delta)与CPU float64的VJP(control)−VJP(baseline)，区分输入精确差量应有的回传和实际两条大梯度相减。预算提议1000真实调用、worker180秒、owner360秒、树RSS/CUDA各6GiB、输出32MiB；先核准实际存储与源码。当前只有CPU seed包与设计，尚未执行这3次新VJP。

## 资源、审查与证据边界

预冻结owner600秒、worker300秒、watchdog325秒、树RSS6GiB、CUDA allocator6GiB、输出32MiB。先核准逐参数流式CPU收集，只保存原联合float32、参考float32/float64三份完整CPU图（合计2,496,675,584字节）；新联合图逐参数比较后释放，避免再存完整副本。

真实父耗时252.344秒，10次同步VJP合计180.836秒，采样/反向阶段合计197.067秒。峰值树RSS4,509,908,992字节，CUDA allocated1,393,389,056字节、reserved1,455,423,488字节。原QPC/STOP/所属Job/RSS限制保留；模型/缓冲区完整哈希相同，模式与RNG恢复，`.grad`不累积，更新0。原worker句柄物理关闭、Job空且关闭，CPU审查确认原worker未运行。没有把诊断重复反向成本当每步训练成本或checkpoint加速证据。

CPU作者审查逐值重算14个原始输出/seed数组、全部seed量化指标，并核所有6对照/3312个命名参数指标行、聚合和保存超差样例算术。原完整梯度digest与原指标精确重现。32MiB导出限制下仍未导出全部参数梯度数组，**新参数级审查不是独立逐值重算原始参数图**；作者自检非独立审查。审查脚本文件头沿用E270说明，实际冻结namespace、14数组及六对照均为本轮E271，原文件保持。

原件：[冻结协议](../../logs/e271_real_rk4_precision_control_20261014/protocol_v1.json)、[真实终态](../../logs/e271_real_rk4_precision_control_20261014/actual_outcome_v1.json)、[作者复核](../../logs/e271_real_rk4_precision_control_20261014/author_review_v1.json)、[下一项完整精确seed包](../../logs/e271_real_rk4_precision_control_20261014/next_fixed_seed_delta_inputs_v1.npz)、[3次VJP设计](../../logs/e271_real_rk4_precision_control_20261014/next_exact_seed_delta_vjp_design_v1.json)。论文正文、默认RK4/50、原门槛及训练状态保持。
