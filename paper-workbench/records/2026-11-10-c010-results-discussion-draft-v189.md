# C-010 结果与讨论 v189

2026-11-10；承接[v188](2026-11-10-c010-results-discussion-draft-v188.md)。**warm右free D2的实际舍入一阶—有限收益短缺是原基点Torch/SciPy arithmetic parity容差的16368.59–16369.76倍。即使容许整个基点常量值偏差，仍至少剩下.0002836041783 m/s²，故“仅基点常量偏差”这一解释被否证。** 候选lane/导数/FP32数值/非线性及路径分支贡献仍未知，不能直接归为曲率或宣称动作改善。

## 冻结的单成本对照

只用v187原合法公开结果中的`GT20_std002/world/RightHand/free_internal/derivative2`，以及其typed原角色/原parity guard和v188源码角色审查。相同实际FP32 G组SHA **2e1d38d1fe4d3f17b92a66c71b6b0bc925757e3308b1541408f8fc8d0b7e7b1f**；原模型/原f0/guard/quarter及常量GT不变。原29中其它成本不重新分析，不重跑v188失败worker或已关闭半候选。

该成本是12个free样本的加速度RMS与固定GT RMS的绝对差，单位m/s²，不是向量残差RMS或max/top-k。两个端点在OVER侧，沿用原Float/80位有向Decimal独立计算。原成本分辨门 **.0001822717960032553** 与原**基点算术parity门 .00000001732717960032553**分别保留，没有用成本门替代数值parity。

## 取得的数值证书

| 量 | 向外Float区间；对应80位Decimal记录保留 |
|---|---|
| 实际舍入一阶收益 | [.0003646002032551535, .00036462040325515357] m/s² |
| 实际有限收益 | [.00008097869774381648, .00008097869774381651] m/s² |
| 有限−一阶收益余项 | [−.0002836417055113371, −.00028362150551133696] m/s² |
| 原有限分辨门缺口 | [.00010129309825943877, .00010129309825943883] m/s² |
| 收益短缺/原基点parity容差 | [16368.590391133734, 16369.756189634481] |
| 允许整个基点parity后仍剩的短缺 | [.0002836041783317366, .0002836243783317369] m/s² |

基点Torch值1.7227179600325502、SciPy值1.7227179600325528，实际偏差区间[−2.664535259100376e−15,−2.6645352591003753e−15]。有限候选值1.722636981334809，canonical基点−候选独立重算与原有限区间相符。端点raw−GT分别约1.722718及1.722637，均明确正；没有新增路径采样。

否证的是一个严格窄模型：**仅允许一个基点常量成本偏差b0，|b0|≤原arithmetic parity门，其余候选lane、实际舍入一阶导数与有限误差皆假定精确。** 则该偏差最多解释一个parity门的收益差，无法解释上述严格正残余。证书没有排除“候选端数值误差”“导数/实际FP32算子误差”“非线性/路径分支”等组合解释；尤其不能从基点值parity推出导数准确或候选parity。

本轮明确减少的是**基点常量值偏差单独足够解释短缺**这一不确定性。仍不将余项视为纯Hessian曲率，也不以此接受半候选、重开旧八基闭域或否定十维空间。v187完整306的181改善/0可分辨退化/3非零未分辨/122不变、1raw pose8增加、原29有限门失败及唯一半候选关闭全部保持。

## 执行、全部代价和证据边界

只固定192.168.50.158/主机身份/账户/指纹，3审查hash PASS、6gate与5input-role负fixture在连接前通过。新30whole/15worker/15退出，内部soft12预留3秒；CPU1/RSS256MiB/input4MiB/output总单1MiB/family32GiB/RAM16disk48/准备180分计，不借旧余额。快速time/RSS检查不遍历family，全family调用点2个；实际 **2次**，先stage00/source资格/小证书journal，再末次检查。本轮成功并不能反推v188具体超时原因或阶段。

whole **3.359秒**、worker **1.062秒**、退出读回 **1.203秒**、准备传输 **2.141秒**。输入JSON **259077 bytes**，RSS采样峰及最终 **22859776 bytes**；worker family峰 **18851410136 bytes**、external watchdog峰 **18851371635 bytes**分别保存；completion前输出28552 bytes，全部回读29272 bytes。协调/实现/审查/发布未全计时，非零。0模型/AD新dot/数组/FK/FD/候选/优化/训练持久更新。

Python RNG未变、numeric modules未加载、最终资源PASS；worker/launcher双0，无强停/noalive/全部输出SHA。5068条继承绑定逐字保留；当前成功不回填v188缺失的末次RNG/modules/RSS/family、whole或退出计时，也不回填原neural最终RNG/flags。所有I/AT/讨论v5/旧闭域/权重SHA/STOP/claim及未知计数不变；自然度NOT_MEASURED、协调NOT_ESTABLISHED。无默认推理/用户改动/Git/其它服务器操作，无活跃worker/准备队列/余额。

## 唯一下一步

`WARM_D2_POSITION_LANE_ERROR_NECESSARY_THRESHOLD_CONDITIONAL_JSON_CERTIFICATE_OR_CLOSE`：用新证书的“允许基点偏差后仍剩短缺”作阈值，先做**条件性世界坐标lane误差必要下界**。对12个D2样本所用14帧、3坐标，逐坐标误差ep/et经二阶差分系数[1,−2,1]/dt²及RMS/外层abs的实数Lipschitz性质，有候选成本lane差≤4√3(ep+et)/dt²。绑定原基点canonical FK坐标parity 1e−10m源码，仅作为条件，不声称候选已通过。

另冻固定.158 <=30whole/15worker/15exit原资源的单个Float80Decimal信息证书：比较“若候选也满足旧坐标门”的误差上界与本次严格残余，并求解释该残余所必需的坐标失配量级。实数算子界不替代浮点diff/RMS舍入或参数导数误差界；候选实际坐标parity仍UNKNOWN。不加载模型/数组或重测已关闭候选，不由条件证书重开质量路线。本轮不发后继预算。

证据：[标量证书](../../logs/c010_D2_parity_certificate_CPU_20261110_v1/readback/scalar_certificate.json)、[完整单元结果](../../logs/c010_D2_parity_certificate_CPU_20261110_v1/readback/result.json)、[源资格](../../logs/c010_D2_parity_certificate_CPU_20261110_v1/readback/source_qualification.json)、[当前状态](../../logs/c010_D2_parity_certificate_CPU_20261110_v1/readback/state_restoration.json)、[全部代价](../../logs/c010_D2_parity_certificate_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_D2_parity_certificate_complete_JSON_20261110_v1/final_state.json)。
