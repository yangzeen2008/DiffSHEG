# C-010 结果与讨论 v175

2026-11-10；承接[v174](2026-11-10-c010-results-discussion-draft-v174.md)。**同原warm点，第20帧对free幅度max梯度的回传确与all34梯度相反，但第33帧正贡献更大；完整两目标梯度互积明确为正，未建立两项max的直接负梯度冲突。** 本轮实际完成4个G回传、1个物理端点回传、3个新互积与全G加和控制，0参数方向/候选/finite/训练。此前Gram6/第九基STOP单元不修复重跑。

## 因果对照与实测结果

沿用E9/dev0/t=.25、cold/warm34原点与原基点、regularity、G-private262参数/74978237坐标。warm左手all34 max活动对15/33，free max活动对20/33；两项唯一max、UNDER分支和完整梯度norm/energy/None均与旧来源精确一致。第15帧属于0..19评分锚定前缀。free目标对世界位置的物理cotangent仅20/33左腕非零，二者逐位相反，其余位置精确为0；detach cotangent后分别回传G参数，未修改动作输出或参数。

记g_a为完整all34梯度、g_f为完整free梯度、g20/g33为free目标对应端点回传。按冻结顺序测得：

| 互积 | 实际中心值 | Float保守区间 | 双精度符号 |
|---|---:|---|---|
| g_a·g_f | +50352.260066976734 | [50352.25956345403, 50352.26057049944] | 正 |
| g_a·g20 | −17946.35913713338 | [−17946.359316597074, −17946.358957669683] | 负 |
| g_a·g33 | +68298.61948424677 | [68298.61880126045, 68298.62016723308] | 正 |

独立80位有向Decimal区间同符号，统一sign guard为.0006829863016723308。完整g_a、g_f的L2范数分别为265.6980338954312、306.0485891789734，与既有数据精确控制；g20、g33范数分别249.06424113851338、257.6606726331185。新增互积有原norm Cauchy控制。

全74978237坐标逐项Double检验g20+g33≈g_f，加和差L2为 **.00020899475673792905**，沿用v137原策略guard=1e−6+1e−6·max(1,‖g_f‖)，本次 **.0003070485891789734**，通过且不放宽。不是逐位加和。把实际加和误差的范数与g_a范数及固定padding计入，内积误差上界 **.055532180065206736**；端点和含误差区间[50352.2039524833,50352.316741743474]与直接总互积区间相交，仍明确为正。

因此，支路支持不同确实产生一个负的20端点贡献，但“20端点主导总负冲突”的前提在本点不成立。沿−g_a的无穷小实现梯度方向，free目标的一阶变化由−g_f·g_a决定，本点为下降方向；这只是局部切线关系，不是有限FP32安全或完整29项可行见证。不能用这两项相互负梯度冲突解释本点已知幅度失配；更不能由两项合作推出所有质量代价能同时改善。

## 适用范围与剩余未知

仅当前点、原FP32实现梯度与已分辨max/abs支路。它不假定另一时间/样本/步长仍同符号，不把端点可微分分量当作可独立控制的参数动作，不归因历史训练或全部段内抖动。8维投影内的共同部分可能掩盖八基外残差的不同关系；当前没有计算残差互积。

原固定八基L1与真实L2完整29局部域仍关闭；全G-private262完整29可行/不可行仍未知。v173未发布的四残差/聚合界保持UNKNOWN；v174未执行的Gram6/第九基保持UNKNOWN。本次只新增这一对的实际互积，未补齐四目标其余五对，不构造新基、SLSQP或参数候选。

旧v163全306的166改善/15明确退化/3非零未分辨/122不变及16逐值增加、旧六基负结果、warm左free加速度向量残差负一阶/正有限反转、遗漏一阶代价、I/AT负结果与讨论v5基线、全部旧数据/权重/SHA/STOP/claim/未知计数原样保留。自然度、协调和原neural最终RNG/flags仍未知。新梯度诊断不是姿态、幅度、表情或协调质量改善。

## 全部代价与状态

激活前冻结独立新180秒whole/150worker/30退出读回、准备180秒单计与原CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output总4MiB单1MiB/family32GiB/startGPU10GiB/RAM16GiB/disk48GiB。仅192.168.50.158原固定主机/account/fingerprint；未用旧预算、未读取封存输出、未改默认推理或提交推送Git。

实际1模型/1 checkpoint、4 feature数组+7 label数组、2新随机张量、2 native根前向与完整9项loss、4 canonical FK/4 Torch FK、1物理+4模型AD、3实际dot、4即时梯度journal、1物理cotangent journal；旧12物理FD资格仅精确同点复用，0新FD。模型552参数156042224坐标/缓冲区/requiresgrad/空.grad全保持，0参数状态干预/优化器/更新/原Q/新finite质量。

whole退出读回 **14.593秒**，worker完成 **11.344秒**，result静态切点10.828秒；准备连接/传输/源SHA及资源元数据 **4.438秒**，分开记录。实现、协调、审查和发布未完整计时，非零，不伪报为0。新预算已收束，余额不转下一批。

输入哈希3776673140 bytes；RSS峰值3769024512 bytes，CUDA allocated/reserved峰值1105016320/1126170624 bytes。worker family峰值18843752507 bytes与外部watchdog 18843165779 bytes分别记录、不同口径不互代；写completion前输出86310 bytes，全部读回89384 bytes。

当前Python/NumPy/CPU/CUDA RNG、flags与platform cache恢复通过；模型前后SHA均47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5。native worker/launcher双0，无强停，独立noalive及逐文件SHA完成。本次恢复成功不回填任何旧neural最终未知。4305条继承绑定原样保留，不重哈希封存payload。

## 唯一下一步

`ACTUAL_WARM_MAX_PAIR_ORTHOGONAL8_RESIDUAL_CROSS_JSON_UNIT_OR_CLOSE`：以本次首次测得的完整正互积为新直接数据，结合旧实际29×8响应及已资格8Gram逆，检验去掉固定八基投影后，这一对的残差互积是否仍为正。一次完整JSON单元独立Float/80位Decimal计算Paa/Pbb/Pab及反向交叉控制、两个残差能量和新互积减投影交叉，检查非负与2×2 Cauchy/PSD一致性，符号不分辨则UNKNOWN。

这不是重跑v173失败的四残差三角界或v174 Gram6/第九基：只处理有新直接互积的一对，不恢复旧临时值，不作全四聚合/global全G证书/新基/候选。0模型数组、AD、互积测量、finite或训练。另冻独立时间、源字段身份、原资源/全部质量代价、STOP与退出noaliveSHA后执行；当前无活跃worker、准备队列或新预算。

证据：[结果](../../logs/c010_warm_max_endpoint_CPU_20261110_v1/readback/result.json)、[有向区间与符号](../../logs/c010_warm_max_endpoint_CPU_20261110_v1/readback/endpoint_coupling_proof.json)、[全G加和](../../logs/c010_warm_max_endpoint_CPU_20261110_v1/readback/additivity.json)、[物理cotangent](../../logs/c010_warm_max_endpoint_CPU_20261110_v1/readback/physical_cotangent.json)、[当前恢复](../../logs/c010_warm_max_endpoint_CPU_20261110_v1/readback/state_restoration.json)、[独立退出SHA](../../logs/c010_warm_max_endpoint_CPU_20261110_v1/independent_exit_SHA.json)、[全部代价](../../logs/c010_warm_max_endpoint_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_warm_max_endpoint_complete_JSON_20261110_v1/final_state.json)。
