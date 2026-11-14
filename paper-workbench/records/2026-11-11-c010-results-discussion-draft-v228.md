# C-010 结果与讨论 v228：加速度下降与跨度形状误差存在局部梯度冲突

2026-11-11（触发UTC2026-11-10T18:06:13.706）。接续[v227](2026-11-11-c010-results-discussion-draft-v227.md)，首次测量新形状成本的Gprivate梯度。**基点S=.23894297891053307>0，gAcc·gS区间[-33.229481464125655,-33.22944733022236]严格负，Htrue。** 因而在表示FP32梯度的一阶读出中，−gAcc会抬高该正形状误差；这与v226有限步RMS更偏小/max更偏大的现象相容。本轮不重试旧acc候选、不声称联合改善或历史唯一主因。

## 新成本、资格与实际投影

S定义为冷左同34帧全部561个两点距离的max/RMS减GT对应比率，无重复窗口统计。预测比率2.205195059518483，GT1.9662520806079498；目标和统计常量detach，预测AA到世界坐标梯度链保持。比率对整体尺度不变，其梯度是常规max/RMS梯度组合，不是新架构、新数学或新空间可行性证据。

原E9/config/模型SHA/t=.25、冷暖原两根输入和clean、全部9项基线标量精确；原acc梯度SHA b0a139b75ab5cb9db02dbea25ddf7fc0ead6b5b017c17e9f17e515b4cd380491、norm18.927596483529328和None列表空精确校准，未读取旧梯度数组。首次新gS范数110.49280777003597、SHA5f7484f534d64a1484cb0a35904c3c81c8716c92350b6e5c5255348dcd3f026e。

新S的SciPy/Torch位置旋转parity<=1e-10，预测/目标跨度raw校准<=1e-8cm，比率误差<=1e-8。预测唯一max帧对[1,33]、最大值个数1、第二名平方距离gap .0004033022288327001m²。对新S（不是旧C重测）作物理AA AD，冻结首个最大绝对分量坐标4655（frame33/joint0/axis2），固定±1e-6rad FD2；两扰动点仍唯一[1,33]，AD−8.91325696899798、FD−8.91325696872336，差2.746194383007605e-10，在冻结容差.004466628484498989内。只证明这个坐标的几何资格，不是全局或实网络AD误差定理；未调epsilon或改坐标。[几何资格](../../logs/c010_span_shape_tangent_CPU_20261111_v1/readback/shape_geometry_qualification.json)。

| 表示FP32梯度点积 | Float证书区间 |
| --- | --- |
| Acc·Acc | [358.2539026788952,358.25391460772835] |
| S·S | [12208.660365649337,12208.660772162906] |
| Acc·S | [-33.229481464125655,-33.22944733022236] |

三项独立80Decimal包络均在Float包络内，坐标数74,978,237。严格负交叉投影使两项下降方向局部冲突：优化原acc辅助损失，并不自动优化这个空间跨度形状偏差；v227已排除一个共同全局尺度解释，但本轮不由此断言唯一机制、全部训练样本相同或其它代价相容。原v226−acc129DOWN33UP22非零UNRES122EXACT/raw42UP/2cosDOWN全部保留。[实际结果](../../logs/c010_span_shape_tangent_CPU_20261111_v1/readback/result.json)、[新范围](../../logs/c010_span_shape_tangent_complete_JSON_20261111_v1/span_shape_conflict_scope.json)。

## 全部代价、退出与限制

2native2full9、2Gprivate VJP+1物理AA AD=3AD、3dot、SciPy2Torch4、FD2；0参数干预/候选/ODE/训练/持久更新，无新有限306质量。四份审查/40source/28dependency/8gate负fixture前置，所变更的S几何和形状角色单独资格，原full9/dot/TorchFK AST保持。类型化终态在全状态恢复后一次发布COMPLETE/native双0/noalive18SHA。

参数/buffer/requires_grad/空grad/WeightNorm缓存/模型SHA、Python/NumPy/CPU/CUDA RNG、flags、hooks/platform缓存恢复通过。新180whole150worker15exitsoft120实际whole12.000、worker9.157、退出1.187秒。本机源准备/审查wall350.734秒含初始pin/noactive1.625秒、不重复相加；传输/preflight4.031秒单列。后续本机协调发布未全计时且非零，无本地模型/科学数值内核。

输入1,894,055,730 B、18输出14,321 B，peak/finalRSS3,081,920,512 B；CUDAallocated1,109,333,504/reserved1,149,239,296 B，worker family18,846,856,161/外部18,846,247,640 B不同范围分别保留。原CPU4/RSS16GiB/CUDA10/11GiB/input8/output4单1MiB/family32/freeGPU10RAM16disk48及传输preflight180守门保持。

7388条历史绑定、I/AT/v5、所有已关闭方向/空间结论、完整收益退化、STOP/claim/SHA和未知计数保持。自然度、协调、泛化及原neural最终RNGflags未知不变，不改默认推理/用户文件/旧权重数据，无Git提交推送。[账本](../../logs/c010_span_shape_tangent_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_span_shape_tangent_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步：先用已有证据界定缺失耦合

`ROBUST_ACC_SHAPE_C_THREE_SLOPE_INTERVAL_CERTIFICATE`。尚未直接测C·S；先用现有Acc/S的Gram项、v225直接Acc·C和v217 C·C证书，检验对未知C·S使用Cauchy最坏界后，是否仍存在λ>0使−(gAcc+λgS)对Acc、S、C三项的表示梯度投影均下降。

令AA/SS/AS/AC/CC为各点积，B>=sqrt(CC_upper*SS_upper)，足够的开区间是L=(-AS_lower)/SS_lower与U=min(AA_lower/(-AS_lower),AC_lower/B)之间；必须以有向Float/80Decimal和平方有理校验处理sqrt上界，不能假设Decimal.sqrt服从有向舍入。非空只证一个保守的三斜率条件，空也不证真实不可行。不能用旧T−N差替代直接AC，不假设精确FP32 AD可加。

该小型JSON单元不选择λ、不构造方向或候选，不新增模型/AD/FK、不绕过33项完整成本退化；同一个新单元完成实现、4个有理/角色控制和实际证书。拟CPU30whole24worker6exit、原小资源上限和准备/传输分计，当前未启动，不继承余额，详见[唯一下一单元](../../logs/c010_span_shape_tangent_complete_JSON_20261111_v1/next_single_unit.json)。[C证书别名](../../logs/c010_span_shape_tangent_complete_JSON_20261111_v1/C_gradient_certificate_alias.json)仅逐字段复制既有合法元数据，满足未来2MiB输入边界，不是新测量。
