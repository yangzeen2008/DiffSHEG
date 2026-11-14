# C-010 结果与讨论 v226：加速度辅助方向有限符号通过，33项退化否定联合改善

2026-11-11（触发UTC2026-11-10T17:40:13.350）。接续[v225](2026-11-11-c010-results-discussion-draft-v225.md)的新loss_acc_rec单项方向，不重跑旧8项归因或N/T/P/S提议。**原半径下C符号传递Htrue：baseline3.033177714252583→−acc2.918509819949501，+acc3.1600219924206376；完整成本显示−acc仍33项可分辨UP、42rawUP、2cosDOWN，固定方向/半径关闭，不能称联合改善。**

## 因果对照与收益/退化

同原E9/checkpoint/config/nativebackend/t=.25、cold0/warm20两基点、.2/.8、YZ/sem/context/mask/目标和clean身份；两基点完整9项及306baseline精确。只重算原weighted loss_acc_rec Gprivate VJP，SHA b0a139b75ab5cb9db02dbea25ddf7fc0ead6b5b017c17e9f17e515b4cd380491、norm18.927596483529328、None列表空均与v225精确一致，没有读旧梯度数组。

原G参数L2为207.3672602416671，相对半径1e-5给requested .002073672602416671；两个FP32状态分别从原基点构造，实际半径−acc .0020736772747721364、+acc .002073677298511274，均在冻结2%容差内，无重标定/第二半径/扫描。每状态只改Gprivate，E/shared/其它参数及buffer保持，原grad-enabled/eval后端不变。双符号、同输入、同实际半径控制支持本方向对C的局部有限因果响应，不推历史训练主因。

| 固定状态 | DOWN | UP | 非零UNRES | EXACT | rawUP | cosine升/降 |
| --- | --- | --- | --- | --- | --- | --- |
| −acc | 129 | 33 | 22 | 122 | 42 | 28 / 2 |
| +acc | 30 | 131 | 23 | 122 | 144 | 1 / 29 |

两个状态各自完整306项成本、30项cos和raw变化均保存，E122项重算后精确不变；重叠窗口不当独立样本。−acc的2个cos下降是暖左free_internal D2和D3。−acc可分辨UP包括冷左右幅度RMS/max、冷右D1、冷9个姿态关节，以及暖左free幅度/暖右幅度D1和6个姿态关节；完整键清单不因目标C改善而删除。[−acc全部成本](../../logs/c010_single_acc_finite_CPU_20261111_v1/readback/acc_descent.json)、[+acc全部成本](../../logs/c010_single_acc_finite_CPU_20261111_v1/readback/acc_ascent.json)。

冷左同34帧的空间跨度RMS原2.5358373931811564cm、GT2.8195149835767377cm，−acc降为2.5323454564014947cm，进一步偏小；跨度max原5.592016091185311cm、GT5.543877202763058cm，−acc升为5.592081024074611cm，进一步偏大。max绝对误差.04813888842225289→.048203821311552986cm。与此同时目标D2预测RMS2.874920592797632→2.766508617687399m/s²、GT .8556469468306547，cos −.04123450739379074→−.027881139845474225，C改善并不抵销空间幅度和姿态退化。

选定acc混合损失 .36272525787353516→.3257954716682434，总9项218.2049102783203→217.43679809570312；+acc相应为 .4042988419532776/219.02166748046875。余项只比较选定acc损失变化与实际acc梯度点积，不把acc点积误称完整9项的一阶预测，也不把余项唯一归为曲率。低loss/D2或较好cos不代表全部质量改善。[原结果](../../logs/c010_single_acc_finite_CPU_20261111_v1/readback/result.json)、[完整范围](../../logs/c010_single_acc_finite_complete_JSON_20261111_v1/finite_acc_fullcost_scope.json)。

## 实际发布、恢复与全部代价

6native6full9、1acc Gprivate VJP、两临时状态/两恢复、SciPy8Torch8且旋转/位置差<=1e-10、90世界向量tuple；0物理FD/ODE/训练/持久更新。两项元数据控制允许实际E零张量/None0，拒绝非零伪装零；不改v225原allNone失败门、不补它缺失的H/result/闭合诊断。类型化终态本轮在实际科学成功路径首次观察到资格绑定、全恢复PASS、一次发布COMPLETE/native双0；scope仅当前运行，仍不是任意故障/并发/崩溃保证。

参数/buffer/requires_grad/空grad/WeightNorm缓存/全模型SHA，以及Python/NumPy/CPU/CUDA RNG、flags、hooks/platform缓存均恢复；native双0无强停、noalive17输出SHA。原neural最终RNGflags等未知保持。当前两个临时状态是已冻结实验干预，不是优化器训练或持久权重更新。

新180whole150worker15exitsoft120实际whole15.500、worker12.641、独立退出1.265秒。本机源准备/受影响审查wall210.125秒，含初始pin/noactive1.610秒，不重复相加；传输/preflight4.453秒另计。后续本机协调/发布未全计时且非零，没有本地科学数值内核。输入1,894,072,456 B，17输出345,887 B；peakRSS3,537,178,624/final3,536,072,704 B，CUDAallocated1,075,159,040/reserved1,136,656,384 B；worker family18,847,097,639/外部18,846,579,197 B不同范围分记。

原CPU4/RSS16GiB/CUDA10/11GiB/input8/output4单1MiB/family32/freeGPU10RAM16disk48和传输/preflight180秒守门保持。7256条历史绑定、全部旧I/AT/v5及完整收益退化/闭路线/STOP/claim/SHA/未知计数保持；自然度、协调、泛化与原neural未知不变，不改默认推理、用户文件或旧数据权重，无Git提交推送。[时间/资源账本](../../logs/c010_single_acc_finite_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_single_acc_finite_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步

`SAVED_ACC_SIMILARITY_SCALE_CONSISTENCY_CERTIFICATE`：用本轮已有合法JSON，检验“单一全局活动/尺度变化”能否同时解释冷左同34帧跨度RMS、跨度max及D2预测RMS的响应。标准必要条件是固定平移/正交旋转和单一尺度会让这三项同倍缩放；这不是新数学定理，也不是轨迹充分拟合条件。

冻结3个具体观测量、目标/时间/坐标和原readout误差guard角色，用Float/80Decimal和有理对照认证3个允许尺度区间及交集。空交集才反驳该受限解释；非空至多表示必要相容，不能声称真实轨迹是尺度变换。原数值guard不是未舍入轨迹误差定理，必须明确范围。该独立分析不增加候选、模型或梯度，不重开刚关闭的acc方向，不靠“无准入方案”停研究；单元内完成可执行证书、受影响验证和退出。拟新CPU30whole24worker6exit、原小型资源上限及准备/传输分计，当前未启动，不继承余额，详见[唯一下一单元](../../logs/c010_single_acc_finite_complete_JSON_20261111_v1/next_single_unit.json)。
