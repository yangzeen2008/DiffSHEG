# C-010 结果与讨论 v218：九项总梯度有限响应通过单目标符号检验，完整代价仍退化

2026-11-10。接续[v217](2026-11-10-c010-results-discussion-draft-v217.md)的唯一下一步，一次固定主机、原半径的正负总梯度有限诊断完成。**冷启动左手段内二阶世界向量残差 C：基点3.033177714252583，负总梯度3.03103519915563，正总梯度3.0353257147460915 m/s²，均越过原分辨守门；符号迁移假说 true。** 但负向完整306代价有6项可分辨退化、8项raw升和1项余弦下降，不能宣称联合改善，固定探针在此收束。

本轮降低的是“v217表示梯度的有利/不利符号是否能在原固定实际参数剂量下实现”的不确定性。新增因果对照只改变262个G私有张量的正/负总梯度位移，共享/E/条件/目标/随机流保持；反向对照与参数恢复均实际执行。不是历史训练成因份额、总体目标偏移、幅度全面修复或生成动作质量证明。

## 完整冻结与实际干预

原E9/dev0/34/t=.25、cold0/warm20、混合.2/.8、YZ/sem/PID/context/nativeX/clean/target输入保持。基点全部九项标量及306读数与旧基点精确一致；从原九项总损失取得唯一Gprivate VJP，norm1974.2529863826699、None空、SHA `e22aae5a09314fd10dad30a5afdff85f90af479926c80a64d5522c828408ac94`，与v217配对控制精确一致。

原G参数L2=207.3672602416671、固定相对半径1e-5，请求r=.002073672602416671。两候选独立从原CPU基点计算double提议再存FP32，实际delta直接由表示值减基点获取：

| 状态 | 实际参数L2 | 相对请求误差 | 实际delta·gT | 改变G坐标 |
|---|---:|---:|---:|---:|
| −T | .002073677203635622 | 2.218874351589406e-6 | −4.093952039287801 | 64,254,989 |
| +T | .002073677206648728 | 2.220327380175746e-6 | +4.093952045232848 | 64,254,989 |

两实际半径均在预注册2%内，也互相满足同门；不称逐位完全等半径。未调半径、重复取样、扫描、筛选更好候选或永久写权重。每个参数状态各重算两native/两完整九项，所有E分支输出、物理表达及表达损失保持精确，未复制旧E分数。每次状态后立即恢复，参数/缓冲/gradflags/emptygrad/cache逐项检查通过。

## 目标通过与完整收益/退化

C固定为`no_prefix/world_vector/LeftHand/free_internal/derivative2`，原34帧冷窗的32个二阶世界向量残差RMS，dt=1/15，**不是二阶动态大小的绝对误差或幅度误差**。使用原读数守门`1e-5+1e-4*abs(baseline)`；负DOWN、正UP的合取假说通过。所有原FK规范/骨架/单位/分层保持，SciPy8/Torch8旋转与位置parity最大约1.22e-15，小于冻结1e-10。

| 状态 | 306 DOWN | UP | 非零UNRES | EXACT | raw降/升 | 30cos升/降 |
|---|---:|---:|---:|---:|---:|---:|
| −T | 174 | 6 | 4 | 122 | 176 / 8 | 29 / 1 |
| +T | 6 | 175 | 3 | 122 | 8 / 176 | 1 / 29 |

负向6个UP坐标如下；cold all34/free_internal重复为同一冷段读数，**不是六个独立样本**：

| 成本 | 原值 | −T值 |
|---|---:|---:|
| cold左手all34与free_internal pair_max绝对误差，各一行/cm | .04813888842225289 | .06816557628428388 |
| cold左手all34与free_internal D3大小绝对误差，各一行/m/s³ | 63.16379295435946 | 63.17496644117903 |
| warm左手free_internal pair_RMS绝对误差/cm | .010482977895656997 | .011163171659198445 |
| warm pose41 RMS/rad | .01641632855375006 | .016481092502282444 |

另两项raw升是cold左手all34/free_internal D3**向量残差**，未越原guard仍是非零UNRES，不能抹掉或升格可分辨退化。余弦下降为`GT20_std002/RightHand/prefix_crossing/derivative3`，是边界范围而非段内根因或语音协调评价。完整两状态所有306绝对值、分类与30cos、全部九项、47姿态、51表达/全局/导数和世界大小/向量成本见[结果](../../logs/c010_full9_total_finite_CPU_20261110_v1/readback/result.json)及[负向完整包](../../logs/c010_full9_total_finite_CPU_20261110_v1/readback/total_descent.json)，未只按C、loss或下降数量挑选成功。

混合原九项总损失负向变化−4.01373291015625、正向+4.174285888671875；与实际delta·gT之差分别+.08021912913155127与+.08033384343902661。该有符号余项包含读数/数值/非线性等，不直接称网络Hessian。主项负向−3.8974609375、正向+4.0545501708984375；原完整九项实际重新计算。所有收益/退化必须并列，目标通过不等于总修复通过。

## 时间、资源与退出

实际1模型/1checkpoint、特征1包4数组/标签1包7数组、2新随机张量、6native6full9、1GprivateAD、2临时状态/2恢复/2FP32提议、FK8/Torch8、90world向量元组；0物理FD/训练/永久更新/ODE。whole15.266秒，worker12.407、独立退出1.250；准备传输4.328、初始pin/noactive1.844秒分别计时，本机工程协调发布未全计时且非零。

新180whole/150worker/15退出、soft120/forecast60、CPU4/RSS16GiB/CUDA10–11GiB/input8GiB/output4MiB单1MiB/family32GiB、启动freeGPU10/RAM16/disk48GiB及prep180均保持，旧3小时与本轮余额不携入下一单元。实际峰RSS3,536,343,040 B、CUDA allocated1,075,159,040/reserved1,136,656,384 B；输入SHA1,894,053,377 B，最终15输出344,125 B，worker family18,847,071,924/外部18,846,577,435 B不同采样范围分别保留。[完整账本](../../logs/c010_full9_total_finite_complete_JSON_20261110_v1/all_cost_time_and_calls.json)。

4审查绑定/23源码、25依赖与剂量限额、8准入负fixture通过后只运行一次；初次build源码schema名不匹配在激活前停止，修正后已有准备文件逐字节相同、无科学重试。当前参数buffer/gradflags/cache及Python/NumPy/CPU/CUDA RNGflags恢复、hooks移除/platform缓存恢复，native双exit0/无强停/无活跃worker/15文件退出SHA读回，本次stderr为空，退出SHA精确读回；此前cuBLAS上下文警告及其SHA仍按原单元保留。[每臂恢复](../../logs/c010_full9_total_finite_CPU_20261110_v1/readback/per_arm_restoration.json)、[末端状态](../../logs/c010_full9_total_finite_CPU_20261110_v1/readback/state_restoration.json)、[收束入口](../../logs/c010_full9_total_finite_complete_JSON_20261110_v1/final_state.json)。

## 保留边界与唯一下一步

6742条继承绑定、I/AT负结果/v5、v210的N/P旧退化和关闭、v203/v205及旧闭域、v212缺失pair/失败参数、所有STOP/claim/SHA/旧未知计数保持。v217“finiteT未测”的历史字段不覆盖；本次仅用新增范围注释解答这个相同支持/半径的局部未知。自然度、协调、原neural最终RNG/flags、泛化/ODE/训练适用性仍未知。默认推理、用户改动、旧权重数据未改，无Git提交推送。

唯一下步`SAVED_T_VS_N_COMPLETE306_PARETO_AND_COST_TRANSFER_AUDIT`：只用已开放合法JSON，逐项配对新−T与旧v210−N的全306及30cos，检验“−T相对−N为弱Pareto支配且C越原共同baseline守门改善”。不能凭13UP减少为6UP推断支配；完整保留两者不同成本/余弦方向、actualFP32半径微差、原九项分层及旧baseline成本。不重新运行N/P/T候选、不把v211 PvsN重复为新结果；新T/C直接证据提供此次成对问题。新30秒stdlib-only CPU/原资源/IO/STOP/RNG状态/退出SHA和完整对照见[唯一下一单元](../../logs/c010_full9_total_finite_complete_JSON_20261110_v1/next_single_unit.json)，尚未启动、无下一预算。
