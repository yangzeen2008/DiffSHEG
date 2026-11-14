# C-010 结果与讨论 v217：主项与九项总目标对同一世界误差的局部符号相反

2026-11-10。接续 [v216](2026-11-10-c010-results-discussion-draft-v216.md) 的唯一下一步，一次固定主机零更新诊断完成。**冷启动左手段内二阶世界向量残差 RMS C 的 Gprivate 梯度与主项 N 内积严格负，与原九项总目标 T 内积严格正。** “N/T 两者下降都局部不利于 C”的合取假说 false；这不是两个目标都安全，也不是动作质量改善。

本轮减少了“目标间梯度高度对齐是否意味着对某个物理误差也同向”的不确定性：答案是否定的。这两个几乎平行的目标方向对当前 C 的投影符号相反。主项有限步曾使 C 退化的旧 v210 结果，现在有同向的局部表示梯度证据；没有将历史训练抖动或所有代价归因于此。

## 固定因果比较与完整资格

原 E9/dev0/34 帧/t=.25、冷前缀0/暖前缀20、混合 .2/.8、YZ/语义/PID/context 与 native input/clean/target SHA 保持。两根 native、两次完整九项，所有标量精确对齐旧记录。新 Gprivate VJP 三项为混合 N、混合原 T、冷 C；N/T 梯度 SHA、norm、None列表与 v215 精确一致，是新 C 的配对控制，不是单独重跑旧梯度研究。262 张量/74,978,237 坐标，所有 None列表为空；无参数干预。

C 固定为 `no_prefix/world_vector/LeftHand/free_internal/derivative2`：原规范 FK 的左手世界位置，dt=1/15、32 个完整段内二阶差分，对预测与目标向量差取 RMS。**不是速度/加速度大小之差、幅度绝对误差、低 jerk 代理或语音协调度。** 没有替换为另一套 FK/时间窗/骨架。

原 SciPy 与原 Torch FK 的旋转、位置在预测/目标各一次比较，最大绝对差分别约 1.22e-15 和 4.44e-16，均通过冻结 1e-10 门。旧 C=3.033177714252583 m/s²，SciPy 精确相同、Torch=3.033177714252579，通过原冻结 `1e-9+1e-8*abs(reference)`。

物理 AA 图保留模型输出→原 FP32 反归一化→double AA→Torch FK→C 链；一次 dC/dAA AD 后，固定稳定 first argmax 绝对分量，扁平2197/帧15/关节27/轴1，AD=9.395645602490342。±1e-6 rad 的两次物理 FD 得9.395645605314584，差2.824242173460334e-9，小于冻结 `1e-5+5e-4*abs(AD)`=0.0047078228012451704。未调 ε、未选第二坐标。FD是几何资格，不是参数步、动作候选或全网络导数误差上界。

## 原始表示梯度证据

| 互积 | Float 向外包络 | 符号 | 负目标梯度的 C 一阶响应 |
|---|---|---|---|
| gN·gC | [-1434.7069369071, -1434.6984276473277] | 负 | 增大 C |
| gT·gC | [2034.9858214161934, 2034.9946111616944] | 正 | 减小 C |
| gN·gT | [3785302.801348636, 3785302.9273901917] | 正 | 本身不决定 C |

cos(N,C) ∈ [-.002421522893702379,-.002421508450998946]，cos(T,C) ∈ [.0033377589503324925,.0033377734783043064]；cos(N,T) ∈ [.9993711244396997,.9993711909925844]。C梯度 norm308.81871224044914，SHA `948a0b75d8ad9ffecebc81402c7d5dc717ca59e2ef8c095d15bc754065eb32e0`。完整三个norm、六dot、80位有向Decimal包络、梯度元数据保存在[原始结果](../../logs/c010_objective_world_tangent_CPU_20261110_v1/readback/result.json)。

包络只认证已表示 FP32 VJP 数组的实数内积：FP32乘积精确转FP64、保守149,957,014加法计数/gamma与绝对和误差覆盖，独立80位Decimal使用精确二进制单位与向下分母。不是精确实数网络AD证书。没有导出旧或新梯度数组，没有将 represented T−N 当成独立实测辅助梯度，也没有定位哪项辅助或哪个模式造成符号翻转。

## 收益、退化与未知

收益是得到可反驳的局部机制区别：N/T 对 C 的有符号投影不同，目标整体余弦接近1无法排除小投影翻转；九项总目标在这一基点对 C 的有利切向值得有限响应检验。尚未测 T 的实际参数步，也没有任何新生成、完整306/cos或联合收益。

旧 v210 N 为169DOWN/13UP/2非零UNRES/122EXACT，P为140DOWN/25UP/19非零UNRES/122EXACT、raw33UP，全部旧30cos与幅度/姿态/表情成本保留，固定 N/P 探针不重开。v212缺失pair变化分解及其实际失败参数仍UNKNOWN。自然度、协调、历史FM成因、原neural最终RNG/flags均不回填。I/AT负结果及v5保留。

## 时间、资源与退出

本轮实际1模型/1checkpoint、1特征包4数组/1标签包7数组、2新随机张量、2native2full9、AD4=Gprivate3+物理AA1、dot6、SciPyFK2/TorchFK4、物理FD2；0参数步/参数候选/优化器/ODE/训练。研究whole13.312秒，worker10.422、独立退出读回1.234；准备传输4.313及初始pin/noactive探测1.875秒分别计时，本机工程协调发布未全计时且非零。新180whole/150worker/15退出/soft120/forecast60，不复用旧3小时或本轮余额。

CPU4/RSS16GiB/CUDA allocated10–reserved11GiB/input8GiB/output4MiB单1MiB/family32GiB、启动free GPU10/RAM16/disk48GiB及准备180秒均保持。实际RSS3,452,207,104 B，CUDA1,110,174,208/1,166,016,512 B；输入SHA读1,894,047,760 B，最终输出与family独立采样见[完整代价账本](../../logs/c010_objective_world_tangent_complete_JSON_20261110_v1/all_cost_time_and_calls.json)，不相加不同family范围。

新4审查绑定、31源码/25依赖及FD限额/8准入负fixture通过后唯一一次启动。模型/缓冲/gradflags/WeightNorm缓存不变；当前Python/NumPy/CPU/CUDA RNG与flags恢复、hooks移除、platform缓存恢复；native双exit0、无强制终止、无存活worker、11文件退出SHA读回。唯一cuBLAS首次上下文警告原stderr及SHA保留，无Traceback。[资格证据](../../logs/c010_objective_world_tangent_CPU_20261110_v1/readback/geometry_qualification.json)、[恢复](../../logs/c010_objective_world_tangent_CPU_20261110_v1/readback/state_restoration.json)、[收束](../../logs/c010_objective_world_tangent_complete_JSON_20261110_v1/final_state.json)。6676条继承绑定、所有旧STOP/claim/SHA/未知计数及用户改动保留，未改默认推理、未Git提交推送。

## 唯一下一步

`NATIVE_FULL9_TOTAL_SIGNED_FINITE_COMPLETE306_AUDIT`：一次当前t=.25的原九项总目标Gprivate负/正等半径有限响应。原相对G参数L2半径1e-5、FP32实际半径2%资格，不调半径或筛选点；新1T VJP须SHA/norm/None对齐本次控制，baseline及两临时状态/各两模式共6native6full9、完整306与30cos、SciPy8Torch8 parity、2状态2恢复。冻结 C 负向DOWN且正向UP的双符号假说，原guard1e-5+1e-4|baseline|，任何resolvedUP阻止联合改善宣称，所有幅度/姿态/表情/向量/九项成本保留。

去重：v135/v137是旧t=.5的全块/损失组有限干预，已完成且不重跑；本次新t=.25的NC负/TC正是新直接依据，不将“总梯度修复”称新概念或恢复旧候选。该下一步仅检验本次符号能否迁移到有限步，失败关闭固定探针，不外推训练。完整控制、调用限额、资源、STOP与恢复条件见[唯一下一单元](../../logs/c010_objective_world_tangent_complete_JSON_20261110_v1/next_single_unit.json)；尚未启动或分配下一预算。
