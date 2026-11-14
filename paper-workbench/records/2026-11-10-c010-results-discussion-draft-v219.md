# C-010 结果与讨论 v219：−T相对−N并非逐项支配，收益与代价转移同时存在

本轮触发UTC2026-11-10，本机已进入2026-11-11。接续[v218](2026-11-10-c010-results-discussion-draft-v218.md)唯一下一步，完成一次只读合法JSON的全306/30cos成对分析。**弱Pareto支配假说false：−T相对−N为82DOWN、19UP、83非零UNRES、122EXACT；raw124降60升，30cos29升1降。** 目标cold左手free_internal二阶向量残差确实更好，但不能以原baseline退化行数13降为6推断T支配N。

本轮减少的是“完整总代价是不是仅剩更少的相同退化、因而T全面胜于N”的不确定性。结果显示有实际代价转移；新增的是TvsN关系，不是重算模型、v211 PvsN或新动作质量。旧N/P/T固定探针和旧关闭路线保持。

## 固定比较与算术角色

只读取8个SHA绑定公开合法标量JSON。两原baseline的306成本和30向量元组、nativeclean、原九项、YZ/sem/context/输入target/flowtime=.25均精确相同；候选N/T保持同条件和E输出。完整2模式、47姿态、51表达/全局/导数、world大小/向量、全部原九项和总loss保留。

两次都请求原G参数相对L2半径1e-5、请求r=.002073672602416671；N实际.002073677193566063、T实际.002073677203635622，均及互相在原2%资格内，**实际FP32半径微小不等**，不能称精确相等或孤立辅助loss的严格同剂量因果份额。没有导出、恢复或重跑任何候选数组/梯度。

每条差定义为所保存二进制标量T−N；Float用减法向外nextafter，80位Decimal直接从相同二进制输入精确转换后有向减法，零差专门保留[0,0]。它们界定的是保存读数之差，不是原FK/网络kernel误差。五个Fraction精确真值用例覆盖正/负/相等/正负guard边界；一个[0,2]与[1,1]等总和却不Pareto的例子区分混合与逐项支配。

变化分类一律用原**共同baseline B**的`1e-5+1e-4*abs(B)`二进制Python原公式，然后把同一个保存guard表示给Decimal；不改成依赖N/T的新阈值。UP/DOWN是严格越guard，非零未越门保持UNRES；另保存全部raw正/负/相等/未知。弱支配H要求所有成本T≤N、所有finite cosT≥cosN且C严格改善越共同guard，任一认证反例即false；不是只要求UP数量更少。

## 全部结果与具体反例

| 成对T−N关系 | DOWN/更低 | UP/更高 | 非零UNRES/未知 | EXACT |
|---|---:|---:|---:|---:|
| 306原guard | 82 | 19 | 83 | 122 |
| 306 raw | 124 | 60 | 0 | 122 |
| 30 alignment cos（更高方向有利） | 29更高 | 1更低 | 0 | 0 |

目标C，单位m/s²：B=3.033177714252583，N=3.0346946855041725，T=3.03103519915563。T−N Float为[-.003659486348542629,-.0036594863485426283]，80Decimal为精确表示差−.003659486348542628775248886086046695709228515625；共同guard=.00031331777142525833，严格DOWN。

| T相对N的退化反例 | N | T | 共同B guard |
|---|---:|---:|---:|
| cold左手all34 pair_max绝对误差/cm | .06797161943301866 | .06816557628428388 | .000014813888842225291 |
| warm右手free_internal pair_RMS绝对误差/cm | 2.3673118565603612 | 2.36858665004533 | .0002518548808339944 |
| warm pose35 RMS/rad | .03454592603744274 | .03456575801412214 | .000013546199895122443 |

全部19UP还包含cold双手跨度/速度大小、warm左手自由RMS/max及右手大小成本。cold all34/free_internal重复不是独立样本，不把不同单位或重叠窗合成独立证据。每条完整差区间、原值、N/T、共同guard和raw符号见[306全表](../../logs/c010_saved_T_N_pareto_JSON_CPU_20261110_v1/readback/paired_scalar_rows.json)。

唯一pairwise cos下降是**warm左手free_internal D3**：N=.18470989290572476，T=.1846253440153292，差区间约[−.00008454889039555270,−.00008454889039555268]，11个D3样本。两者仍高于共同baseline .18444832538679615。该pairwise反例与v218相对baseline的warm右手prefix_crossing D3下降是两个不同范围，不能互相替换或称语音协调退化。[30cos全表](../../logs/c010_saved_T_N_pareto_JSON_CPU_20261110_v1/readback/paired_cosine_rows.json)保留完整范围/单位/样本数。

## 收益、边界与退出

收益是定位到C与29个对齐余弦的成对收益并明确19项可分辨转移代价；不是提出一个联合修复。N相对原B的169DOWN13UP2非零UNRES122EXACT/cos27升3降，T相对B的174DOWN6UP4非零UNRES122EXACT/raw8UP/cos29升1降全部原样保留。计数变化不能代替成对支配关系；小总体梯度夹角也不能代替每个物理输出代价。

实际306scalar/30cos/2stratum身份控制/5exact差例/1混合反例，0模型/数组/AD/FK/FD/solver/候选/ODE/训练。原缺失v212 P−N分解及实际失败参数未知保持，没有重跑失败worker或补填缺失pair。

新30whole/24worker/6退出、soft20/forecast8，实际whole4.906、worker2.500、独立退出1.265秒；准备传输2.829及初始pin/noactive1.781秒分别计时。CPU1/RSS256MiB/input2MiB/output2MiB单1MiB比原授权上限更紧，family32GiB/freeRAM16/disk48GiB及prep180保持；无CUDA或NumPy/Torch/SciPy导入。输入JSON569,911 B，最终12输出328,572 B，RSS26,349,568 B；worker family18,847,061,813/外部18,846,236,539 B独立记录，不相加。[完整账本](../../logs/c010_saved_T_N_pareto_JSON_complete_20261110_v1/all_cost_time_and_calls.json)。

4审查绑定/21源码/11闭包与限额/8准入负fixture通过；审阅前将原controller20秒网络等待明确匹配24秒worker为28秒，预算未增加。唯一一次worker/native双exit0、无强停或活跃worker、12输出SHA读回、stderr为空；PythonRNG未变、无数值模块。没有代码/CPU成功当动作质量。本机工程协调发布未全计时且非零，旧3小时及本轮余额未复用。[完成入口](../../logs/c010_saved_T_N_pareto_JSON_complete_20261110_v1/final_state.json)。

6812条继承绑定、I/AT负结果/v5、旧全306/30cos收益退化/STOP/claim/SHA/未知计数均保留；历史v218“TvsN未知”字段不覆盖，本次范围注释仅解答这组已保存读数。自然度、协调、原neural最终RNGflags、历史FM根因/泛化/训练适用性仍未知。用户改动/默认推理/旧权重数据未改，无Git提交推送。

## 唯一下一步

`NEW_SAVED_T_MINUS_N_VECTOR_GAIN_RADIAL_ALIGNMENT_CLOSURE_AUDIT`：针对新TvsN的C收益，检验是否由幅度加权对齐项D的下降主导而非径向平方A变化，并完整报告30向量对的ΔA/ΔD/Δepsilon/ΔMSE及原cos/guard。使用同一保存二进制元组定义A=(a−b)²、D=2ab−2cross、epsilon=MSE−(a²+b²−2cross)，独立Float/80Decimal与精确符号真值资格；不要求不同lane自有absupper形成的主导margin互相包含。D不是纯角度/时序/语音协调或因果份额。

这是新T/N数据、明确不同于v212失败P−N恢复或旧R/O分析，不补旧缺失pair，不重新评分/运行模型。完整保留当前19UP/60rawUP/1cosDOWN及旧baseline成本；一次新30秒stdlib CPU单元的控制、限额与退出条件见[下一单元](../../logs/c010_saved_T_N_pareto_JSON_complete_20261110_v1/next_single_unit.json)，当前尚未启动、无下一预算。
