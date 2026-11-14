# C-010 结果与讨论 v234：实际FP32位移的一阶偏差不足以解释有限缺口

2026-11-11，触发UTC2026-11-10T19:18:14.909Z。接续[v233](2026-11-11-c010-results-discussion-draft-v233.md)。**两个既存关闭−状态的CPU虚拟重建精确复现旧位移SHA/norm；首次实际配对位移·W严格正约.000256712154/Htrue。相对于同一表示W，实际−理想一阶差仅数e−9，不能解释约−2.85e−5的有限剩余差。** 未安装参数、未做候选前向或重评质量，旧候选没有重新准入。

## 冻结复现与新测量

A/S/W重算3个GprivateVJP，SHA/norm/None与v232全部精确相同；原E9/modelSHA/config/backendgrad-enabled/t.25/两根Y/Z/context/sem/target/clean及9标量保持。S/nativeLoss/TorchFK/几何函数AST不变、原AA/target身份和旧资格/parity保持，0物理FD。依原源码和固定scalar，仅在原CPU基点副本上一次重建旧Acc−及旧combo−，不安装模型参数，不产生新提议。

| 既存状态 | 原raw位移SHA | 实际norm/改动G坐标 |
| --- | --- | --- |
| Acc− | 934c456e43e5ee68d49755f1a579f57dbb6f061d04599dbff97de1a67d696226 | .0020736772747721364 / 61459431 |
| combo− | d76d18375e00d77cecf302ade3c70eda7e4a00efa63e9733780c3ddb5d52b6f3 | .002073677208553904 / 61589902 |

三组差阵（Acc−baseline、combo−baseline、combo−Acc）各74978237坐标全部满足零/安全指数差≤28，异常Fraction坐标为0。FP32至多24位有效数，按较小指数对齐后，差所需位数至多24+gap+1≤53；FP32指数范围也不导致FP64溢出/下溢。因此本次Float64差阵等于源FP32状态的真实差，未假设任意两个FP32数之差总能在FP64精确表示。dtype/同号异号零/极端指数差拒绝3组例和两坐标一般乘积精确Fraction参考通过。raw位移SHA和按名字/shape包装后的差阵SHA采用不同编码，未混作同一哈希。

一般64×32内积界显式计入FP64乘法及归约舍入，算子界3N+2chunks+16=224935251，gamma上界2.4972830094646115e−8；没有沿用FP32×FP32乘积在FP64精确的假设。独立80Decimal被Float区间包含。

| 新投影 | Float证书 |
| --- | --- |
| ΔAcc·W | [−.045154837875731844,−.045154835619595525] |
| Δcombo·W | [−.04489812571610847,−.04489812347128747] |
| (Δcombo−ΔAcc)·W | [.00025671209706269195,.0002567122108687426] |

配对直接dot比两个大dot相减更紧；两路径区间相交而未强制相等。两单臂一阶上都降低暖Acc，组合相对单Acc一阶上更不利，与旧有限成对增加的符号一致。H仅判新配对投影严格正，不判完整质量。

[两状态身份](../../logs/c010_closed_step_W_CPU_20261111_v1/readback/virtual_COMBO.json)、[差阵资格](../../logs/c010_closed_step_W_CPU_20261111_v1/readback/exact_difference_PAIR.json)、[配对新dot](../../logs/c010_closed_step_W_CPU_20261111_v1/readback/dot_PAIR_W.json)、[全部结果](../../logs/c010_closed_step_W_CPU_20261111_v1/readback/result.json)。

## 理想、实际一阶与有限余项

实际配对投影减旧理想contrast在[−3.311790777651026e−9,1.4560035442394948e−9]；旧有限差.000228196382522583减新实际配对投影在[−.000028515828346159606,−.000028515714540108916]。相对于同一表示W，只靠参数量化/实际步长和旧理想方向之间的一阶偏差，无法解释整个有限剩余差。这关闭了一个具体量化解释的范围；不是所有FP32前向/损失/AD误差都已排除。

源码显示原暖Acc走SO(3)相对旋转→axis-angle角速度→角加速度再加权MSE/掩码路径，不能把整个参数到损失链当成固定线性欧氏二阶差分。剩余差仍可能混合网络/角表示非线性、前向与AD/损失舍入或路径等，未分解，不能称为曲率或实际非线性因果份额。v233的63.244%–63.245%仍仅适用于理想一阶两贡献。

本轮把理想→实际FP32位移的一阶缺口缩到明确窄界，可把研究重心从重复追逐该量化差，转向有直接证据支持的暖响应保护。旧combo32UP42rawUP2cosDOWN、相对acc42UP12cosDOWN及所有I/AT/v5/关闭路线/STOP未知计数保持，自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNGflags UNKNOWN不回填。无联合改善、训练准入或默认推理改变。[归因区间](../../logs/c010_closed_step_W_CPU_20261111_v1/readback/attribution_intervals.json)。

## 全部代价与恢复

新180whole150worker15exitsoft120，实际whole21.437/worker17.969/独立退出1.250秒。源准备wall291.734秒含pin/noactive1.594秒不重复相加，传输/preflight4.735秒另计；后续本机协调发布未全计时且非零，无本机科学内核。

四审查/41source38dependency8gate负fixture；1model/checkpoint、2native2full9、3VJP、SciPy2Torch2、2旧虚拟状态、3差阵资格、3全基新dot、3dtype角色组/1两坐标参考、2数值零/None toy。参数安装、候选前向、新候选、向量输出、FD、ODE、训练和持久更新均0。输入1,894,564,815B，27输出26,558B。RSSpeak/final6,799,433,728B，CUDA allocated1,109,333,504/reserved1,149,239,296B；worker family18,847,388,603/外部18,846,259,876B分列。原CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output4单1MiB/family32GiB/freeGPU10/RAM16/disk48GiB守门保持。

全参数/buffers/gradflags/空grad、WeightNorm cache/hooks/platform及Python/NumPy/CPU/CUDA RNG/flags恢复，模型SHA仍47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5；typed恢复一次发布/native双0/noalive27SHA，7798旧绑定保持。不改旧数据/权重/SHA/STOP/claim或用户文件，无Git提交推送。[范围](../../logs/c010_closed_step_W_complete_JSON_20261111_v1/closed_step_W_attribution_scope.json)、[账本](../../logs/c010_closed_step_W_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_closed_step_W_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步

`WARM_HEADROOM_PROTECTED_SHAPE_UNIT_DIRECTION_SUFFICIENT_CERTIFICATE`：用已有A/S/W Gram及直接AC/CC，筛查一个新的暖响应保护方向。保留旧λ作V=A+λS，把V投影到W的正交补，再令单位方向的暖cos达到原A暖cos与1之间的固定一半余量。用标准投影几何检查混合Acc和S下降、暖Acc响应严格高于原单位A，以及基于到原单位A距离的保守Cauchy C下降界。

只作6sqrt/4投影/2形式身份/6有理角色的充分证书，0模型/向量/候选，非新架构或一般可行性定理。半余量是一次冻结假说，不扫系数、不声称最优；实际FP64构造、FP32有限步及全306姿态/幅度/表情/协调仍未知，旧两候选继续关闭。新CPU30whole24worker6exit/原小资源，当前未发预算未启动，无余额继承。[完整唯一下一单元](../../logs/c010_closed_step_W_complete_JSON_20261111_v1/next_single_unit.json)。
