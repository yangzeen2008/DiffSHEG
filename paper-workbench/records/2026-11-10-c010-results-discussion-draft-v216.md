# C-010 结果与讨论 v216

2026-11-10；承接[v215](2026-11-10-c010-results-discussion-draft-v215.md)。**冷/暖两层内的主项—八aux聚合梯度内积均正，两项跨模式内积也正；“混合正值掩盖至少一层内聚合冲突”的冻结假说Hfalse。** 这是4个新分层梯度的完整2×2面板，不是重测v215混合梯度，也不是新动作质量证据。

## 冻结对照与身份

`NATIVE_STRATIFIED_PRIMARY_AUX_GPRIVATE_SIGN_AND_CROSSMODE_AUDIT`。同一原E9/dev0/34/t=.25、cold0/warm20/YZ/sem/person/context；两native bridge、两原full9。每根clean/X/target/mask/Y/Z/context/sem SHA及全部原九项标量精确匹配。Gprivate限定encoder_ges的262张量/74,978,237坐标；E/shared/其余参数值固定，所有param.grad始终None。

Nc/Ac是cold未混合主项/原八aux tensor和，Nw/Aw是warm未混合对应值，各一次VJP。**未调用旧混合N/A或T的VJP，也没有从表示分层梯度线性组合重建原生混合AD/SHA。** v215正dot只读已发布JSON摘要，未读旧gradient数组/封存输出。

| 梯度 | FP64报告L2 | 新梯度SHA |
|---|---|---|
| Nc | 1595.5783840883432 | ba9f4724354445bc8ff530dbf5749c51e86fae1b55f9b9f2c9822143b4601b13 |
| Ac | 61.92685814362226 | cd6e99e25ba77facb791c7e99b17e557dd59ee63da2bf40d7ee64b323d2d5b59 |
| Nw | 2130.172663858745 | f3218a2977dede32aa2334161dda0d61f6ec39a5b9d75709e5fa78dc9eee2c16 |
| Aw | 100.42490702776273 | c69caa7c759b1a42c7976936ab344a23bb46950efed337494607907d50330afb |

四个梯度均无None项。2个精确有理反例先说明逻辑边界：按1/5、4/5混合，[Nc,Ac,Nw,Aw]=[1,−1,10,10]有正混合dot1599/25而cold dot−1；[10,10,1,−1]有正混合dot84/25而warm dot−1。它们不是实际数据，不能代替本轮测量。

## 完整交互结果

| Ni·Aj | Float向外内积区间 | Float余弦区间 | 符号 |
|---|---|---|---|
| NcAc | [69267.9007357082, 69267.90332004223] | [0.7010271336424838, 0.701027183139492] | POSITIVE |
| NcAw | [61373.78718171797, 61373.79042135886] | [0.38302165928951765, 0.38302169226100513] | POSITIVE |
| NwAc | [60372.035855480935, 60372.03877854218] | [0.4576589504157621, 0.4576589878131896] | POSITIVE |
| NwAw | [128522.43067963605, 128522.43584057354] | [0.6007899757753434, 0.6007900199052165] | POSITIVE |

全部8个dot证书（含4norm²）及对应80Decimal误差公式界保存在[交互面板](../../logs/c010_stratified_primary_aux_CPU_20261110_v1/readback/stratified_interaction.json)。层内NcAc/NwAw的两种精度下界均>0，故Hfalse；所有跨模式结果也保留为正，不选择性忽略项。

沿用v215已核验的原full9/aux计算、FP64/80Decimal dot及cosine函数AST。界只认证**表示FP32梯度的实数内积归约**，在IEEE binary64近舍入、无溢出/下溢和保守2n+2block+16操作上界条件下有效，不界FP32模型反传本身误差。不能把正内积当作真实网络历史优化或所有动作目标的保证。

本轮减少了“原两prefix模式是否隐藏聚合主项-aux相抵”的不确定性：在这些固定基点上未发现，Hfalse。v215混合聚合冲突解释和本轮层内聚合冲突解释均受到直接局部反证，**不是**普遍证明loss相容、各aux都同向、其它时间/样本或历史不存在冲突。单项和世界空间幅度/向量/姿态梯度仍可能与原生目标不同向。

原v210有限N/P提议退化、v211全部306/cos排序、v213的96D/24A水平异质性不改；本轮无参数步/有限306/cos新评分，无新联合改善。v212缺失pair/失败参数与原neural/v194/v188最终RNGflags、自然度协调未知保持。

## 全部成本与恢复

仅固定.158/原账户/SSH指纹，初始无研究Python、GPU空闲15266MiB。4审查/23源码变异/18依赖删除/8gate负fixture先过；原native loss/aux及dot/cos函数AST与v215精确一致。审查脚本曾有一个以数字开头的keyword，编译期即拒绝，在任何审查收据/激活前改名；无科学worker重试。

新180whole150worker15exitsoft120forecast60、CPU4/RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32GiB/freeGPU10RAM16disk48GiB/prep180分计。whole **13.969秒**、worker **10.922秒**、退出回读 **1.188秒**；准备传输 **4.328秒**、初始pin/probe **1.813秒**另列。本机工程协调发布未全计时非零；旧3小时/失败余额不carry，无下一预算。

实际1model/1checkpoint、1feature包4数组/1label包7数组、2随机张量、2native/2full9/2身份、4AD/VJP、8dot证书、2有理反例；全模型552张量/156,042,224坐标。参数安装/候选/optimizer更新/FK/TorchFK/physicalFD/ODE/训练均0。全部旧质量代价继承，0新动作收益。

输入hash 1893788206bytes；completion前输出18273、全部12输出19752bytes。RSS峰/最终3789238272/3789238272bytes；CUDA allocated峰1105307136、reserved峰1126170624bytes。worker/external family峰18846577697/18846253070bytes分列。

参数/buffer/requiresgrad/emptygrad与whole SHA不变，WeightNorm缓存值不变、hook移除、platform cache身份与Python/NumPy/CPU/CUDA RNG/flags恢复；native双0/noforce/noalive/12输出SHA。stderr保留一次cuBLAS初始context UserWarning，不篡改原字节。6608继承绑定、旧数据权重SHA/STOP/claim/所有未知计数保持；不改默认推理、无Git提交推送/其它服务器。

## 唯一下一步：原生目标与一个已退化动作指标的耦合

`NATIVE_OBJECTIVE_TO_COLD_LEFT_D2_VECTOR_TANGENT_ZERO_UPDATE_AUDIT`。只针对v210 N有限步已有退化的原`no_prefix/world_vector/LeftHand/free_internal/derivative2`残差RMS C，提出新假说：**gC·gN和gC·gT都负**。聚合目标彼此对齐不排除它们共同逆着一个世界动作指标；但不能凭本轮正dot猜此新符号，也不把有限退化都归成曲率。

完整有界单元：原E9两根native/两full9及全身份/9标量控制；C是cold原full34自由区间的**D2向量残差RMS**，非幅度绝对误差，dt1/15不改。原SciPy/TorchFK在基点预测与GT各一次，旋转/位置≤1e−10；C与原保存读数在冻结1e−9+1e−8|reference|内匹配。一次物理AA几何AD后，稳定选首个最大绝对梯度分量，±1e−6rad两物理FD/新增2TorchFK，冻结1e−5+5e−4|AD分量|导数资格；不合格关闭UNKNOWN，不调epsilon。

混合N/T/C各一次Gprivate VJP（3G AD），N/T为新世界指标问题的必要配对控制，校准v215元数据SHA/norm/None，不读旧gradientpayload。加几何AD共≤4AD，SciPy≤2/Torch≤4/物理FD≤2；3norm/6dot双界保留全部符号。FD只资格几何backend，不是精确实数模型AD误差界，不是参数候选/动作质量试验。两目标dot皆认证负才Htrue，认证非不利符号反驳合取则Hfalse，其余UNKNOWN。

0参数安装/提议/optimizer/ODE/训练，无新动作306/cos联合评分；4审查/读闭包/目标定义/几何parity/FD/调用上限负fixture先过，一次新180whole150worker15exitsoft120forecast60/CPU4RSS16CUDA10/11input8output4单1family32/freeGPU10RAM16disk48/prep180分计，完整状态/RNGflags/cache/hooks/platform/双退出noaliveSHA；失败不可变STOP不重试，不重开旧固定候选或训练路线。**本轮不启动下一单元，不发新预算。**

证据：[四梯度元数据](../../logs/c010_stratified_primary_aux_CPU_20261110_v1/readback/gradient_metadata.json)、[8dot面板](../../logs/c010_stratified_primary_aux_CPU_20261110_v1/readback/stratified_interaction.json)、[有理控制](../../logs/c010_stratified_primary_aux_CPU_20261110_v1/readback/mixture_rational_qualification.json)、[恢复](../../logs/c010_stratified_primary_aux_CPU_20261110_v1/readback/state_restoration.json)、[全成本](../../logs/c010_stratified_primary_aux_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[下一单元](../../logs/c010_stratified_primary_aux_complete_JSON_20261110_v1/next_single_unit.json)、[完成入口](../../logs/c010_stratified_primary_aux_complete_JSON_20261110_v1/final_state.json)。
