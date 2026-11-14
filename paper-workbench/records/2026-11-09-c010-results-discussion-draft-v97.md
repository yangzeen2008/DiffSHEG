# C-010 结果与讨论 v97：相关别名的严格风险不等于不可忽略影响

2026-11-09。完成 ONE_QUANTIZED_E_ALIAS_RISK_MATERIALITY_BOUND_REVIEW，接续 [v96](2026-11-09-c010-results-discussion-draft-v96.md)。[证据入口](../../logs/c010_quantized_E_alias_risk_materiality_JSON_20261109_v1/final_state.json)、[绑定](../../logs/c010_quantized_E_alias_risk_materiality_JSON_20261109_v1/input_bindings.json)、[源码范围](../../logs/c010_quantized_E_alias_risk_materiality_JSON_20261109_v1/source_certificate.json)。仅手工证明与冻结源核验，无模型、数组、AD、数值积分/模拟、远端或新预算。

## 本轮结论与减少的不确定性

**即使每个有限精度都有正概率、G相关且使原九项风险严格增加的别名，也不能推出不可忽略的损失下界。** 本轮保持 v96 law，给出精度族：风险差始终>0但趋0。内部 alias group 有 O(u²) 上界；饱和尾部不能照搬窄 cell 估计，单独处理后得到保守全局 O(u) 上界。u=2^-p 是参考格式参数，不是实际 E9 数值估计或精度修改建议。数值别名仍是可能机制，不能据存在性当作真实抖动/幅度主因。

## 1. 保留原九项的双侧风险界

沿用 v96 固定 K0、N34、t=ell=1/2、sem0、完整 G/A、选定 E 的[1/2,3/2]有限饱和观察通道和固定 producer。比较 FULL_Q 与 C(Q) 的额外信息损失；E-only 原损失在每个 p 的两个观察者间相同，未删除或假定0。其余 E field 固定0，独立噪声条件不携带选定 Q 信息。G 动作/风险是 unrestricted real Bayes 参考，非真实全 tensor 浮点执行。

设 r_Q(a)=A_t E(a-b)²+B E rho_delta(a-b)，A_t=1000/(192t²)、B=100/192、delta=0.1，M_t=A_t+B/(2delta)。Huber 导数是1/delta-Lipschitz，FM quadratic 提供2A_t强单调性。直接积分导数得

    A_t(a-a_Q*)² ≤ r_Q(a)-r_Q(a_Q*) ≤ M_t(a-a_Q*)².

Huber 转折处不需二阶可微；未计算 AD 或神经参数 Hessian。a_Q* 是真正 FM+Huber root，不是 bin posterior mean。令 V_p=E Var(a_Q*|G,C,A)。v96 强凸性给下界 A_t V_p；上界选 compressed 可得动作 a_bar=E[a_Q*|G,C,A]，它只作比较器，**不声称是最优 a_C***。common a_bar 在全部帧使 G 四项 temporal/tail 为0，其原 pointwise 超额≤M_t V_p。故完整九项有

    A_t V_p ≤ Delta R_9(p) ≤ M_t V_p.

E-only 项原样保留并在差值中抵消；N帧平均、192分母不变。该界把原风险大小归结到不同 bin 最优动作被合并后的方差，而非仅检查位级碰撞。

## 2. 内部 alias group：O(u²) 充分上界

取分析族 p≥6、u=2^-p，保持 L=1/2、U=3/2，非零中间量的 exponent range 随需要充分，nearest-even。不是实际硬件格式断言或提精度执行。对 q∈[L,U]，H(q)=3/4+q/4∈[7/8,9/8]，f(q)=3(q-1)/2，|f|≤3/4。交付 f_bar=RN_p(f) 有 |f_bar-f|≤3u/4，乘1/2精确。最后舍入前与 H 差≤3u/8，所以

    |C(q)-H(q)|≤u(3/2+3u/8)<2u.

C(q)=C(q') 因而推出 |q-q'|≤16u。对不含边界符号 L/U 的 alias group，每个真实 E cell 半径≤u，联合 e 支撑直径≤18u。

v96 的 b|g,e 是均值 m+k(e-ell m)、固定 variance 的 Gaussian。其原 FM+Huber pointwise optimum 正好是该均值。用 location-order coupling，可把任意 bin 的原最优 root 夹在 cell 两端的 pointwise roots 之间，**不假设 bin posterior Gaussian/对称，也不偷换 bin mean**。因此内部 group 的 a_Q* 范围≤18ku，方差≤81k²u²，平均后

    V_interior ≤ 81k²u².

这只是无饱和符号的 group，不能据此写全局 O(u²)。

## 3. 饱和 tail：不把无界 cell 当窄区间

Q=L 的 cell 为 e≤L+u/2，Q=U 的 cell 为 e≥U-u，概率不必随 u 消失。p≥6 时，1=U-L>16u，两端不会共用一个 C。每个边界 group 的非边界竞争符号只可能处在距该边界16u内；其真实 e 位于[L,L+17u]或[U-17u,U]。

对含 L 的 group，Var(a_Q*|g,C) 可由 E[(a_Q*-a_L*(g))²|g,C] 上界；饱和符号本身贡献0，剩下的仅是窄 strip 中的非边界符号。U同理。关键是不能把 tail root 与附近 interior root 的差直接当 O(u)。

给定 g，e~N(mu_e,qv)，mu_e=ell m(g)，qv固定。下截断阈值 h 有界：若 mu_e≤h，条件概率≥1/2，故 E|e|conditional≤2(|mu_e|+sqrt(qv))；若 mu_e>h，Y=h-e≥0 的条件 density 为半 Gaussian 乘 exp[-(mu_e-h)Y/qv]，向0倾斜，故 EY≤sqrt(qv)，从而 E|e|conditional≤|h|+sqrt(qv)。上尾对称。结合 |root-conditional mean|≤B/(2A_t)，得到边界及内部 roots 均被 K0(1+|m|) 控制，常数独立于 p。

故边界方差只需控制 K1 E[(1+m²)1_{e在竞争strip}]。固定 joint Gaussian 对(e,m(G))满足 E[1+m²|e=x] 为二次函数，f_e(x)E[1+m²|e=x] 在紧区间[L,U]有有限上界。两条 strip 总长≤34u，因而

    V_boundary ≤ K_B u,

K_B有限且独立于p。此为保守上界，**不是 Theta(u)、尾部必然主导或实际尾部严重**的证据。

## 4. 有严格别名但风险趋零的完整族

合并上界与 v96 每个 p 的正概率相关 cell 证明：

    0 < Delta R_9(p) ≤ M_t(81k²u²+K_B u) →0.

因此不存在仅由“相关数值别名存在”推出的、与 p 无关的正物质性下界。这个证明只让 Q→C 的附加风险差趋零；没有说总九项风险、E风险、continuous E→Q损失、完整采样误差或物理动作误差趋零。未估计实际常数、匹配下界/精确阶，也不推广到全时间或任意高维 learned E9 map。

## 5. 收益、退化与实际研究边界

本轮关闭“严格正参考风险足以证明真实影响重要”的自动推论，保留数值信息损失的可能性。v95碰撞、v96概率/相关性、v97效应大小是不同证据层级；没有新的实际 E9 数值反证，不能据此准入精度、FMA、clamp、raw-E bypass或训练，也不重开弱核/三角输运等已关闭路线。下一仅筛新的随机舍入方法假说：无偏 arithmetic 是否等于单次条件信息充分，不能用“均值无偏”替代实际质量证据。

原九项保持 FM1000，G velocity1000/tail250/acceleration500/jerk100，E velocity1000/acceleration500/jerk100，semantic Huber100；192分母、mask/known U/SO(3)、原50步RK4不改。I/AT各755更新、v5退化1115/1039/1268、六比较17340 costs/30 cores全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false。姿态/幅度/表情/自然度NOT_MEASURED、协调NOT_ESTABLISHED、实际E9响应UNKNOWN。

原 neural 最终 RNG/flags、IO11/observer、旧32MiB/180s与helper身份，v79真实Python/helper退出/资源，v83超时STOP/身份/RSS/IO，v92末stage r/h/组装质量、v93 score校准、v94信息充分性/稳定性、v95 dtype/fusion/FTZ/实际别名、v96实际相关事件/大小均保留未知。解析族的上界不清除旧未知计数。v79/v83不补plan/patch/重试/v2/regrant，无准备队列。

552条历史绑定、19条本轮来源逐字节SHA核验，重复保留，无封存载荷读取。模型/数组/前向/AD/数值积分/模拟/更新/远端均0；研究计算/实验准备/LAN传输各0秒。本地手工证明/冻结源/文档哈希非零，整轮墙钟未完整计量；未激活旧余额或新预算。所有后续方法仍须计原九项及姿态/幅度/表情/自然度/协调、参数/调用/BN/RNG/EMA、RSS/显存/FLOPs/IO/时延、准备/传输完整成本；元数据通路成功不算动作质量。

## 唯一下一

**ONE_STOCHASTIC_ROUNDING_SINGLE_CONDITION_INFORMATION_PRIMARY_SCREEN**：一次至多两份原始随机舍入方法与可得官方实现筛查，核验无偏误差是否真的恢复单次 native E 条件的目标信息，保留随机数/状态/跨次相关性、收益与退化及全部代价。只做方法发现与排除错误迁移，无实际 E9 数值根因或实现准入；不建准备队列，不做模型/数组/AD/模拟/远端/训练/新预算，不重开旧路线。
