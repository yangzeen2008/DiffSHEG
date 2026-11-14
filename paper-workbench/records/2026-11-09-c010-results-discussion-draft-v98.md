# C-010 结果与讨论 v98：随机舍入无偏不等于单次条件信息充分

2026-11-09。完成 ONE_STOCHASTIC_ROUNDING_SINGLE_CONDITION_INFORMATION_PRIMARY_SCREEN，接续[v97](2026-11-09-c010-results-discussion-draft-v97.md)。[证据入口](../../logs/c010_stochastic_rounding_condition_information_primary_JSON_20261109_v1/final_state.json)、[来源绑定](../../logs/c010_stochastic_rounding_condition_information_primary_JSON_20261109_v1/input_bindings.json)、[整页核验](../../logs/c010_stochastic_rounding_condition_information_primary_JSON_20261109_v1/visual_verification.json)。两原始方法、官方固定源码及手工信息反例；未执行下载代码、模型、数组、AD、数值模拟或远端。

## 结论与减少的不确定性

**距离加权 mode1 的无偏算术不能认证单次 native E 条件保留 G 目标信息。** 同一明确参考通道可给 SR部分拆开RN别名、仍不完全恢复，以及SR把RN可区分状态混合并严格损害原九项的两向例。两原文支持特定算术收益，也保留退化与状态/模拟成本。因此直接迁移作为 E9 信息修复或动作修法 NO_GO；实际数值主因未知，不重开已关闭准备/训练路线。

## 1. 原始论文与版本边界

[Connolly–Higham–Mary2021](https://epubs.siam.org/doi/pdf/10.1137/20M1334796)的 mode1 按相对距离随机选邻值；mode2等概率，一般不无偏。误差是 mean-independent 而非 independent；相应线性代数概率界不能替代非线性网络/单次目标充分性。Fig7.1/7.2在累加停滞例中受益，Fig7.3中RN略准，往返恒等式等性质可失效。

[Higham–Pranesh2019](https://epubs.siam.org/doi/pdf/10.1137/19M1251308)区分逐标量舍入与高精度kernel末舍入。Table6.6：100个100×100 fp16线性系统，mean backward error RN5.24e-4、SR1 6.86e-4、SR2 9.09e-4；不是普遍改善。Table6.4两次partial sum相等并不认证SR停滞。其纯MATLAB LU模拟相对double约一个数量级开销，不是CUDA/E9成本。

出版社PDF网页可读，但两次本地直连均403；已保留失败。取得作者最新列出的[2020-08-10预印本](https://eprints.maths.manchester.ac.uk/2778/1/paper.pdf)与[2019-07-02版本预印本（07-04入库）](https://eprints.maths.manchester.ac.uk/2723/3/MIMSpaper.pdf)，各21/19物理页含cover。其SHA分别6947e0a1…547fac、80f3725e…a3c0b，只代表这些作者版本，不冒充出版社字节。完整相关10页视觉核验：定义/mean independence/三幅收益退化图、kernel模拟/rounding表/harmonic/Euler/100系统表；表号与上述值另对照出版社文本。未阅读第三种原方法或用二手代码补齐。

## 2. 官方实现核验与完整状态成本

[higham/chop固定提交](https://github.com/higham/chop/tree/906c31e653ad610effb2402f567b2dab69518176)取得chop.m、roundit.m、float_params.m、readme.md、license.txt五文件，全部原字节Git blob与SHA256吻合。此提交不等于论文实验历史版本。README卷页与出版社不一致，采用已验证DOI/出版社41(5):C585–C602，原差异保留。

源码 mode5对应距离加权，mode6等概率。roundit只为非整数fraction位置调用randfunc(length(k))，默认MATLAB rand；normal/subnormal分组、mask/shape/call-order改变都会改变draw消费。chop持久保存fpopts/t/emax；output仍为输入的single/double host类型，不实际打包低位存储。custom randfunc不自动满足新鲜均匀条件draw；可选bit flip默认off，但启用时另用全局rand/randi。mode5范围外clamp/flush也不受“处处无偏”认证。

中间abs/floor/ceil/log2/pow2、索引mask与buffer带来额外计算/内存；GPU/PyTorch wrapper、吞吐/RSS/FLOPs均未认证，也未执行任何官方测试。不能把模拟器函数调用当作真实低精度逐算术或硬件随机舍入。

## 3. 手工：无偏均值与单次条件目标是不同命题

设相邻normal数L/U、d=U-L、theta=(c-L)/d。理想mode1给E[Y|c]=c、Var(Y|c)=d²theta(1-theta)。这只规定forward均值，不给reverse target-law equality p(B_G|G,Y,A)=p(B_G|G,Q,A)。单标量精确c的RN平方误差为d²min(theta²,(1-theta)²)，SR期望平方误差通常更大；此算术比较亦不直接决定下游九项。

沿用v96 source-legal K0静态Gaussian/full G/A与E输入bins，H(q)=3/4+q/4、t=1/2，其他E field0；只把最后精确结果的RN替为mode1，所列field/product均精确可表示。此为手工条件参考subpopulation，非新数据筛选或真实E9量化实验。

正例 q_a=1、q_b=1+2u：H分别1、1+u/2。SR(q_a)=1；SR(q_b)以3/4为1、1/4为1+2u。两者均无偏。有限full G下两个bin皆有正质量、原九项FM+Huber roots不同，Y=1仍合并相关信息，因此相对FULL_Q风险严格正。在只保留这两个bin的参考subpopulation，RN是常条件，SR偶尔揭示q_b，能部分降低RN的Bayes风险，却非完全信息恢复。

反例取p≥4、q_a=1+2u、q_b=1+6u（均在v96内部cell），field分别3u/9u、乘1/2精确。H=1+u/2、1+3u/2，位于输出cell[1,1+2u]的1/4、3/4处。RN返回不同邻值，完全识别该二bin身份；SR从两个bin都可返回两个值，支持重叠。给定完整G后，v96有序bin-law仍使a_b*>a_a*，所以

    Delta R_9(SR vs FULL_Q) ≥ A_t E Var(a_Q*|G,Y,A) >0,
    Delta R_9(RN vs FULL_Q)=0.

这里使用真正FM+Huber最优root，非posterior mean。所有G帧共用endpoint使原四项G temporal/tail为0；E-only原项保留并在信息观察者差值中抵消。它证明SR/RN没有普遍九项优劣序，而非实际jerk/幅度/协调结果。

## 4. 放置位置、重复draw和动作边界

若上游计算已经把两个状态坍成同一精确0，末尾mode1不能补回；精确可表示数不被SR改变。在现有RN之后再做SR也不等于在信息丢失之前替换舍入。有限重复独立draw仍有共同all-low/all-high事件；无穷平均是另一个观察和成本极限。缓存C重复舍入/平均并不自动增加模型调用，而每个draw各跑G会增加；两者均未实现。

固定input的无偏不等于复用随机数后的自适应条件均值仍满足原定理，也不推出E[G(Y)]=G(E[Y])。跨帧/跨RK4调用/条件分支的RNG相关性、checkpoint与恢复、BN/EMA/flags及range策略必须单列。更低jerk或loss仍可能来自少动/共同偏移，不能据算术无偏宣称联合改善。

## 5. 收益、退化、旧证据与费用

保留原文的停滞/累计误差收益及明确退化；不把这些算术实验当动作证据。一个假设的“每joint调用一次末条件SR”在原50步RK4/每窗200调用下，有200×34×51=346800个全E候选标量；若明确仅14个自由帧则142800个。actual nonrepresentable/RNG draws未知；这是设计计数，不是已执行工作。放在field/product或多次draw则另增代价。所有原九项、姿态/幅度/表情/自然度/协调、参数/调用/BN/RNG/EMA、RSS/显存/FLOPs/IO/时延/准备/传输仍需完整计。

原FM1000，G velocity1000/tail250/acceleration500/jerk100，E velocity1000/acceleration500/jerk100，semantic Huber100；192分母/mask/known U/SO(3)、原默认50步RK4不改。I/AT各755，v5退化1115/1039/1268、六比较17340 costs/30 cores全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false。姿态/幅度/表情/自然度NOT_MEASURED、协调NOT_ESTABLISHED、actual E9 responseUNKNOWN。

原neural最终RNG/flags、IO11/observer、旧32MiB/180s与helper身份、v79真实Python/helper退出/资源、v83超时STOP/身份/RSS/IO、v92末stage r/h/组装质量、v93 score校准、v94信息充分性/稳定性、v95dtype/fusion/FTZ/别名、v96相关事件/大小、v97实际数值损失份额全部保留未知。v79/v83不补plan/patch/重试/v2/regrant，无准备队列。

571条历史绑定、33条本轮来源绑定逐字节SHA核验，重复行保留；两作者PDF和五官方raw源哈希真实，失败/版本差异/初始末newline差异保留。模型/数组/量化器/AD/模拟/更新/远端均0，研究计算/实验准备/LAN传输各0秒。文献下载/提取/渲染分别计入收据，本地分析/文档工作非零且整轮墙钟未完整计量；未激活旧余额/新预算，文档CPU成功不算动作质量。

## 唯一下一

**ONE_SHARED_ROUNDING_DRAW_TEMPORAL_CORRELATION_REVIEW**：一次冻结源/手工joint-law审查，相同逐帧无偏边缘在独立draw与共享draw下是否有不同时间损失，区分固定输入无偏与adaptive条件均值，给正反例及共同偏移成本。只补跨帧/调用相关性机制，不指认为实际E9误差、不选rho/sigma，不跑模型/数组/AD/模拟/远端/实现/训练或新预算，不续旧准备。
