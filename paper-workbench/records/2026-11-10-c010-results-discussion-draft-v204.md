# C-010 结果与讨论 v204

2026-11-10；承接[v203](2026-11-10-c010-results-discussion-draft-v203.md)。**绑定源图定位完成：在固定20帧prefix的物理输出读出中，剩余3个raw增加与3个cosine下降只能依赖前三个自由手位置20/21/22；晚帧23–33不进入这些crossing计算。** 数值平方界也已完成，但仅为既有表示标量的条件必要界，不是实际位置距离测量。关闭的v203补偿点不重评，0新模型/AD/FK/端点/质量。

## 绑定源与时间支持

精确绑定v203结果、实际后验、`c010_readout_aa`、canonical `fk`、`torch_fk_aa`。AST核验原`np.diff(...,n=order,axis=0)/(1/15)**order`，crossingmask为`i<20 && i+order>=20`，先mask后RMS/向量残差/cos reduction。FK节点递归只改关节祖先，批量矩阵/einsum逐帧；Rotation逐3向量独立及batch算子语义为明确假设，**不是编译内核形式验证**。

令δp_t为固定target与prefix下的新−基点位置差，0..19不变：

| 阶数 | crossing起点 | 原完整位置支持 | 可变自由位置 | B矩阵 |
|---|---|---|---|---|
| D1 | 19 | 19,20 | 20 | [1] |
| D2 | 18,19 | 18..21 | 20,21 | [[1,0],[-2,1]] |
| D3 | 17,18,19 | 17..22 | 20,21,22 | [[1,0,0],[-3,1,0],[3,-3,1]] |

`δDk_cross=Bk δP_firstk / h_k`。三个stencil从原mask与整数前差系数独立生成，与预冻矩阵完全相同；B3 det=1、Frobenius平方和30，RMS三样本使谱平方上界系数30/3=10。六个剩余字段按阶数映射全部落在此支持内，样本支持重叠，不当六个独立动作样本。

这排除了晚自由位置23–33直接造成这六个**输出读出**变化；不排除神经网络参数通过时间耦合同时改变前三点，也不识别历史FM/训练主因。有限跨边界指标不能当free_internal段内抖动证据。

## 可逆向量场与不可逆标量

B3可逆意味着**完整crossing D3向量场保持**才推出前三位置δP=0；标量RMS/误差/cos保持没有该推论。整数反例：三行均取GT=e1、基点=e2、新值=e3，前后prediction norm²=1、cross=0、残差norm²=2相同，而每行δ向量norm²=2非零。该一般指标非单射反例不声称是项目骨架可实现的另一条动作。

## 条件必要位置平方界

固定target时，范数差成本`abs(||v||F/√3-rGT)`与向量残差`||v-vGT||F/√3`均为1/√3-Lipschitz。因此真实算术扩展上：

`|Δcost|² ≤ (10/h3²) ||δP20:22||F²`，即`||δP20:22||F² ≥ Δcost² h3²/10`。

h3使用实现中`float(1/15)**3`的表示值=.0002962962962962963s³；理想h3=1/3375另列。Decimal给出actual−ideal约−3.87100331213343e−21s³，Float区间含0，未虚构Float已分辨此微差。增益平方系数Float包络[113906249.99999997,113906250.00000003]；这不是逐元素浮点除法/归约的误差证书。

下表单位：成本变化m/s³，必要位置平方m²。第一界仅在表示出的报告成本可按真实扩展标量解释时成立；第二界还假设每端点标量误差≤各自原306 guard，使用`max(0,Δcost−2guard)`。**guard不是已认证误差界，两列均不称实际位置距离下界或测量结果。**

| 既有D3 key | 报告成本变化Float包络 | 表示标量条件必要平方界 | 假设guard误差时的条件平方界 |
|---|---|---|---|
| GT20_std002/world/RightHand/prefix_crossing/derivative3 | [0.08929161075090518, 0.0892916107509052] | [6.999608669841346e-11, 6.999608669841361e-11] | [4.032597872033224e-11, 4.032597872033237e-11] |
| GT20_std002/world_vector/RightHand/prefix_crossing/derivative3 | [0.10907690485595366, 0.10907690485595369] | [1.0445231208080995e-10, 1.0445231208081015e-10] | [5.7691548333445893e-11, 5.7691548333446035e-11] |

两行六项Float/80位有向Decimal资格通过；这些数值界较弱且有条件，主要新增证据是精确的时间支持定位。实际δP数组、FK/归约误差、剩余D3一阶/有限分摊仍未知，不能由上界较大推存在可行方向或独占曲率。

## 收益、退化与准备拒绝

没有新动作质量。v203十目标finiteDOWN，但完整30620DOWN2crossD3UP3非零UNRES281EXACT/raw22降3cross升；cos6升3cross降21exact、半D2收益差约1.494815e−5未达及固定提议关闭，均保留。自然度NOT_MEASURED、协调NOT_ESTABLISHED、旧neural最终RNGflags未知不回填。

准备v1清单误将本地readback路径额外列为远端输入，预检拒绝，**0研究激活/worker/claim/模型ADFK、CURRENT未改**；远端检查输出目录不存在、无活动Python。v1所有源码/冻结SHA/远端准备和preparation_STOP保存。改用已上传且SHA一致的4JSON副本，在v2继续同一工作单元；唯一实际研究worker只激活一次，未重试失败研究worker。此前本地检查命令另有一次shell解析错误、未连接远端，也如实留在准备记录。

拒绝准备阶段计时未发出，保持`UNKNOWN_NOT_EMITTED`；已知本机命令wall3.1393842秒不代替它。恢复检查wall2.5015481秒、本地解析失败wall.2898685秒、初始probe2.250秒单列，均不混入研究whole；本机工程/协调/审查/发布未完整计时非零。

## 全部代价与当前状态

固定.158主机账户/原指纹，3绑定审查/6gate/12源角色负fixture后一次激活。新30whole/15worker/15exit/soft12，CPU1/RSS256MiB/input4MiB/output单总1MiB/family32GiB/freeRAM16disk48/prep180分计，0CUDA/数值库/模型/AD/FK/FD/QP/端点/旧点重评。whole **3.328秒**、worker **1.062秒**、退出回读 **1.172秒**、v2准备传输 **2.281秒**分别计。

4JSON哈希输入281082bytes；completion前输出65306、11回读总66026bytes；RSS采样peak24395776、最终24399872bytes分列（最终略高，不改写原peak）；worker/external family峰18846570592/18846248411bytes分列，2次family全扫。Python RNG未变、无数值模块，资源PASS/native双0/无强杀/noalive/11输出SHA通过。

5889继承绑定逐字保留，另绑定v1所有准备文件。全部旧数据权重/SHA/STOP/claim/未知计数、I/AT/讨论v5及v203关闭提议保持；v194/v188/原neural未知不回填。无活动worker/队列/余额，旧3小时不carry，不改默认推理、不commit/push、不操作其它主机。

## 唯一下一步

`BASELINE_FIRST3_FREE_AA_FIXED_RIGHT345_LATE99_COMPENSATION_SINGLE_FINITE_UNIT_OR_CLOSE`：本轮源证据支持一个**新域**——右345仅帧23–33的99个AA坐标可动，帧0–22保持基点预测；20–22不是额外GT，不更改已知prefix。原评分prefix、free_internal起点、样本/所有成本均仍为20，故22/23内部接缝不会被移出指标。v203固定提议继续关闭，不重缩放或修补它。

复用已保存10×126物理梯度bank，按原row-major次序丢前27坐标得到10×99，0新AD/FD。两crossing D1目标的masked梯度须精确0，solver中以结构恒等/要求0代替不可能的严格下降；其它8目标沿用原guard与半D2目标，全部十原行仍实际delta后验。精确重复只合并solver最强目标，一次非负最小范数SLSQP零初始64iter/ftol1e−12、原AAcap=.0008910662860328071rad，不换权重/解/剂量/重缩放。

同原native2root/baseline306/目标/prefix/物理AA基点SHA与bank一致后，实际表示端点的99支持/0..22基点保持/十后验/原cap先过才一个新物理端点全306/30cos；native9/E仍held-model复制。所有原crossing D1–D3 norm/vector/cos须精确baseline，左/cold/target保持；检验D2有限收益≥.5旧v201且0resolvedUP，所有rawUP阻止联合不退化/质量宣称。原free_internal D3等仍全记，失败关闭这份新域固定提议，不称域不可行，不自动扩基。

完整bank掩码/原生身份/单QP/实际后验/全部有限/finally一单元工程和4绑定审查及99顺序、零cross梯度、baseline非GT20–22、评分起点20、cap/solvertruth/full306负fixture先过。新≤180whole150worker15exit原CPU4RSS16CUDA10/11input8output4单1family32/freeGPU10RAM16disk48/prep180分计、forecast≤60worker；native2/AD0/FD0/Gram55+post10/QP1×64/AA点≤1/SciPy≤5/Torch≤5，0旧端点FK/候选NN/G参数拷入训练。完整恢复/native/noaliveSHA退出，预算不carry，本轮不发下一预算。

证据：[源与平方界证书](../../logs/c010_prefix_stencil_bound_CPU_20261110_v2/readback/scalar_certificate.json)、[数学角色说明](../../logs/c010_prefix_stencil_bound_CPU_20261110_v2/proof.json)、[未激活准备STOP](../../logs/c010_prefix_stencil_bound_CPU_20261110_v1/preparation_STOP.json)、[全部代价](../../logs/c010_prefix_stencil_bound_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_prefix_stencil_bound_complete_JSON_20261110_v1/final_state.json)。
