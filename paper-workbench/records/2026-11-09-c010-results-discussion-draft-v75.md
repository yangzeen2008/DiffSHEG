# C-010 结果与讨论 v75：E状态误差与场误差有不同通路；改善E不保证固定G改善

2026-11-09，完成[v74](2026-11-09-c010-results-discussion-draft-v74.md)唯一后续的冻结三角状态误差传输审查。**新结果是自由E条件偏差δc=P_E(δe−tδv_E)，以及同一50步RK4上的完整补偿反例：E场和E终点误差都变小，固定G终点误差仍可增大。** 反例限一般条件场的手工实数代数，实际E9是否存在补偿偏差仍UNKNOWN；没有模型、数组、权重、模拟、AD、远端或新执行预算。

v71已明确detach不阻止重跑前向值变化。本轮保留该基线，不把它重复计为新发现；新增的是把当前状态误差与预测场误差分开，并闭合到多stage完整采样终点。所有旧STOP/claim/SHA及原neural未知保持，不重开v73或旧VJP。

## 冻结路径与两个不同的误差

原UniDiffuser._forward_impl先对Mel做共享编码，E只接表达状态与共享/人物/HuBERT等条件；G接gesture状态以及拼接的E条件。FM路径sqrt_alphas=None，原配置fm_expression_condition=x0、prefix开启；代码先计算(expression−t·exp_noise_t).detach()，再用known mask把对应条件替换为提供的expression_y.gt。G预测不反馈到同次E调用。模型返回顺序为(G,E)，下文为了显示三角结构改用状态顺序(e,g)。[源路径证书](../../logs/c010_triangular_state_error_transport_JSON_20261109_v1/source_path_certificate.json)、[原始冻结模型源码](../../logs/c010_triangular_state_error_transport_JSON_20261109_v1/models__transformer.py.source.txt)。

固定t、所有音频/人物/HuBERT、prefix值和mask。令E=f_E(e,t)，C(e,t)=K_E y_E+P_E[e−t f_E(e,t)]，G=f_G(g,C,t)，P_E=I−K_E。这里y_E是提供的已知上下文，不把变量名gt当作自由未来标签。

比较两次重执行，在同一t及同一prefix下，**有限差恒等式**为

δC=P_E[δe−tδE]，δE=f'_E(e+δe,t)−f_E(e,t)。

这不要求神经网络可微。若只改E预测场、保持当前E状态不动，则δC=−tP_EδE；但完整采样改了E之后，δe会随先前stage累积，不能再把它设为0。t→0只消去显式−tδE项，不消去δe；源代码最后一个RK4 k4在t=0仍会把E状态作为G条件值。

若两次提供prefix也不同，公式还要加K_Eδy_E；本轮所有反例和结论固定prefix，不隐藏该额外通路。known条件位置的误差被mask覆盖，不表示自由E条件改变不能经G时间注意力影响其它输出位置。

## 前向值的三角状态Jacobian

仅在实数延拓可微处，令A=P_E D_e f_E P_E，D=P_G D_g f_G P_G，L=P_G D_C f_G P_E，分别指投影后的自由状态/条件导数。在这些自由子空间中，重执行值函数的联合状态导数为

J_value = [[A,0],[L(I−tA),D]]。

若E还有保持输入状态不变的内禀场残差r_E，则条件的一阶变化是(I−tA)δe−tP_Er_E；G还要叠加自身状态/内禀残差。这里的D_C f_G是整个时间张量的算子，未假设逐帧独立，也未计算其数值。

**J_value不是原PyTorch图返回的AD矩阵。** detach会切掉图内C对E状态/参数的导数，而多次重执行的值仍可变化；以图内零梯度替代上式会把实际条件值通路漏掉。本轮没有调用AD、VJP、有限差分或拟合Jacobian。[手工传输证书](../../logs/c010_triangular_state_error_transport_JSON_20261109_v1/value_transport_derivation.json)。

两个源级边界避免过度解释：L=0时G不读取该扰动方向；或某方向上A=I/t时，E状态误差在x0条件中一阶抵消。反过来，单纯减小A的范数未必减小L(I−tA)。这些是条件命题，不证明当前E9的L或A取值，也不把E预测误差与A大小混为一谈。

## RK4 stage内的传播，而非单点因果替代

沿一条固定条件参考路径，在每个已夹持stage使用上式的J_s，扰动场为r_s。以自由联合状态误差S_i起步，四个stage的一阶变化为

d1=J1 S_i+r1；
d2=J2(S_i+h_i d1/2)+r2；
d3=J3(S_i+h_i d2/2)+r3；
d4=J4(S_i+h_i d3)+r4；
S_(i+1)=S_i+h_i(d1+2d2+2d3+d4)/6。

已知状态每stage按同一提供prefix重置，故这些量只在自由子空间写出。各J_s可以不同；这是源程序的线性化关系，不是无条件的有限误差等式。全局抵消、放大或G自身偏差需要跨stage信息，v74的单中点双向不充分性保持。

## 完整采样的补偿反例：E改善、G退化

以下使用与原代码一致的x0条件、自由空间投影和50步RK4；不依赖单个τ=0.5点。设自由E/G初始噪声为任意固定z_E、z_G，参考干净终点均0；取非零b_E和固定线性映射T:E_free→G_free，b_G=T b_E≠0。所有已知上下文、噪声和其它输入固定，GT修补只作用于known。定义一般条件场：

参考E场E*=z_E；旧E场E_old=z_E+b_E；新E场E_new=z_E。

**两次都保持同一G场** G(g,C,t)=z_G+T C+b_G，不改其参数或规则。它的正确参考场是z_G，但在干净条件C*=0处有偏差b_G。

常值E场使RK4的每个stage都精确落在线性E路径上，在手工实数解释下：

e_old(t)=t z_E+(t−1)b_E，C_old=e_old−tE_old=−b_E；
e_new(t)=t z_E，C_new=0。

因此旧G场为z_G−T b_E+b_G=z_G，旧G终点为0；新G场为z_G+b_G，新G终点为−b_G。E旧场误差b_E在每个stage都被新模型降至0，E终点误差也从−b_E降至0；**G终点误差却从0变为−b_G**。

该结论由常值场和RK4 stage归纳得出，任意步数的实数RK4都成立，尤其覆盖源50步；没有运行积分。b_E/b_G均可只占自由坐标，不被known硬替换清除，原配置blend和repair关闭。未认证FP32逐位结果、模型参数可实现性、真实偏差分布或发生频率。[完整反例证书](../../logs/c010_triangular_state_error_transport_JSON_20261109_v1/full_solver_compensation_counterexample.json)。

由此，**H_E_FIELD_AND_ENDPOINT_IMPROVEMENT_GUARANTEES_FIXED_G_ENDPOINT_IMPROVEMENT=false**，范围为具有该三角x0条件形式的一般条件场。它不证明E9确有补偿，也不推翻某次实际E/G联合改善；它只排除把“E更准”当G改善的充分条件。相反方向也不能推出：G原先靠错误E偶然抵消偏差，不表示应故意保留或扩大E错误。

## 可筛选机制、质量代价与唯一下一

保留一个新的可证伪机制候选：**固定G可能适配了有偏且具时间结构的E预测条件，改变E分布会解除既有补偿。** 当前源码证明G读取该条件，反例证明该机制逻辑上可行；E9是否实际如此仍未知。不存在重新准入I/AT、cancel-detach、VJP或追加训练的直接实证。

单stage同G状态下，若G对条件有局部Lipschitz上界L_C，则||δG||≤L_C(||P_Eδe||+t||P_EδE||)。减小右端只改善上界，不给出实际G误差的单调排序；G自身偏差与条件偏差的交叉项可能为负，反例正是该抵消。没有估计L_C、抖动、物理幅度、表情、姿态、协调或自然度；不能用场误差/端点proxy替代这些质量证据。

本轮仅来源、元数据和手工代数，0数组/权重/模型/仿真/AD/远端/新预算。收益是明确两个E误差通路及端点反例；没有动作收益，也没有实际质量退化测量。原50步RK4每窗200 joint NFE、其它完整评估成本仍需保留；未增加任何执行任务。I/AT各755更新、v5回退1115/1039/1268、六比较17340成本/30核心、H_P_DEFICIT_ONLY=false和全部旧STOP/SHA/claim/null/未知保持。

唯一下一为**ONE_CONDITIONING_AUGMENTATION_PRIMARY_SOURCE_TRANSFER_SCREEN**：最多核验两项原始级联生成方法及其官方固定源码，筛选“训练时条件增强是否能缓解上游预测条件失配”这一机制，保留原生收益与退化，明确其条件来源/噪声结构/训练和推理代价。重点检验独立同分布扰动能否替代本系统有偏、跨帧且与目标相关的E残差；不能凭别的任务成功就移植或宣称保留幅度/协调。仅来源研究，不开实验、重试实现或训练，不修改默认推理。[下一单元](../../logs/c010_triangular_state_error_transport_JSON_20261109_v1/next_single_unit.json)。
