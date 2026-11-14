# C-010 表情直接目标：二次项不必压幅，原前缀两侧一致，Huber可改变条件最优读出

2026-11-08。完成[讨论v8冻结问题](../../logs/c010_causal_synthesis_v8_JSON_20261108_v1/next_expression_objective_question.json)的源码核验、条件正规方程及三个固定精确对照。

**原E时序平方项并不因惩罚导数就必然把条件最优曲线低通或压幅；原噪声prefix也没有只钳制预测侧、遗漏目标侧的问题。非二次Huber则能改变条件最优读出，并可在E直接目标的精确总体最优处产生非对称Jacobian。** 这不证明实际Huber造成了抖动或幅度失配，不删除/替换任何损失，不重开旧消融。

本轮没有项目数组、模型、随机抽样、VJP、更新、远端角色或质量测量。所有一般结论限于下面明确的E直接输出空间，不是有限共享网络或完整九项的最优性证书。

## 一、原源码消除了一个关键歧义

原config/protocol/source ZIP先按正式backend定义核对大小/SHA，六个源成员再按protocol逐SHA核验，只作文本/AST解析。原trainer f1031670…、FlowMatching 984d8663…、transformer 71523cfd…保持；没有导入或执行生产模块。

完整证据含函数原文、行号、AST和输入SHA，见[source_evidence.json](../../logs/c010_expression_direct_objective_CPU_20261108_v1/source_evidence.json)。调用链是：

1. make_training_prefix_condition生成给定prefix c；其值可为clean加std=.02的context噪声，mask按原prefix20/unconditional .2合同生成。
2. **FlowMatching.training_losses先令x0=where(mask,c,x_start)**，再构造桥、target_v，并返回target_x0=x0。自由未来目标不变，已知目标已是同一c。
3. trainer.forward把该target_x0保存为self.real_x0。
4. backward_G的temporal_prediction经anchor_known_prefix再次在预测侧填入同一c；joint expression时序函数比较它与self.real_x0，而非未经处理的原motions。
5. future_derivative_mask包括最后端点为自由的跨边界差分；两侧已知部分相同，不会因此多出c−clean_prefix的残差。

anchor_known_prefix的target参数没有被函数体使用，**单看这一个函数会漏掉上游已修改目标的事实**。本轮排除了该具体两侧不一致怀疑，没有把它报为bug或先写修复。

这不证明context噪声无影响：给定噪声prefix的条件分布、有限学习和推理历史分布仍可能不同。所排除的只是上述具体仿射目标错配，不能据此恢复已关闭反馈/已知表情屏蔽路线。

## 二、cold和warm的二次部分具有同一个条件均值解

固定0<t<1和E分支实际可见信息I：全部当前X_E、时间、该分支的外部音频/人物、prefix/mask/长度等，不加入当前X_G。主项expr_weight=1。将有效自由E坐标展开为向量，写其clean预测为m、原自由目标为Y_F，mu=E[Y_F|I]。

令U把自由坐标嵌入完整序列，K嵌入已知坐标；c为实际给定的E前缀。原路径中：

    temporal_prediction = U m + K c
    temporal_target     = U Y_F + K c
    prediction-target  = U(m-Y_F)

c即使有噪声也在差分前逐值抵消。cold时K为空，公式相同。主速度残差在自由坐标上等于−(m−Y_F)/t。

令S为固定face_std缩放、D_r为原一/二/三阶线性差分、W_r包含原有效导数帧及等样本/通道归约，A_r=W_r^(1/2) D_r S U。给定这些mask/长度等后，二次E直接风险可写成：

    R_quad(m|I)=E[(m-Y_F)^T Q(I,t)(m-Y_F)|I]
    Q=alpha(t) I + sum_r lambda_r A_r^T A_r
    alpha(t)>0，lambda_r>=0
    R_quad(m|I)-R_quad(mu|I)=(m-mu)^T Q(m-mu)

因此mu是唯一最优解。主项保证正定；不需要依赖差分算子的满秩，也不需要从统计文件反推真实支持。代码实际要求face_std为正，但证明不靠其提供主项的正定性。

关键前提是“预测与目标差分误差”，不是单独惩罚预测的||D m||²。后者会产生熟悉的平滑偏置，不能拿来替代原代码。

权重/度量仍会改变误差方向的曲率、有限函数类内的折中和有限优化速度。上述恒等式不保证有限UniDiffuser达到mu，也不证明真实模型没有欠幅。训练样本/掩码的归约须固定于所分析条件；不能把不同信息类或随机批内表示悄悄当成同一个可达估计器。

## 三、若前缀真的不一致会发生什么，以及为何当前不是该例

一个已知/一个自由标量的反向控制：假设预测差分为m−c，而目标仍为Y_F−Y_K，风险为alpha(m−Y_F)²+lambda[(m−c)−(Y_F−Y_K)]²。其条件最优解是：

    m*=mu_F+lambda/(alpha+lambda)*(c-mu_K)

固定alpha=2、lambda=3、c=.1、mu_K=0、mu_F=.5，得到m*=.56，确实偏离.5。这个对照说明核对两侧很必要。但原FlowMatching已将目标已知部分改为c，正规方程中的这项随即消失；不能把这个反例当成实际代码的事实。

另一个固定二维正定度量对照Q=[[5,-3],[-3,5]]，目标(0,1)/(2,-1)的概率为1/4、3/4。最优仍为均值(3/2,-1/2)，梯度为0；固定偏移(.1,-.2)的超额风险为37/100。它核对非对角度量不自动改变均值，不是模型试验。

## 四、保留原Huber后，不再能无条件保证条件均值

原x0项形状是delta*SmoothL1(Gamma*(m−Y_F)/delta)，delta=.1、Gamma=sem+1，作用在同一归一化误差的两侧。其条件一阶方程为：

    2 Q(m-mu)
      + beta E[Gamma * clip(Gamma*(m-Y_F)/delta,-1,1) | I] = 0

乘法、clip逐坐标。原sem来自batch监督字段；没有证据可把它在I内直接当作固定常数，或假定它独立于Y。即使Gamma固定，非对称条件残差通常也不能把Huber期望梯度写成常数乘(m−mu)。若条件残差围绕mu对称且对应权重对称，则mu仍可能是解；不能反过来宣称所有Huber都必然偏移。

在有限条件矩下，主项的强凸性还给出保守值误差界：

    ||m*-mu|| <= beta/(2 alpha) * E[||Gamma|| | I]

原主项与x0项共享192通道/自由帧归约，故beta/(2alpha)=.05*t²。这个界带有未知条件语义量，不是实际误差测量、Jacobian界、物理幅度界或主因份额；小值误差也不能自动控制输入导数。

### 一个与原相对权重相容的非Gaussian反例

只取一条E通道的34帧，令Y=S*u，u=(1,2,1,...,1)，S为概率1/5取1、4/5取0；其余E通道恒0。沿原独立Gaussian桥，在t=.5、X_E=u/4时两个似然相等，posterior p=1/5。固定Gamma=1，原主/x0相对系数除去共同归约后为alpha=4000、beta=100。

在一个包含p=.2的开邻域，最优点处两类Huber残差均在各自饱和区，因而：

    mu=p*u
    m*=p*u - beta/(2alpha)*(1-2p)*1
    m*(p=.2)=(.1925,.3925,.1925,...)
    m*-mu=−.0075*1

常数偏移被三个时间差分全部消去，因此任意原正时序权重、固定通道scale和cold归约下，三个二次项的条件梯度在这里仍是0。主项与Huber的每个自由坐标梯度分别为−60、+60，总梯度0；严格凸性使它成为E直接五项的唯一条件最优，而非仅某个非最优驻点。

posterior的输入导数为grad p=[(1−t)/t²]p(1−p)u。前两个帧坐标的读出Jacobian为：

    J=[[41/125,82/125],[81/125,162/125]]
    J12−J21=1/125=.008

所以**E直接目标在自身精确最优处也可以出现非对称读出**，不需要假设有限优化失败。该参考在看到E9测量后构造，只用于存在性；.008与此前实测数值接近不是拟合、独立确认或实际Huber归因证据，没有做参数搜索。

此例的时间差分与mu完全相同，仅多出随输入变化的DC偏移；它不证明中心化运动幅度缩小、抖动变差、联合输运正确或信息丢失。更不能将这个E直接最优当作完整九项/真实网络可达最优。

## 五、可省去一种没有判别力的模型探针

对同一实现的自由误差r=m−Y_F，逐样本E主项输出梯度为2alpha*r。二次辅助梯度为2A^T A*r，它们的Euclidean点积是4alpha*||A*r||²>=0。Huber辅助也满足r_i*Gamma_i*clip(Gamma_i*r_i/delta)>=0。因此在上述一致目标/有效坐标条件下，测“E直接辅助是否在输出空间与主项负对齐”只会重现这个代数事实，不应专门发模型调用。

参数梯度点积包含网络Jacobian的度量，未必仍非负；原Adam、clip、共享音频和G损失也未被此恒等式认证。E直接输出项的分析不等于完整前向数值标量的最优性：G输出数值依赖detach的E特征，但该显式梯度被截断，共享音频参数仍受G影响。这些仍是具体未知，不能由本轮给出主因判决。

## 六、完成证据与因果取舍

[标准库脚本](../../assets/analyze_c010_expression_direct_objective_v1.py)一次原生退出0，.10557810000000001秒，低于冻结5秒；六源/必要函数和三个固定对照已完成，详见[result.json](../../logs/c010_expression_direct_objective_CPU_20261108_v1/result.json)、[final_state.json](../../logs/c010_expression_direct_objective_CPU_20261108_v1/final_state.json)。一般条件期望/强凸推导为上面的书面证明，不声称代码是形式化证明器。

没有Torch/NumPy、项目数组、模型、随机抽样、VJP/更新、SSH或新质量。仅本地短命令原生完成，未另登记创建身份，不补生命周期认证。

本轮排除了具体噪声prefix两侧错配，也反驳了“原E时序平方项必然改变条件均值/压幅”的笼统解释；同时证明实测非Bayes几何也不能单独诊断优化失败。原Huber/语义、有限模型、共享梯度和G的非线性物理项仍未在真实条件分布上归因，不从反例推出删/换loss或追加训练。原I/AT全收益退化、五核心/2890成本、自然度/协调及历史neural最终RNG/flags UNKNOWN和全部STOP保持。

## 唯一下一完整单元

不继续扩有限先验/Huber参数网格，也不发必然非负的E输出梯度探针。下一只量化**原已实现的E二次误差度量**，区分“目标均值不变”与“实际有限误差方向的曲率几乎等权/显著各向异性”。

原[std²主项候选](2026-11-07-c010-primary-scale-channel-semantics.md)针对G主CFM权重并已收束；本项不改权重、不提出补偿公式，也不由保存std推原始方差/退化支持。已有bank中face_std是损失真正使用的尺度，虽不能恢复原始支持，仍足以计算字面损失的曲率，目的不同于已结束的小统计支持鉴定。

按[固定后续问题](../../logs/c010_expression_direct_objective_CPU_20261108_v1/next_literal_E_metric_question.json)，在指定远端一次独立有界CPU单元，只读已绑定bank的face_std一个成员，计算原34帧cold与prefix20/warm的完整二次输出度量谱，固定t=.5并给解析时间依赖，不扫t/参数或发模型。比较各通道时序最大曲率是否超过主项曲率的自然界1，保留全部谱/通道及数值边界；这个比较不是质量门。

不能把该输出度量谱当作网络Hessian、Adam实际条件数、梯度贡献或物理质量成本；Huber局部曲率和G四物理项不在此计算。需要完整新role/精确白名单/资源/创建身份与退出，沿用固定主机和原共享quota；实现、局部矩阵检查、真实一次CPU读回及记录合为一个工作单元，不另拆准备循环。新CPU root/claim本轮未创建，不借本轮源码分析读取数组。
