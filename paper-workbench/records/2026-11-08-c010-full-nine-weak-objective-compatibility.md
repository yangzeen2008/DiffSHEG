# C-010 原完整九项与弱传输目标：保留clean辅助项仍有相容性缺口

2026-11-08。接续[固定弱核梯度参考](2026-11-08-c010-structured-kernel-gradient-resolution.md)，完成冻结源码及解析相容性检查。**不能从“弱主目标允许正确三角传输T”推出“替换主FM后，原八项辅助也允许T”。** 按原SmoothL1形状推导，原x0项在固定Gaussian参考的T处仍有非零手势方向梯度；这不是把Huber偷换成MSE所得的结论。

实际完整九项在真实网络中的总梯度、四项手势物理辅助的抵消及主要根因份额仍UNKNOWN。本轮不删除损失、改读出、调权重或启动训练。

## 一、读的确实是正式使用的源，而非当前近似实现

从原完整入口definition的backend_spec解析原config、protocol及211288字节source_snapshot.zip，先核对三者原SHA/大小。只读以下六个源成员，并核对protocol逐成员SHA：trainer、FlowMatching、UniDiffuser、training_safety、temporal_training及prefix_conditioning。源码ZIP位于原协议目录，但本轮只读已授权冻结源，不读取该目录的动作/评分或封存输出。

trainer SHA为f1031670b05043a06773a84b680ae143ab99b00c5e247453418649f21f395524，flow为984d866307318913b2e319e5eb70c2544ba08f8e926ea342eaf11404c07bfe7e，transformer为71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df。六成员及必要适配器绑定、函数原文/行号/AST摘要见[source_functions.json](../../logs/c010_full_nine_weak_compatibility_CPU_20261108_v1/source_functions.json)。只做AST解析，不导入或执行生产模块。

正式I/AT路径都取原完整九项；旧A_nine/B_four槽名不代表此次移除损失。原epoch10–14满足epoch>-1，全部下列九项开启；rot_6d=false使正交项关闭，diversity_weight=0使多样性项关闭。没有额外的第十项。

## 二、九项的空间、权重和梯度通路

| 项 | 权重 | 源码实际量 | 归约与通路 |
|---|---:|---|---|
| loss_model_pred | 1000 | 归一化状态速度v与Z−Y的逐坐标平方差 | 192通道平均（expr_weight=1），再等样本自由帧平均；E/G均有直接监督 |
| loss_vel_rec | 1000 | SO(3)相邻旋转Log向量之差的MSE | 手势关节权重＋条件帧权重，导数末端自由帧mask；作用于手势clean读出 |
| loss_temporal_tail | 250 | arm-chain关节的角速度向量平方误差top 10% | 每样本有效帧/关节条目top-k；不是上一项的加权均值 |
| loss_acc_rec | 500 | 相对旋转Log角速度的一阶差分误差 | 手势同类归约，二阶mask |
| loss_jerk_rec | 100 | 相对旋转Log角速度的二阶差分误差 | 手势同类归约，三阶mask |
| loss_expression_vel | 1000 | 表情系数一阶差分MSE | 先乘精确face_std回原系数单位；51通道平均、等样本自由导数帧平均 |
| loss_expression_acc | 500 | 表情系数二阶差分MSE | 同表情归约，二阶mask |
| loss_expression_jerk | 100 | 表情系数三阶差分MSE | 同表情归约，三阶mask |
| loss_x0_rec | 100 | .1×SmoothL1((sem+1)×(xhat−Y)/.1) | 192归一化通道平均、等样本自由帧平均；E/G直接读出均参与 |

主项取trainer的weighted_prediction_mse；FlowMatching返回的另一个loss均值不直接等于最终加权主项。不能因两处都有MSE而漏掉归约/权重。

FlowMatching源方向是X=(1−t)Y+tZ，U=Z−Y，所有八辅助项都由xhat=X−t*v进入。手势先按原axis_angle_mean/std反归一化、转旋转矩阵，再计算Log(R_i^T R_i+1)，不是归一化轴角的线性差分。代码此处没有乘pose_fps；两侧统一使用每帧相对旋转，不能把本损失数值直接混成评价中的每秒物理导数。表情则是普通系数差分，不能用手势旋转统计替代face_std。

手势关节一般权重1，arm-chain为4、forearm覆盖为6。带prefix的手势均值时序项另乘最后14个导数帧的2倍权重和以prefix20/半径2定义的4倍边界权重；重叠处相乘。无prefix样本不用这些条件帧加权。top-k项只有有效mask与选择，不复用上述关节/帧加权均值。权重大小跨不同空间/归约不可直接比较为实际梯度贡献。

主项与x0项使用free-only prediction mask；时序预测先把已知prefix替换为detach的给定prefix，再计算导数；future_derivative_mask保留最终端点为自由帧的导数，包含跨prefix边界的项，并非要求所有端点自由。训练prefix20，unconditional概率.2、context噪声std .02。这些事实不把当前无prefix/固定t解析参考升级成实际混合训练目标。

## 三、detach限定的是显式链，不能当作参数完全分离

UniDiffuser先预测expression，再以detach(X_E−t*v_E)作为gesture内部条件；prefix处换成给定已知表达。手势损失没有通过这条条件链回传至expression速度输出。

但encoder_aud在两分支前共享，手势还有自己的直接音频路径。停止该显式条件梯度不等于“所有影响表情的共享参数都不接收手势梯度”。此外，数值标量通过内部条件依赖参数，与autodiff实际保留的导数路径必须区分；前轮三参数直接场的梯度不自动成为真实网络梯度。

下面只取一个保持expression场固定、改变gesture场的函数空间方向，因此不利用或忽略E→G反向链来制造结论。实际网络是否有独立实现该方向的参数，未获证书。

## 四、保留原SmoothL1形状的解析方向梯度

继续原rho=1/2、t=1/2的二维Gaussian参考，v=(aE,bE+dG)，T=(0,-16/15,4/15)。选一个自由帧的一对归一化E/G坐标；这里没有指定帧间联合分布，不能据此计算实际时序辅助项。

令e_G=v_G−U_G，J_b=X_E。在T处Var(e_G)=2、Cov(e_G,X_E)=−1/4，clean误差r=xhat_G−Y_G=−t*e_G。用固定语义因子gamma=1进行此参考；真实sem与C/Y的依赖未测量，不能把固定gamma搬成真实加权期望。

按[PyTorch 2.7原定义](https://docs.pytorch.org/docs/2.7/generated/torch.nn.SmoothL1Loss.html)，beta默认1，小误差是半平方、大误差是绝对值减常数。原代码外部缩放delta=.1，因此真正的标量项为：

    ell(r)=delta*SmoothL1(gamma*r/delta),  delta=.1
    d ell/dr=gamma*clip(gamma*r/delta,-1,1)

没有把它替换成平方loss。利用联合Gaussian的条件均值或Stein恒等式，两种闭式表达一致：

    d_b E[ell(-t*e_G)]
      = (t² gamma²/delta) Cov(e_G,X_E)
        * P(|e_G| < delta/(t*|gamma|))
      = (t² gamma²/delta) Cov(e_G,X_E)
        * erf(delta/(t*|gamma|*sqrt(2 Var(e_G))))

gamma=1时中段概率erf(.1)=.1124629160182849，梯度为 **−.07028932251142805**，不是0。主FM坐标平方项的同方向梯度为2Cov=−1/2。按原1000/100及192通道归约，仅已知这两项在该参考的b方向贡献为：

    主项: -500/192 = -2.604166666666667
    x0项: (100/192)*(-.07028932251142805) = -.03660902214136878
    已知两项和: -2.640775688808035

这仍需乘所选自由帧/样本的正归约权重，不是整批真实网络梯度。负b梯度的下降方向指向增加b，与B−T的b分量方向相同。表达场在该函数方向不变，因此三个表情时序项对该方向的直接变化为0；四个手势SO(3)/tail项的方向导数保持 **UNKNOWN**，没有用小角度MSE、零时序或任意Gaussian帧独立性替代。

参考说明真实SmoothL1形式也存在相容性缺口，不证明实际数据的Huber偏移大小、语义平均、完整九项梯度符号或物理幅度损失，更不证明其是当前抖动主因。

## 五、三个方案分别能证明什么

| 方案 | 已知约束 | 仍不能下的结论 |
|---|---|---|
| 保留原九项，仅加有限权重无偏弱项 | T处弱项梯度为0，不能自行抵消保留的主项/x0已知漂移 | 四项手势物理项可能有方向贡献；未认证真实完整驻点，也未证明任何权重都不可能 |
| 只替换主FM，保留原clean与八辅助 | 即使去掉主FM漂移，实际SmoothL1形状在参考中仍有非零漂移 | 不能宣称原八辅助“自然兼容”；也不能在未知四项上假定必然抵消或必然不抵消 |
| 改clean读出或结构 | 可能把条件重建任务与传输任务分开，但改变条件/共享梯度和原目标 | 没有证据表明增加一个head便能修复真实联合质量；不是原方案的一行补丁 |

不重开旧删loss/四项消融，不把“权重为正”当作各项梯度同向，也不根据这个参考删除任何已有收益项。没有新训练准入；任何未来方案仍须明确推理合法纠错信号、非重复因果对照和完整五核心/2890代价。

## 六、完成证据和唯一下一步

[新分析脚本](../../assets/analyze_c010_full_nine_weak_compatibility_v1.py)一次原生退出0，源码与标量解析耗时.1350346秒；输出[result.json](../../logs/c010_full_nine_weak_compatibility_CPU_20261108_v1/result.json)，输入/源/函数及退出后SHA回读见[final_state.json](../../logs/c010_full_nine_weak_compatibility_CPU_20261108_v1/final_state.json)。没有模型、数组、随机抽样、VJP、更新、远端角色、生成或新质量测量。未另登记本地创建身份，不声称独立创建时间生命周期认证。

本轮减少了“保持原八辅助是否可以无条件接入兼容弱主项”的不确定性：不能，且原Huber形式已有明确参考反例；实际完整目标的未知被缩小到具体物理项、条件/掩码/共享梯度与总体分布，而非笼统接口问题。原I/AT全部收益退化、自然度NOT_MEASURED、协调NOT_ESTABLISHED、历史neural最终RNG/flags UNKNOWN及全部STOP/claim不变。

下一不继续扩展核或调损失，而检验一个实际因果识别问题：**对当前场新增桥残差/跨块弱矩测量，能否区分三角信息约束导致的不可约目标误差，与普通拟合/优化不足？** 用已经完成的Gaussian B/T作明确反例或证明，检验“约束类最优B”与“更大类中尚未拟合好的同一个B”是否在所有只观察当前场的桥诊断下等价，列出打破等价所需的最小新增因果对照/最优性证据。

该步旨在避免为不能区分根因的指标再发模型调用，不把更多残差统计冒充机制归因。不得假定实际每个完整C只有一个clean样本，也不得把同GT重复noise当作独立条件clean样本；完整九项与共享网络的限制要保留。细则见[next_diagnostic_identifiability_question.json](../../logs/c010_full_nine_weak_compatibility_CPU_20261108_v1/next_diagnostic_identifiability_question.json)。仅既有解析参考/源码/元数据，不模型、数据数组、回归拟合、训练框架或新预算。
