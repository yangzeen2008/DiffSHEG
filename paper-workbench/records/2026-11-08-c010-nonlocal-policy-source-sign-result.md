# 非局部曝光策略效应：三个来源与六个seed配对均同向

2026-11-08。按[冻结的发现性问题](../../logs/c010_nonlocal_policy_sign_plan_JSON_20261108_v1/protocol.json)，在指定192.168.50.158一次完成12个当前指标JSON读回。[原始结果](../../logs/c010_nonlocal_policy_sign_CPU_20261108_v1/analysis.json)、[角色回执](../../logs/c010_nonlocal_policy_sign_CPU_20261108_v1/result.json)及[控制端终态](../../logs/c010_nonlocal_policy_sign_CPU_20261108_v1/launch_state.json)保留。这是既有质量观测的派生诊断，无新物理评分或质量门判定。

**三个未获额外曝光来源的B−A左full幅度绝对误差均严格负，六个同seed配对也全部负。原三来源合计非局部收益不是其内部正负抵消，也不是仅一个来源改变而其余不变。** 这不改变完整面板NO_QUALIFIED_RECIPE_THIS_PANEL，不证明动作实际幅度统一变化、BN主因或总体泛化改善。

12份JSON共542970字节；A_nine=Expose88完整九项/I，B_four=Expose99完整九项/I，不是九对四或I/AT。原native173字段为`amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/left_arm`。每对GT/外部条件/noise SHA一致；源级用原两seed等权math.fsum/2，无新门、总分或p值。

| 来源 | Expose88误差均值(rad) | Expose99误差均值(rad) | Expose99−Expose88(rad) |
|---|---:|---:|---:|
| val_chain_02000 | 0.290956129559 | 0.251418874077 | -0.039537255481 |
| val_chain_03000 | 0.096550626904 | 0.065362609540 | -0.031188017364 |
| val_chain_04000 | 0.219837154746 | 0.196108833032 | -0.023728321713 |

| 来源 | seed | Expose99−Expose88误差(rad) |
|---|---:|---:|
| val_chain_02000 | 1234 | -0.038097181192 |
| val_chain_02000 | 4321 | -0.040977329771 |
| val_chain_03000 | 1234 | -0.029704778190 |
| val_chain_03000 | 4321 | -0.032671256538 |
| val_chain_04000 | 1234 | -0.010329901637 |
| val_chain_04000 | 4321 | -0.037126741789 |

三源级差/5贡献−0.01889071891181137，与上轮从五来源原均值扣除两个曝光目标所得残差完全一致，浮点差0。这只核对等权口径，不是质量门；两曝光目标仍一正一负，不能扩写成五来源/全部成本同向。

本轮排除了“三非额外曝光来源内部正负抵消”和“仅单个来源改变”的具体解释。问题后设于完整结果，来源已审阅；两生成seed/六坐标不是六次独立训练重复。绝对误差下降不唯一确定动作实际增幅或减幅，不能换算抖动、方差、条件多样性或主因份额。效应仍含权重、BN、Adam及自身历史，未分离中介；策略对E9还含共同背景训练。三组原完整比较仍REGRESSION_STOP，15核心/8670成本及风险的全部收益退化保留。自然度NOT_MEASURED、协调NOT_ESTABLISHED、主因未唯一识别。

实际worker .609000000054948秒、owner .9126244秒；含传回及独立退出观察的研究墙钟保守上界3.125秒，准备/传输另1.110000000000582秒。新CPU60/owner90另列，不借旧7200/4200余额。模型/GPU查询/VJP/优化器/更新/生成/新指标/Q/数组解码均0。当前Python RNG/flags与无Torch/NumPy导入实际终态true；12输入+helper共13前后SHA/大小一致，没有重读模型GB或重算评分。

原生退出0；owner271080/1794136564.9366643、launcher284120/2026-11-08T11:16:06.0383988Z、worker289456/1794136566.049987三个创建身份由独立probe确认退出，本地controller30820/1794136563.2572715也独立确认退出。probe265472自身身份由命令发出且SSH原生0，未称又被第二层独立查询。观测tree RSS24330240、合计named22636156446字节，低更严2GiB/原32GiB门；.2秒观察不是OS瞬时隔离。过去neural/强停CPU UNKNOWN不回填，whole runtime admission仍NOT_CERTIFIED。

本单元收束，不再细分这12包或加seed。唯一下一按[next问题](../../logs/c010_nonlocal_policy_sign_CPU_20261108_v1/next_nonparameter_state_channel_question.json)，只审查精确冻结训练buffer提交/保存、实际eval normalization和已有小摘要：是否存在训练可变BN running state到输出的路径？无路径则可排除直接BN运行态中介；有路径仍只是可能。不得自动冻结/校准BN、混合checkpoint、读张量或启动模型消融；先判断该中介是否可达，再决定是否值得另立因果对照。未修改默认推理或任何旧STOP/源/claim/null。
