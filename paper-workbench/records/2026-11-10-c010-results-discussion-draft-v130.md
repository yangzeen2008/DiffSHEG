# C-010 结果与讨论 v130：真实34帧原生九项也存在静态姿态方向取舍

2026-11-10。接续[v129](2026-11-10-c010-results-discussion-draft-v129.md)，完成一个新的单E9、真实开放dev cache0的34帧原生桥诊断。不是用旧60帧动作、纯噪声时钟探针或SciPy角读数替代native loss。

**12个固定±1°输出干预中，GT20层的+y/+z两个方向使原完整九项总loss明确下降，仍分别带来幅度或世界jerk等误差退化。+y甚至同时改善局部姿态和原角时序项，却加深自由未来幅度不足；+z的原局部角jerk loss下降，世界jerk误差反而上升。** 因而“完整九项下降就保护这些几何代价”的有限输出方向命题被否证。它不证明真实参数/Adam会走这些方向，不建立历史训练原因或新联合质量收益。[机器证据入口](../../logs/c010_native_left_nine_complete_JSON_20261110_v1/final_state.json)。

## 输入门与新的完整合同

先按来源文稿和原风险协议核验输入。旧时钟任务的X是t=1纯Gaussian且没有Y/sem，不合格，也仍保持STOP关闭。开放[E095输入恢复](2026-10-25-c010-e095-development-input-recovery.md)有真实34帧target/sem/条件/stat，旧[固定风险](2026-10-25-c010-e095-fixed-risk-discrimination-result.md)已使用这些来源；本轮只读它们的绑定/已授权输入，不读封存输出或重跑11136行旧风险。

[新完整合同](../../logs/c010_native_left_nine_CPU_20261110_v1/plan.json)冻结：E9 checkpoint/model SHA、cache index0/Wayne的真实34帧目标及sem、Mel/HuBERT/person条件、原统计/骨架，t=.5，固定新noise/context seed10241026；no_prefix和GT20_std002两层。两层复用同一Z和context draw；GT20给定已知20帧为原目标加.02 context噪声，这是原生eval-risk条件，不是部署历史或已保存的历史训练实现。

只有2次原神经网络根前向（shared audio/E/G各2），无时钟port或结构改写。原FlowMatching.training_losses函数体保持，只用局部namespace的ExplicitDraws提供固定noise/tau，网络自己的torch不替换。实际模型输入X由pre-hook捕获；原FM的X=(1−t)Y+tZ、U=Z−Y、xhat=X−t*v、prefix target、target_vel/acc均由原函数真实产生，不手填桥状态。

每层基线另做1次恒定field replay及6个干预replay，共14次不调用神经网络的原FM重放；完整九项loss评价16次=2 native基线+2 replay身份+12干预。只提取原backward_G及其8个纯helper，不导入trainer构造/forward/update/step。原epoch9权重、192分母、sem-Huber、局部SO(3)、tail、表情项及prefix/free mask保持。

身份重放的target/pred/target_x0/flow_time逐位匹配；两层基线九项及total的CPU重放值实际全部逐值相等，也满足原绝对1e−4＋相对2e−5×|基线|限额。完整模型前后SHA均为47bc45d…200be5，参数/缓冲不变、无参数.grad或优化器。

## 只改输出方向，保持合法clean读出

各层固定RArm1三轴±1°恒定左旋转。cold改全部34帧，warm只改20:34自由14帧，已知原预测及51维E保持逐位不变；没有旋转固定prefix。原rot_cvt转换及原mean/std给出期望xhat′，再令v′=v−(xhat′−xhat)/t，通过同一原FM函数、同一实际X/target重放，使用其实际返回的clean/vel/acc计算所有损失，避免不一致的fake_noise/fake_x0拼装。FP32 clean读出重构误差受冻结2e−6＋2e−6×max|xhat′|约束。

新增12份完整34×192 clean反事实及对应34×47×3 G物理表示，E未变化；它们是当前场输出干预，不是新参数训练或RK4生成。原生重建世界/姿态读回共28次FK（14个输出及其对应target）。全部12方向、全部9分项/total及raw/error/姿态记录都在[结果](../../logs/c010_native_left_nine_CPU_20261110_v1/readback/result.json)，没有只保留两个loss下降方向。

world读数明确分开all34、free_internal及warm prefix_crossing。一阶跨边界为起点19，二阶18/19，三阶17/18/19；内部高阶支持需全部帧在自由段。cold自由段为0:34；warm为20:34，幅度分别用全部有效帧的唯一无序帧对RMS/max，导数按15Hz计算。warm all34目标包含原context噪声prefix，free_internal目标仍是真实自由未来；不能把这些新支撑称为原60帧五核心/289项质量。

两手各存all34/free两种幅度RMS/max、全段/内部速度加速度jerk及warm跨边界导数；另存全部47关节自由段局部SO(3) geodesic RMS GT误差。完整pose/mesh、手指空间、表情感知、自然度、协调及原全质量仍未测；E输出和三个原E时序loss精确保持不代表所有协调质量已认证。

## 原完整九项的有限响应

总loss/成本方向使用原风险分辨规则abs1e−5＋rel1e−4×|基线|；小于阈值为UNRESOLVED，不称改善或安全。保留所有实际原值，不调分辨率、角度或选择时间。

| 层 / 方向 | 原总loss | 判读 | 主要代价 |
|---|---:|---|---|
| no_prefix baseline | 179.9030914307 | 参照 | — |
| cold −x / +x | 179.9155883789 / 180.0053253174 | 未分辨 / UP | −x有幅度/速度/acc等退化；+x世界已测项无已分辨退化，但姿态退化 |
| cold −y / +y | 179.9656219482 / 179.8952941895 | UP / 未分辨 | −y有acc/jerk与姿态退化；+y有幅度/速度退化 |
| cold −z / +z | 179.8900451660 / 180.0300140381 | 未分辨 / UP | −z有max幅度/速度退化；+z有RMS幅度/acc/jerk与姿态退化 |
| GT20 baseline | 186.1658477783 | 参照 | — |
| warm −x / +x | 186.2328948975 / 186.2195129395 | UP / UP | 两者均有world和姿态退化 |
| warm −y / +y | 186.4739379883 / 185.9188232422 | UP / DOWN | +y姿态改善，但自由未来幅度/速度等退化 |
| warm −z / +z | 186.4809570313 / 185.9703979492 | UP / DOWN | +z姿态改善，但全段/内部/跨边界高阶world误差退化 |

cold六个干预的原四项G时序loss均满足冻结原risk roundoff不变性；实际变化约在最后FP32位，不能当严格数学零。warm的原vel/acc/jerk分项出现明确方向变化，与固定prefix边界打破不变性的源级结论一致；本轮没有逐stencil量化其责任份额。tail在这些方向未出现已分辨变化，两个DOWN方向实际等于基线；不能说四个G项都下降。原三个E时序项在全部干预中实际精确等于各层基线。

### +y：总loss、姿态、局部时序改善，未来幅度却更欠

| 项 | warm baseline | warm +y |
|---|---:|---:|
| 主FM | 170.3503112793 | 170.1347351074 |
| x0 Huber | 11.3215742111 | 11.3091182709 |
| G vel / acc / jerk | .6336049438 / .6311658621 / .3525744081 | .6263490915 / .6239984035 / .3480268121 |
| RArm1自由段姿态RMS rad | .1248964844 | .1140813523 |
| 右腕自由未来pairwise RMS cm | 7.1824651306 | 7.1394065074 |
| 右腕自由未来RMS绝对GT误差 cm | 6.0209551495 | 6.0640137727 |
| 右腕自由未来max绝对GT误差 cm | 9.7944736798 | 9.8790017135 |
| 右腕自由内部jerk绝对GT误差 m/s³ | 133.9929435628 | 132.8985860657 |

未来RMS目标13.2034202801 cm，原已欠幅，+y进一步缩幅。jerk和姿态的真实收益保留；这个方向不是“姿态更差才换来低loss”的例子。all34 RMS误差反而改善到6.0737109414 cm，故连全段/未来段也不能混为一个保幅结论。

### +z：原角jerk loss下降，世界jerk误差上升

warm +z主FM170.1811218262、x0 11.3043375015、G vel .6310157776、acc .6275952458、jerk .3497157097，均低于基线且已分辨；tail/E项保持。RArm1姿态RMS改善到.1209630100 rad，自由未来RMS幅度误差也改善到6.0110086614 cm。

但右腕自由内部jerk误差133.9929435628→134.5559003253 m/s³，全段jerk误差73.4947787808→73.9096591075，prefix-crossing jerk误差199.8401903474→200.9131160318；acc亦有对应退化。这里原角时序GT误差与世界腕RMS误差来自同一实际native重建及匹配target，单位/支撑分别保留，不拿角loss百分比当空间jerk守恒量。

## 可以与不可以作出的因果结论

本轮把“主FM/x0还会约束姿态，所以四项角时序的零空间未必重要”落实为可检验的完整目标响应：确实有主FM/x0及完整九项共同下降、局部姿态改善，而某些world成本更差的有限方向。它比只看缺失FK源码或单独角时序不变性更直接，说明在这个实际桥状态/条件下，原目标下降对所测几何代价没有逐方向充分保证。

它没有改变模型参数，也没有证明真实原生优化器能到达这些恒定左旋转方向。2个桥、同一source/seed/t、12相关方向都是解释性开发诊断，不是总体风险、独立样本、训练充分性、部署质量或历史主因证据。+y和+z不能当两个独立来源成功/失败；不拟合角度校准器或loss重权。

源中G的clean-E条件带detach：autodiff实际保留的参数导数与数值标量随参数改变的完整函数依赖可能不同。因此下一步也不能只取一个输出cotangent或普通autograd配对，就宣称实际参数有限位移的world方向；旧E294输出投影/真实回传负结果保持，不重开投影路线。

## 完整成本、状态与旧未知

固定192.168.50.158/原主机pin/账号通过。新独立180秒包含退出SHA读回、worker150秒，CPU4/RSS16 GiB、CUDA allocated/reserved10/11 GiB、freeGPU10 GiB/RAM16 GiB/disk48 GiB、输入8 GiB、输出4 MiB/单文件1 MiB、family32 GiB，未放宽或借旧3小时/120秒/30秒余额。

准备/传输4.437秒；完整研究含退出读回12.094秒，worker9.156秒，外部监督9.9635538秒、命令10.938秒。worker RSS峰1,813,438,464字节，CUDA allocated/reserved峰689,334,272/696,254,464字节；family worker观察18,820,073,689字节、外部18,819,594,893字节。输入累计哈希3,772,164,619字节（包括checkpoint前后绑定），具体输出字节在账目保留。2个新随机张量（同Z/context）、2桥、2根前向、14无神经field重放、16完整loss、12完整clean反事实、28FK；0AD/optimizer/update/RK4/原全质量生产。

模型前后原whole-state SHA一致，无grad；Python、NumPy、CPU/CUDA RNG及threads/determinism/TF32/cudnn等flags恢复回执全部true。platform cache恢复语句已执行到终态，但未单独记录cache对象身份回执，不冒称这一字段另获独立认证。两个原生进程均native0、无强停/遗留PID，独立SHA回读通过。临时环境仅本子进程，文件模型和默认推理不变，未提交/推送Git。

当前认证不覆盖旧时钟native1/源读取STOP、旧四角累计输出STOP/四缺失最终文件/owner120及最终RNG平台恢复未知，原neural最终RNG/flags和v124 setup RNG/CUDA未知均保留。原I/AT各755更新、完整九项权重、v5/17340成本/30core/六比较REGRESSION_STOP及全部收益退化不变；自然度NOT_MEASURED、协调NOT_ESTABLISHED及反事实完整289质量未知不补。

## 唯一下一单元

**ONE_NATIVE_NINE_IMPLEMENTED_GRADIENT_FINITE_PARAMETER_RESPONSE_OR_CLOSE**：检验原实现九项目标的参数下降方向是否真的产生“loss下降而world代价上升”，而非仅存在任意输出方向。先用本次真实34帧条件及原0.2/0.8两层规则，完整冻结原实现梯度（含detach）、固定单一归一化步幅规则及±参数对照，不扫描步长或根据结果选方向。

若合法可执行，必须把求梯度的原生前向、全部必要反向、±实际有限参数状态的所有重算前向、参数量化/改动计数、完整九项/world/47pose/物理表情误差与未测全部质量、资源/时间/STOP/当前RNG/flags/参数缓冲精确恢复和退出写成一个完整合同；新参数状态应诚实计为临时参数干预，不能写成“0参数变化”。不创建优化器、不声称重放历史Adam/clip，永久权重/默认推理保持。所有前向需同一明确的grad/backend语义；原detach使“实现梯度”不等于完整数值依赖导数，必须通过真实有限参数重算判读，不能拿普通VJP代替。

步幅/量化或成本变化若未分辨，记录该单步范围未知，不自动增大/续跑；若无法在原资源/授权下形成完整单元，明确关闭并转向独立机制分析，不无限准备helper。当前只指定科学问题，没有新梯度/参数干预、预算、worker或训练队列；本轮原生九项方向诊断已完整收束，不重复。
