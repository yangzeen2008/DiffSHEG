# C-010 结果与讨论 v230：三目标有限转移通过，完整成本仍否定联合改善

2026-11-11，触发UTC2026-11-10T18:40:14.330Z。接续[v229](2026-11-11-c010-results-discussion-draft-v229.md)。**唯一中点组合的实际FP32下降步使Acc、正跨度形状S和世界D2目标C均下降，反向对照均上升，Htrue；但全306有32项可分辨退化和42项raw增加，固定候选关闭。** 不因三目标或loss下降宣称联合改善。

## 冻结干预与实际证据

按v229共同exact开区间中点仅选一次λ=.017539706719236。两次原Gprivate VJP重算A、S，SHA/norm/None与既有测量精确相同；原E9/modelSHA/t.25/cold0和warmGT20/输入clean/原九标量/全306基点精确。原S函数与TorchFK AST不变，S接入同一次cold TorchFK图；原物理FP64 AA/target SHA、唯一maxpair[1,33]、span及ratio值校准和SciPy/Torch1e-10 parity通过。未重跑旧物理FD。

Float64构造名义A+λS并归一原G相对半径1e-5，再各自从同一基点一次FP32转换形成−/+状态。原G norm207.3672602416671/requested radius.002073672602416671；实际−.002073677208553904/+.002073677214946004，均满足原2%门，无半径修正、系数扫描或二次候选。名义组合norm18.995897632807054。实际位移SHA−d76d18375e00d77cecf302ade3c70eda7e4a00efa63e9733780c3ddb5d52b6f3/+f90806305581601474eb1d9910ccb4c495a68f92180b91d79a055805ecbbf558。

| 原目标 | 基点 | −组合 | +组合 |
| --- | --- | --- | --- |
| 加权Acc | .36272525787353516 | .3259772062301636 | .4040714502334595 |
| 冷左形状S | .23894297891053307 | .2185984587369474 | .25807346072464665 |
| 冷左free世界D2 C | 3.033177714252583 | 2.914692296047591 | 3.163736738944667 |

三者−方向均严格超过各自分辨门下降、+方向均严格超过门上升；S仍正、未跨零。S门1e-8+1e-4|S0|，Acc/C门1e-5+1e-4|原基点cost|。这将v229三个表示向量的一阶充分区间，接到了一个实际FP32有限状态对照；不假设精确FP32AD可加，不声称其它λ/半径、样本、t、ODE或训练泛化。Acc有限差与actualdot余项保留，不能仅归因曲率。

## 全部收益与退化

−组合：**130DOWN、32UP、22非零UNRES、122EXACT，raw142降42升**。+组合：30DOWN、132UP、22非零UNRES、122EXACT，raw39降145升。原全306/E负控制每臂重算，不复制成本。−方向30cos有28升、2降，下降仍为暖左free_internal D2和D3；+方向1升29降。它们不是自然度或语音协调证据。

−组合冷左跨度max由5.5920160911853145cm到5.539630428614442cm，GT5.5438772027630465cm，跨到轻微UNDER；形状比率更接近GT。但跨度RMS由2.5358373931811564到2.535473401432502cm，GT2.819514983576736cm，进一步偏小。暖/右跨度、多处pose等32项仍退化，不能用max或S收益抵销。相比旧单acc129DOWN33UP，不能只根据计数变化就宣称加入S弱支配；尚需完整成对逐键审计，归一化也改变A的比例，非纯S隔离效应。

Htrue只判三目标有限符号转移。该固定组合/半径因32UP及cos退化关闭，不调λ/半径重试；不推一般目标空间不可行。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNGflags UNKNOWN及所有旧STOP未知保持。I/AT负结果/v5、旧acc及所有闭路线保留。

[实际三目标读出](../../logs/c010_robust_combo_finite_CPU_20261111_v1/readback/three_target_finite.json)、[完整−臂](../../logs/c010_robust_combo_finite_CPU_20261111_v1/readback/combo_descent.json)、[完整+臂](../../logs/c010_robust_combo_finite_CPU_20261111_v1/readback/combo_ascent.json)、[结果](../../logs/c010_robust_combo_finite_CPU_20261111_v1/readback/result.json)、[范围及全部退化](../../logs/c010_robust_combo_finite_complete_JSON_20261111_v1/fixed_combo_finite_scope.json)。

## 全部调用、时间与恢复

新180whole150worker15exitsoft120，实际whole16.797/worker13.656/独立退出1.313秒。源准备/审查wall215.438秒含pin/noactive1.594秒，不重复相加；传输/preflight4.469秒另计，之后本机协调发布未全计时且非零。源审查首次因review计数清单漏了两个已声明记账字段而阻断，补齐后全部通过，无启动/科学重试；冻结前组合名称和FP32/FP64 SHA角色修正收据保留。

四审查/41source、30dependency、8gate负fixture；1model/checkpoint、6native6full9、2GprivateVJP、SciPy8Torch8、90向量tuple、3S读出、1名义组合、2实际状态2恢复。0物理FD、训练、ODE和持久更新。输入1,894,078,520B；21输出354,921B。RSSpeak4,677,337,088/final4,676,538,368B，CUDA allocated1,109,042,688/reserved1,149,239,296B；worker family18,847,117,578/外部18,846,588,239B不同范围分列。原CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output4单1MiB/family32GiB/freeGPU10/RAM16/disk48GiB守门保持。

两臂及最终参数、buffers、requires_grad、空grad、WeightNorm cache、hooks/platform缓存、Python/NumPy/CPU/CUDA RNG和flags恢复；全模型SHA仍47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5。typed恢复后一次发布/native双0/noalive21SHA。7523旧绑定和既有完整收益退化/未知计数保持，不改默认推理/用户文件、无Git提交推送。[账本](../../logs/c010_robust_combo_finite_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_robust_combo_finite_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步

`SAVED_COMBO_VS_ACC_COMPLETE306_PAIRED_EFFECT_AUDIT`：只用已保存合法JSON，对新−组合与旧−acc做完整306成本及30cos成对审计，guard仍取原共同基点成本；同时看跨度RMS/max的GT侧和形状S。区分添加形状并重新归一化带来的收益与代价，不能仅以130/32对129/33计数推支配。无模型、AD、参数、系数或半径搜索；不重开两个关闭方向。拟新CPU30whole24worker6exit与原小资源合同，当前未发预算、未启动，无余额继承。[完整唯一下一单元](../../logs/c010_robust_combo_finite_complete_JSON_20261111_v1/next_single_unit.json)。
