# C-010 结果与讨论 v187

2026-11-10；承接[v186](2026-11-10-c010-results-discussion-draft-v186.md)。**同一个已准入FP32半proof的306项有限读出完成：181项可分辨改善、0项可分辨退化、3项非零未分辨、122项精确不变。但原完整质量门仍失败：warm右free加速度成本只达到原分辨门的.444274倍，cold pose8存在一项门下raw增加。唯一半尺度候选关闭。** 不因jerk/loss降低或没有resolved UP宣称联合改善。

## 实际因果对照与同一性

沿用原模型、Y/Z/语义/人物、t=.25、冷暖34帧/20前缀、29项原guard/quarter、原G L2 cap及唯一0.5proof系数。候选调用显式torch.enable_grad()、所有模块eval和参数requires_grad，原evaluator AST与grad守门保持；no_grad仅用于copy/restore。source绑定4审查、8gate/6typed-role/5backend负fixture和29→306基点alias精确校验在连接及激活前通过。

只有10次G basis VJP重建，无新29成本反向或舍入dot，不重复v186的39AD单元、不另选候选。完整G组SHA **2e1d38d1fe4d3f17b92a66c71b6b0bc925757e3308b1541408f8fc8d0b7e7b1f**、实际energy 1.8089694456974528e-06、实际L2 0.0013449793476843623、请求L2 0.0013449727982934908、舍入误差L2 4.6967907677799765e-06、改变坐标61413131，均与已发布v186逐值精确相同，才复用其29项实际FP32准入。相同基点306/输入/原角色及状态控制也通过。

本轮临时完整模型SHA **49a2fc361538a0b1b9c094e3351550c78b1581c533468cb30409b3c0695fcffc** 独立发布；v186未发布的完整临时SHA仍UNKNOWN，不反填。baseline2/candidate2原生root、8次SciPy FK/4次Torch FK，一次临时拷入/一次完整恢复，无训练或持久权重。E物理负控制精确不变。

## 全部成本结果

306项的181 DOWN、0 UP、3非零UNRESOLVED、122精确不变合计保持；183项raw下降、1项raw上升。原九项损失通路（含总loss另列）两strata无UP；表情系数及其导数成本精确保持，**保持不等于表情改善，G/E分别成本不等于协调建立**。

| 成本 | 原值 | 有限候选值 | 判定 |
|---|---|---|---|
| cold左all34最大跨度误差/cm | .04813888842225289 | .048040626676727705 | 可分辨下降 |
| cold左all34世界jerk向量残差 | 80.63742848840951 | 77.0110229450951 | 可分辨下降 |
| warm pose41 | .01641632855375006 | .016393050038039834 | 可分辨下降 |
| warm右free D2幅值误差 | 1.7227179600325528 | 1.722636981334809 | 下降但未达原分辨门 |
| cold pose8 | .04391078621729287 | .04391632552646429 | raw上升，原门下未分辨 |

全部收益/退化/非零未分辨/精确不变/raw增减key及306原值/候选值保留在result、candidate_all306及comparison。三个非零未分辨是cold pose0、cold pose8、warm右free D2；不将前两项或第三项归为已经证明有/无害。

原29有限门28通过、1项失败；全部quarter上界仍通过。唯一失败warm右free D2：原guard **.0001822717960032553**，实际有限下降区间 **[.00008097869774381648,.00008097869774381651]**，分辨比 **[.4442744270889295,.4442744270889297]**。同一实际FP32位移的已缓存一阶下降 **[.0003646002032551535,.00036462040325515357]**、分辨比 **[2.0003105869908793,2.0004214104997446]**，本来全部合格。它没有反向变坏，但一阶预测不足以保障有限可分辨收益。严格raw全306非增门也因pose8一项失败，故不能接受联合方案。

## 本轮减少的不确定性及因果边界

v186有限UNKNOWN已由真实原生paired读出替代。确切候选SHA/实际位移和基点相同，排除了“换了候选/用请求而非实际舍入位移预测”作为该差异的解释；原成本alias基点和grad-enabled/eval控制也被显式核验。完整29局部准入**并不充分保证**同一有限候选通过原门，且没有保护到raw pose8的严格要求。这是可证伪假说的负结果，同时181项可分辨收益和零resolved退化是保留的局部潜力。

当前数据尚不能将差异只归为光滑曲率、单纯FP32舍入、活动集切换、图/数值后端差异，不能由端点正则性摘要推全路径光滑。pose8实际一阶响应未测；也不证明十维空间不可行。相较旧306的15resolved退化/16raw增加，当前方向有不同结果，但两候选不同，不作为随机总体优劣或单列消融因果证明。

仅原native quarter34/两strata局部诊断，非完整采样/感知自然度、协调、泛化或历史FM抖动根因证据。I/AT负结果、讨论v5、旧闭域/所有STOP/claim/SHA/未知计数保留。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN_PRESERVED；旧v186临时完整SHAUNKNOWN保持。

## 全部代价、恢复与收束

只授权192.168.50.158，固定主机/账户/指纹校验。独立新180秒whole/150worker/15退出读回，CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output4MiB_single1MiB/family32GiB/startGPU10RAM16disk48/准备180秒分计。whole **20.547秒**、worker **17.188秒**、退出读回 **1.360秒**、准备传输 **6.953秒**；本机协调/实现/审查/发布未全计时，非零；不借旧3小时预算。

输入hash 3778742875 bytes，RSS采样峰3479773184 bytes、CUDA allocated/reserved峰1109042688/1170210816 bytes、worker family峰18851084012及外部watchdog峰18850586685 bytes分别记录。completion前输出457725 bytes、全部回读461183 bytes。native worker/launcher双0、无强停、noalive、全部输出SHA。10basis即时journal，0新29AD/dot/优化/剂量搜索/训练/持久权重。

当前全部参数、buffers、requires_grad、空.grad以及Python/NumPy/CPU/CUDA RNG、flags、platform cache精确恢复，模型前后SHA均47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5；完整资源末次检查通过，不回填任何旧最终态未知。4956条继承绑定原样保留，不读取封存payload、不改默认推理/用户改动、不提交推送Git、不操作其它服务器。当前运行/预算关闭，无活跃worker或准备队列。

## 唯一下一步

`SAME_FP32_FINITE_FIRSTORDER_REMAINDER_AND_RAW_POSE8_JSON_CAUSAL_AUDIT_OR_CLOSE`：先用本次合法公开JSON作全29实际舍入一阶—有限余项双区间审计，保留原单位/guard/quarter及源角色；同时审计raw pose8的门下幅度、原306完备性与已有regularity摘要究竟能辨识哪些分支事实。未知活动身份保持UNKNOWN，不能把负余项直接叫曲率。只在固定.158另冻<=30秒JSON/原资源/完整停止退出合同，0模型/AD新dot/数组/FD/候选/搜索/训练；本轮不发下一预算。不修复或缩放重试已关闭半候选，不以此关闭整个10维空间。

证据：[完整有限结果](../../logs/c010_same_FP32_finite_CPU_20261110_v1/readback/result.json)、[相同FP32证明](../../logs/c010_same_FP32_finite_CPU_20261110_v1/readback/same_FP32_state_reuse.json)、[306逐项对照](../../logs/c010_same_FP32_finite_CPU_20261110_v1/readback/full306_comparison.json)、[原29缓存准入](../../logs/c010_half_proof_finite_CPU_20261110_v1/readback/actual_FP32_all29_admission.json)、[当前恢复](../../logs/c010_same_FP32_finite_CPU_20261110_v1/readback/state_restoration.json)、[全部代价](../../logs/c010_same_FP32_finite_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_same_FP32_finite_complete_JSON_20261110_v1/final_state.json)。
