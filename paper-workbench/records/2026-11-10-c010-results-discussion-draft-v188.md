# C-010 结果与讨论 v188

2026-11-10；承接[v187](2026-11-10-c010-results-discussion-draft-v187.md)。**完整29项一阶—有限余项JSON单元触及冻结15秒worker上限，被外部watchdog强制终止，未发布任何新余项区间、completion或最终恢复记录。原worker封闭不修改重跑。独立源码/符号审查完成：失败warm右free D2是12样本RMS差，不含直接max/top-k，两个端点保持OVER；这些事实缩小解释范围，但不证明路径光滑或曲率归因。**

## 实际结果与严格未知

仅固定192.168.50.158/原账户/指纹，3审查hash硬门禁、6gate负fixture、5input-identity负fixture通过才连接/激活。冻结新30whole/15worker/15退出、CPU1/RSS256MiB/input4MiB/output总单1MiB/family32GiB/RAM16disk48/准备180分计。worker/launcher原生退出均 **−1**，external `deadline_or_STOP`，forced owned唯一PID279388；noalive及回读的5个文件SHA核验完成。

未产出result.json、completion.json、state_restoration.json；stderr/stdout均空。没有可用进度journal，不能知道执行到哪一行、算完几项或输入实际计量。全部新29余项数值、pose8归一化raw变化、worker最终Python RNG/module状态及RSS/family最终字段 **UNKNOWN_NOT_PUBLISHED**；不会用源码设计上的0模型/数组替代缺失的末次实测状态。该worker禁numeric/model导入、未安排模型/参数候选，未改变默认推理。

controller在独立退出SHA回读后读取不存在的completion而出现FileNotFoundError；其源码也原样保留，另写协调侧closure。未记录完整whole或独立退出读回秒数，不以command时长代填。external watch **15.189092秒**、native调用 **16.141秒**、准备传输 **2.187秒**分别保留；whole/退出精确时长UNKNOWN。external family采样峰 **18851315328 bytes**，回读总659 bytes；本机实现/协调/审查/发布未全计时，非零。

源码显示成功路径会在analysis入口、29行循环、analysis出口及finally至少执行**32次完整named-family目录遍历**，另有observer等待检查。这里将全目录资源检查放进每行标量分析，构成不必要的成本风险；**没有阶段日志或profile，不能把它确认为这次超时的实际原因**。不重启失败worker，不抬高其资源/时限。

## 独立完成的源角色与符号因果分析

源绑定到v187不变worker：`omitted_scalar`的world分支是

`abs(RMS(diff2(RightHand世界坐标)[20:] / dt²) − fixed_GT_RMS)`，dt=1/15，12个free段内样本，单位m/s²。

它不是世界加速度向量残差RMS，也没有直接max/top-k选择；top-k tail是另一个成本。不能把该D2门失败直接叫“max/top-k活动集切换”。整个模型/几何链的其他分支仍可能影响输出。

| 已发布端点 | raw RMS | 固定GT RMS | 绝对误差 |
|---|---|---|---|
| baseline | 5.642023396403606 | 3.919305436371053 | 1.7227179600325528 |
| 同一FP32候选 | 5.641942417705862 | 3.919305436371053 | 1.722636981334809 |

两端明确在GT上方，故**端点绝对值分支翻转不是解释**。这不排除两端之间跨分支再返回，也不证明FK/Log/FP32整个路径光滑。聚合Exp/Log端点margin和tail gap不发布逐帧选中身份，尤其不是pose8的特定relative Log分支记录；原guard与正则性不能混用。

v187已发布实际舍入一阶分辨比[2.0003105869908793,2.0004214104997446]，有限分辨比[.4442744270889295,.4442744270889297]。只用这两个既有区间的符号次序即可得到

`D_finite < 原guard < D_actual_rounded_firstorder`，因此 `有限收益−实际舍入一阶收益 < −(一阶收益−原guard)`。

这是**已有合法区间的逻辑推论**，没有在本机计算新余项数值，不能把超时worker当数值证据。实际舍入位移/G组SHA相同，所以不是换候选或误用请求位移；但基点Torch/SciPy parity只控制一个基点值，不自动控制候选值、导数误差或全链余项。余项/原parity比值仍待独立小证书，不宣称已排除整个数值后端贡献或已识别光滑曲率。

cold pose8是原29外的独立raw上升，v187原门下未分辨，其实际舍入一阶响应未知；不能用D2的缺分辨和全29局部准入替它补充因果解释。v187的181改善/0resolved退化/3非零未分辨/122不变及一项raw增加全部保持，联合门失败、唯一半候选继续关闭，不因source/CPU通过产生新动作质量。

## 保留与唯一下一步

5035条继承绑定逐字保留，不读封存payload；I/AT负结果、讨论v5、旧闭域/所有权重SHA/STOP/claim和未知计数保留。当前失败单元新增最终态未知，不覆盖v187已证恢复，也不回填原neural最终RNG/flags UNKNOWN_PRESERVED；自然度NOT_MEASURED、协调NOT_ESTABLISHED。无新训练/持久权重/默认推理/Git或其它服务器操作，无活跃worker/准备队列/余额。

唯一下一`WARM_D2_BASELINE_PARITY_ONLY_EXPLANATION_SCALAR_CERTIFICATE_JSON_UNIT_OR_CLOSE`：针对新源码事实提出**基点常量parity偏差能否单独解释warm D2短缺**的小证书。只读取该成本已发布的一阶/有限两行及原typed arithmetic parity guard，以Float80Decimal给余项、原guard缺口、余项/parity比值和端点签名余量；不做失败worker的29项表/排名，不重测候选/梯度或读失效临时对象。即使排除基点常量偏差，候选lane/导数/路径贡献仍未知。

新单独<=30whole/15worker/15exit原CPU资源完整合同；快速time/RSS检查与最多两次全family扫描分开，原外部watchdog保留，并先journal小证书再末次检查。旧worker源码不改重跑，不扩预算。当前不发下一预算。

证据：[协调收束](../../logs/c010_finite_remainder_STOP_complete_JSON_20261110_v1/controller_closure.json)、[原生退出](../../logs/c010_finite_remainder_CPU_20261110_v1/native_result.json)、[独立退出SHA](../../logs/c010_finite_remainder_CPU_20261110_v1/independent_exit_SHA.json)、[源码/符号审查](../../logs/c010_finite_remainder_STOP_complete_JSON_20261110_v1/independent_source_symbolic_review.json)、[原v187质量](../../logs/c010_same_FP32_finite_CPU_20261110_v1/readback/result.json)、[全部代价](../../logs/c010_finite_remainder_STOP_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_finite_remainder_STOP_complete_JSON_20261110_v1/final_state.json)。
