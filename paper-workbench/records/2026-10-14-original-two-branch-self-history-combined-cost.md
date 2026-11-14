# 原训练损失与自身历史滚动目标的完整组合成本

R-2026-10-14-014 / E-282 / D-232，2026-10-14。**真实原四窗训练CFM→B1→释放训练图/恢复B0→完整自身历史滚动VJP→合成total路径通过，CPU作者复核完成。** 原两fresh路径的三个全参数等价门尚未执行，非训练准入/独立审查。无优化器构造或参数更新、正式训练、sealed输出读取、默认精度改变；旧Float32门0/2、训练NO_GO、质量NOT_EVALUATED保持。

## 实际原两分支状态流程

原E9/source0/Scott26/seed144123的self_history单位、原active1..4四窗用于实际CFM：原trainer.forward/backward_G/final_loss全部9项、真实sem与原mel/HuBERT/speaker零基1；train-mode真实Double网络，原Float32标签/噪声/连续时间工厂，epoch9/seed1144123。原配置prefix20/mix0.2/noise0.02，实际known帧[20,0,0,20]。仅诊断入口把原Float32模型输入和时间特征无损提升Double，生产代码保持。

原CFM函数梯度消耗后，所有训练图引用释放，记录完整B1，原isolated_model_state恢复B0、所有原模型模块模式及Python/NumPy/CPU/CUDA RNG；完整参数/buffer hash在进入滚动图前与初始E9派生Double状态相同。真实BatchNorm两计数各仅增加1，运行均值/方差实际变化与E277原eager结果精确复现；未将训练后的B1带入eval轨迹。

随后eval-mode warm物理窗0图外34帧/历史10:30，active1..4共40新提交，真GT30:70及独立20真历史GT10:30，原RK4/50/20历史/10提交/4lookahead与全部8实时目标保持。后3窗生成历史全梯度，warm不反向重放。一次0.125工程值加权滚动VJP后，在CPU逐参数原original_total+rollout_weighted合成total；这就是原方案两branch反向后合成的流程，没有声称一次共享CFM/rollout图反向。

## 实际复现与三个梯度方向

CFM完整预测/目标/时间/前缀字节、9项标量、完整B1变化与4416梯度原值精确复现E277。CFM最终标量378.9636142886376。恢复B0后，普通/checkpoint完整40提交、34warm、20历史与E281原完整轨迹字节一致，全部8滚动标量相同；**完整156M滚动梯度digest也精确复现E281**，表明这条集成路径的原训练状态变动没有改变已核验的eval滚动方向。

| 实际方向 | 参数张量 / 坐标 | 非零张量 | L2 |
|---|---|---:|---:|
| original_total | 552 / 156,042,224 | 552 | 3189.258991044086 |
| rollout_weighted | 552 / 156,042,224 | 552 | 1927587.342406605603 |
| total | 552 / 156,042,224 | 552 | 1927659.299708488397 |

三方向全部有限，参数.grad一直None。完整original梯度暂存一份CPU Double地图；weighted和total按参数流式生成指标/内容digest/固定样本，处理后释放original对应数组，不驻留完整total或六份完整地图。0.125仍为冻结工程值，不能据这张表选择lambda、频率或质量门槛；未选择正式训练配方。

## CPU原始值作者复核

42个原始数组包括原普通/checkpoint40提交/34warm/20历史/真目标、完整原CFM预测/Float32目标/时间/前缀、全部8个buffer的B0/B1共16原始数组，以及三个方向各4416共13,248个实际梯度值。CPU逐位重算original_sample+weighted_sample全部等于total_sample；1656完整参数指标、各方向全156M覆盖/有限性/范数汇总和固定样本一致。

CPU从B0/B1完整数组重建张量，使用原内容hash函数重算两hash，与worker一致。全部6个BN变化项逐值复现，两个counter各+1；另两个未变buffer同样保留。原训练main loss从完整预测/目标及free-only掩码重算一致，9项总和/原E277实际辅助标量一致；**另外8个CFM辅助公式没有在CPU逐一独立重算**，只核对真实trainer重放结果。CPU完整40+20重算全部8滚动标量，最大差5.820766091e-11，完整/缝/内部支持端点计数一致。逐调用warm/active grad/known/time轨迹也保持。

全部实际三个梯度原图没有导出或在CPU独立重算；本轮是作者复核完整指标与固定原值，不能替代独立全图审查或另一fresh参考路径。

## 同步成本、预算和退出

| 阶段 | 秒数 | 联合/音频/表情/手势各调用 |
|---|---:|---:|
| 完整普通轨迹（含warm） | 47.915888 | 1000 |
| 原CFM VJP/完整B1保存/CPU梯度收集/恢复B0 | 2.453860 | 1 |
| 完整checkpoint初始轨迹 | 60.272875 | 1000 |
| 一次加权滚动VJP | 84.355373 | 800 |

原CFM阶段时间包括实际反向、原值收集、B1/B0和图释放，不能当纯CFM forward吞吐。共2801实际字段调用各，两个参数VJP；owner 225.813000秒（约3分46秒）。所属树RSS峰5,504,901,120字节（约5.13GiB），CUDA allocated峰2,766,941,696、reserved峰2,954,887,168字节。固定owner600/worker480/watchdog505秒、8GiB RSS/6GiB CUDA/32MiB输出，启动前至少16GiB主机free/8GiB GPU free实际预检；没有续期或retry。

实际完整Double参数/buffer hash最终等于初始，回原dtype保持源E9全encoder内容；模块模式、原开关、Python/NumPy/CPU/CUDA RNG恢复。原Popen物理关闭、所属Job空且关闭、原PID/birth已不运行。原E281/E277保护结果、源码和材料保持，正式论文草稿未改。

## 下一对照与论文关系

本轮验证跨窗口连续性辅助目标能接入原训练损失后的零更新状态流程，已有滚动方向在原CFM引发BN变动并恢复后精确保持。它补的是论文方法实际训练实现的工程基础，尚未证明训练稳定、质量改善或高精度训练成本可接受。

下一只对原self-history做两fresh路径全参考：baseline1000+combined1801+reference7401=10202模块调用，11参数VJP（两个originalCFM、一个联合rollout、8分项）。分别compare original_total/rollout_weighted/total全部552/156M坐标原atol1e-6/rtol1e-4，exact B1、输出/历史/标量和原完整状态保持；不能用本轮或E281存档梯度代替fresh参考。

依据本轮实测，线性owner投影963.383秒（约16.06分钟），不是已测完整成本。需保留一original和两auxiliary CPU Double地图共3,745,013,376字节，逐参数比较second original后立即释放，total仅分块算，不保留另两份total。综合E282及E279/E281实际峰值加地图的保守主机投影9,005,272,960字节（约8.39GiB），不直接复用8GiB预算。建议新10GiB树RSS、20GiB host free预检、6GiB CUDA/32MiB输出、既有独立E2791200时钟schema固定owner1200/worker1080/watchdog1105。**新执行器与运行预算尚未签发**；本轮没有额外GPU参考、cold两分支或训练。

证据：[冻结协议](../../logs/e282_original_two_branch_self_history_cost_20261014/protocol_v1.json)、[实际终态/资源](../../logs/e282_original_two_branch_self_history_cost_20261014/actual_outcome_v1.json)、[CPU作者复核](../../logs/e282_original_two_branch_self_history_cost_20261014/author_review_v1.json)、[42原始数组](../../logs/e282_original_two_branch_self_history_cost_20261014/raw_two_branch_self_history_v1.npz)、[下一fresh参考设计](../../logs/e282_original_two_branch_self_history_cost_20261014/next_original_two_fresh_branch_self_reference_design_v1.json)。
