# R-2026-09-26-015：已知开发链训练终点的联合晋升复核

关联 **D-074、C-017**。本轮只读[E-094全数据同起点配对](2026-09-25-v5-full-cache-lr-transfer.md)与[E-095后期学习率配对](2026-09-25-v5-late-lr-intervention.md)的保存汇总，不训练、不调用模型、不读取R-016/017/052封存验证候选输出，也不改变已有阈值。两份归档的E9自身历史**全局与逐链字典完全一致**，五条源链均为`0/1000/2000/3000/4000`；[只读复算](../../bvh_output/root_motion_validation/principal_v5_temporalA/training_candidate_pareto_v1/summary.json)记录输入SHA、七项指标及逐链计数。这里是看到结果后的描述性Pareto复核，**不是事先冻结的新准入门槛**。

比较范围固定为自身历史、100窗、零后处理的七项：手臂段内jerk、手臂姿态RMS、手指姿态RMS、全脸系数RMSE、嘴/颌系数RMSE取越低越好；手臂速度/GT和窗口幅度/GT仅以离`1`的绝对距离描述。单条链20窗相互重叠，独立报告单位为五条源片，不能用100窗做独立显著性检验；单条GT也不是自然度唯一标准。

| E14在E9后降LR，相对E14维持LR | 五条链中更好的条数 | 全局值（降LR / 维持LR） |
|---|---:|---:|
| 手臂段内jerk | 5/5 | `1.406 / 1.691 ×GT` |
| 手臂姿态RMS | 5/5 | `29.914° / 33.326°` |
| 手指姿态RMS | 4/5 | `14.871° / 15.435°` |
| 全脸系数RMSE | **0/5** | `0.13028 / 0.11715` |
| 嘴/颌系数RMSE | 3/5 | `0.08227 / 0.08174` |
| 手臂速度更接近GT | 3/5 | `0.988 / 1.137 ×GT` |
| 窗口幅度更接近GT | 3/5 | `0.930 / 1.050 ×GT` |

所以后期降LR确实在本批五片都改善手臂两项，但全脸误差也在五片**全部增加**；不能按手势收益晋升联合模型。相对E9起点，E14降LR在手臂jerk、手臂姿态和全脸误差上各只赢`3/5`片。按上述七个全局描述项，E14降LR优于E4，但E9、E14维持LR、E14降LR三者彼此均不支配；“优于弱E4”也不是正式质量放行。两份实验都已反复使用这五条开发链，且E14降LR自身历史姿态仍约`29.9°`，尚无独立确认或自然度盲评。

后续[GT来源复核](2026-09-26-v5-known5-source-provenance.md)确认五片只覆盖四位说话人，其中两片同属说话人0。相对维持LR的五片手臂收益/全脸退化方向在四位说话人仍一致；相对E9的`3/5`片改善在说话人层仅`2/4`，各指标改善的人也不完全相同。故本表不能解释为五次独立确认。

**决策边界**：保留所有检查点供诊断，当前不从E9/E14中指定新默认、不消费封存链选赢家、不仅凭jerk追加训练。新的模型或方法若要进入一次性确认，应先在结果盲训练开发片上满足事前固定的保真、幅度、手指、全脸/嘴部、入口与内部动态及资源门槛；本次事后Pareto计数不能替代该协议。此结论不推断Flow Matching原理正确或错误，只说明现有候选尚无被联合证据支持的晋升理由。

- [可复算的只读脚本](../../assets/audit_v5_training_candidate_pareto.py) / [七指标与逐链计数](../../bvh_output/root_motion_validation/principal_v5_temporalA/training_candidate_pareto_v1/summary.json)
- [正文多指标图](../../article/figures/v5_training_tradeoff_known100.png) / [归档E-094逐片结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/summary.json) / [归档E-095逐片结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/summary.json)
