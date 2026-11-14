# 重建型完整滚动监督的真实两更新消融结果

R-2026-10-14-022 / E-290 / D-240 / C-038，2026-10-14。**唯一新组2次真实Adam更新完整完成，CPU作者复核通过；两案LOCAL_REGRESSION_STOP，候选关闭。** E287旧4次+本次2次共6次实际更新，不追加、重跑或升级。重建组与原损失基线变化很小，未出现八分量组那种强活动压缩，但未解决原有问题；按原330项容差0规则cold34/self57回归，候选停止。

## 实际对照与授权

本轮用户“继续推进”直接回复上一轮“是否开始唯一重建组、最多2更新/20分钟”的明确启动问题，[新鲜预检/范围回执](../../logs/e290_reconstruction_trial_preflight_20261014/preflight_and_scope_v1.json)只记录此具体授权。原loss+完整rollout pose/face各0.125，其余六个新增rollout导数项0；原CFM已有时序项保持，没有调系数/重新归一化/加活动惩罚或后处理。相同E9/原保存Adam1510步及动量、同局部seed/输入、LR0.0002/clip0.5/BN流程，新组实际两次step到1512，B1每步完整提交一次。

新起点完整模型/Adam与E287两个历史组匹配；初始cold及self commit/warm/history逐字节复现，首步原CFM全部9项+总值完全相同。历史环境全局RNG未导出，未假称全局hash复原；新进程自身模式/options/RNG执行前后hash保持。原损失与八分量为冻结历史参照，非本轮重跑或同期3组。只一个Scott已见train片、seed144123、两个重叠单位，每组2更新，无独立泛化/感知/多样性或显著性结论。

## 全部组的物理结果

| 模式 / 物理指标 | 原损失基线 | 重建型rollout | 八分量rollout |
|---|---:|---:|---:|
| cold_start / 全身姿态角RMS（度） | 37.5771 | 37.5414 | 26.4695 |
| cold_start / 右臂姿态角RMS（度） | 36.6141 | 36.6205 | 45.8696 |
| cold_start / 表情系数RMSE | 0.0890861 | 0.0890795 | 0.0848686 |
| cold_start / 自身手势jerk RMS/GT | 2.39463 | 2.39177 | 0.41988 |
| cold_start / 全身活动幅度/GT | 1.60128 | 1.60016 | 0.525165 |
| cold_start / 右手指活动幅度/GT | 1.30194 | 1.30087 | 0.367956 |
| cold_start / 表情时间标准差/GT | 1.09282 | 1.09276 | 0.535889 |
| self_history / 全身姿态角RMS（度） | 43.7939 | 43.747 | 28.7395 |
| self_history / 右臂姿态角RMS（度） | 32.6371 | 32.6255 | 48.0294 |
| self_history / 表情系数RMSE | 0.100684 | 0.100677 | 0.107707 |
| self_history / 自身手势jerk RMS/GT | 1.92306 | 1.92015 | 0.408904 |
| self_history / 全身活动幅度/GT | 0.648922 | 0.648866 | 0.336589 |
| self_history / 右手指活动幅度/GT | 0.404467 | 0.404138 | 0.152137 |
| self_history / 表情时间标准差/GT | 0.936355 | 0.936253 | 0.428551 |

![局部对照](../../logs/e290_reconstruction_trial_review_20261014/reconstruction_ablation_v1.png)

冷启动重建组全身pose RMS变化-0.0949%，手势jerk匹配误差MSE变化-0.2051%；self分别-0.1072%/-0.2330%。这些变化很小，但不是浮点恒等或统计等价证明。重建组冷启动左臂活动幅度绝对误差+0.00036556rad、右臂+0.00024892rad；self右手指幅度误差+0.00013943rad、全脸时间标准差误差+0.0000070原系数等回归均保留，不能只展示小收益。

主判断重建vs原损失基线：cold34/173回归、68项连续性误差改善；self57/157回归、47改善，两案STOP。数量表示相互相关的核验项，不代表严重性、独立样本或显著性；规则容差0保持，不看结果后加容差。全8旧33/40回归完全复现、旧STOP保持。重建vs全8描述性比较cold140/self117回归且导数误差没有改善项，主要因全8动态误差更小；不能因此把全8原活动/右臂代价忽略而重新准入。

重建组相对基线未新增同量级活动压缩。例如self右手指活动/GT，基线0.40447、重建0.40414、全8 0.15214；表情活动基线0.93635、重建0.93625、全8 0.42855。但基线及重建自身历史手指活动仍低于GT，其问题在加入额外六项之前就已存在。结论仅为当前新增滚动导数块与更强压缩相联系；不是所有抖动来自该块，也不能从这个干预定位单个项。移除六项还改变总辅助权重、clip/Adam及后续自身历史互动，故非等范数或分量因果份额。

## 成本、完整复核与资源终态

owner608.782秒（10.15分钟），6阶段各模块800/1000/1601/1801/800/1000，共joint/audio/expression/gesture各7002；4完整参数VJP、2更新。RSS峰7.438GiB，CUDA allocated峰4.910GiB、reserved峰5.090GiB；原1200/1080/1105秒、8GiB RSS/6GiB CUDA保持。时间含真实Adam步骤和完整初始化/哈希/末端生成/保存/退出，不是step吞吐或加速比。

原始26数组/16唯一buffer原值/32完整映射，两总梯度完整552/156042224坐标worker finite/digest记录、8832固定样本保存。CPU核对完整初始bytes、第一次所有B0/B1与历史一致、cold B1==self B0、每BN counter一步+1且总+2、末端保存buffer==self B1；新完整560tensor Double/int推理权重有限、完整content hash与真实末端相同。实际worker检查全部Adam counters1512和空.grad；最终Adam地图及全梯度地图未导出/CPU独立重执行，不声称外部独立审查。

三种比较×330项=990指标行CPU逐行值/判定与worker CPU评分完全相同，包括所有基线/full历史正反指标；使用同CPU目标叶模块/物理GT支持，没有把GPU/CPU回放容差用于放宽质量线。原Popen物理句柄关闭、Job空且关闭，无cleanup失败，原worker已退出，旧源码/材料/正式草稿保护hash保持。

## 停止决定与论文交付

关闭当前固定两重建配方，保留全8关闭；不按当前梯度范数增大lambda、改clip/LR、挑checkpoint或扩步。结果把局部学习行为从工程链条中分离出来：仅重建项几乎保持原基线，而含新增导数块的配方产生较强平滑与活动代价。下一工作转论文事实/边界收尾或有区别的新目标设计，当前没有获准的新训练配方，正式质量NOT_EVALUATED/旧Float32门0/2/默认精度保持。

已创建独立[论文阶段性修订稿](../../article/thesis_draft_2026-10-14_rollout_ablation.md)：新增4.10三组局部结果/成本/图/限制，更新5.2/5.3/5.4的实际学习进度与未解决质量问题。它保留主比较空表和旧证据边界，不把局部结果提升为论文主贡献。原thesis_draft.md 88504字节/hash35f5e0aa…87112e17a仍保持，工作台主文档配置未改；新版是可评审的单独版本，未自动替换冻结原稿。

证据：[冻结协议](../../logs/e289_reconstruction_local_trial_20261014/protocol_v1.json)、[完整真实终态/关闭](../../logs/e289_reconstruction_local_trial_20261014/actual_outcome_v1.json)、[worker原件](../../logs/e289_reconstruction_local_trial_20261014/worker_result_v1.json)、[CPU作者复核](../../logs/e290_reconstruction_trial_review_20261014/author_review_v1.json)、[26原始数组](../../logs/e289_reconstruction_local_trial_20261014/raw_v1.npz)、[唯一末端权重](../../logs/e289_reconstruction_local_trial_20261014/original_plus_rollout_reconstruction_weights.pt)、[PNG](../../logs/e290_reconstruction_trial_review_20261014/reconstruction_ablation_v1.png)/[PDF](../../logs/e290_reconstruction_trial_review_20261014/reconstruction_ablation_v1.pdf)、[准备边界](2026-10-14-reconstruction-rollout-ablation-prepared.md)。PNG视觉检查通过；PDF同画布导出，未额外渲染。
