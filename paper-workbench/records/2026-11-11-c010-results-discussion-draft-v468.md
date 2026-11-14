# C-010 v468 · 前瞻 key/value 与归一化

更新于 2026-11-12。固定单层输入，在每个注意力头、每个 key 通道中，令 C 为保留的 [0:30]（暖窗含已知前缀），L 为前瞻 [30:34]。两段的 exp(key) 总量为 Z_C、Z_L，前瞻归一化权重 m = Z_L/(Z_C + Z_L)，各段内部归一化后的 value 均值为 μ_C、μ_L。源代码先沿时间对 key 归一化，再聚合 value。原始汇总为 (1−m)μ_C + mμ_L。只清零前瞻 value 后为 (1−m)μ_C，前瞻仍占归一化分母。理想屏蔽前瞻 key/value 后为 μ_C。

原始与理想屏蔽的逐通道差为 m(μ_L−μ_C)。只清零 value 与理想屏蔽的差为 −mμ_C。原始与只清零 value 的差为 mμ_L。各自的差为零给出该通道相等的充要条件。对某个提交 query，投影前相等只要求 query 加权的向量差为零，通道之间可以抵消。若用源码的 src_mask 屏蔽这四帧，该层会对前瞻 key 加 −1,000,000 的有限偏置并清零 value。精确实数算术下，它仍留下比例 εZ_L/(Z_C + εZ_L)，其中 ε = exp(−1,000,000)。浮点等价取决于归一化实现和数值范围。

一个 34 帧、单 key 通道的算术例子里，保留和前瞻的逐帧 exp(key) 分别为 1、5，value 分别为 2、7，得到 m = 2/5。

| 对照 | 提交位置的注意力汇总 | 对前瞻共同 key logit 的导数 |
|---|---:|---:|
| 原始前向，或仅移除前瞻损失 | 4 | 6/5 |
| 仅清零前瞻 value | 6/5 | −12/25 |
| 理想屏蔽前瞻 key/value | 2 | 0 |

仅保留提交损失时，若提交平方误差的目标为 2，原始前向对共同前瞻 value 的损失导数仍为 8/5。只清零 value 后，前瞻 key 仍可通过分母改变提交汇总。屏蔽整帧 key/value 则同时改变保留 token 的归一化，并在固定配置的 encoder 中移除前瞻 token 已混入的音频贡献。源码在进入该层前拼接音频和额外条件，所以这个干预也改变了该层使用音频的范围。共享参数和投影、残差及后续积分在此次单层公式的范围之外。

本轮确认了三种干预的前向差异以及只清零 value 时残留的梯度路径。没有动作质量收益或退化的新测量。I/AT 与讨论 v5、旧代价、STOP 和 claim 沿用。自然度、协调、跨样本转移与原 neural 最终 RNG/flags 仍未知。

唯一下一步是 `C010_FM_LOOKAHEAD_RK4_PATH_ISOLATION`，核对 RK4 各次场求值、前缀锚定和跨窗历史，求出前瞻运动扰动不传入提交轨迹的充分条件。

[归一化推导、精确反例和源码行](../../logs/c010_fm_lookahead_kv_isolation_and_renormalization_JSON_20261111_v1/fm_lookahead_kv_isolation_and_renormalization.json) · [唯一下一步的冻结范围](../../logs/c010_fm_lookahead_kv_isolation_and_renormalization_JSON_20261111_v1/next_single_unit.json)
