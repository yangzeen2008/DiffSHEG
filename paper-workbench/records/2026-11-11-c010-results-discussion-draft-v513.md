# C-010 v513 · 首窗种子与自身历史传播的源码对照

更新于 2026-11-12。沿用 v5 原 I/AT 协议和 v512 的固定种子结果。原评估入口调用 `run_evaluation`，后者通过 `self._generate` 进入当前评估类。当前覆盖方法直接调用 `B.RealBackend._generate`，绕过 v5 发布类的同名包装。生成全部结束才进入标签解锁。[当前入口](../../assets/c010_antithetic_pair_real_ports_v1.py#L122) · [调用点](../../assets/c010_saved_endpoint_evaluation_backend_v1.py#L189) · [实际数值体](../../assets/c010_antithetic_pair_real_ports_v1.py#L100) · [标签解锁](../../assets/c010_antithetic_pair_real_ports_v1.py#L109)

数值体每个窗在 `case.seed+wi` 重置 Python、NumPy、Torch CPU 和活动 CUDA 流。采样器直接抽取初始 `randn` 及固定前缀 `randn_like(gt)`。首窗也传入零 `gt` 张量并抽取第二项，掩码全假使该前缀噪声不经插补作用于输出。续窗将上窗 `[10:30]` 全 192 维写入前 20 帧，固定前缀噪声在各 RK4 子步参与插补。生成完还经过配置控制的释放混合和旋转修复，原前缀等值检查保留。[每窗种子](../../utils/c010_auxiliary_bundle_real_backend_v1.py#L350) · [初始抽样](../../models/flow_matching.py#L246) · [前缀抽样](../../models/flow_matching.py#L252) · [掩码插补](../../models/flow_matching.py#L272) · [历史传递](../../utils/c010_auxiliary_bundle_real_backend_v1.py#L354) · [提交范围](../../utils/c010_auxiliary_bundle_real_backend_v1.py#L374)

四窗分别提交全局 `[0:30]`、`[30:40]`、`[40:50]`、`[50:60]`，续窗的前缀依次是 `[10:30]`、`[20:40]`、`[30:50]`。原两种子对应对角，混合格是尚未执行的对照。

| 首窗／后续 | 首窗 | 续窗 1 | 续窗 2 | 续窗 3 |
|---|---:|---:|---:|---:|
| LL | 1234 | 1235 | 1236 | 1237 |
| LH | 1234 | 4322 | 4323 | 4324 |
| HL | 4321 | 1235 | 1236 | 1237 |
| HH | 4321 | 4322 | 4323 | 4324 |

保持后续直接随机流时比较 LL 与 HL、LH 与 HH，可以检验首窗改变经历史传播的有限影响。固定首窗比较 LL 与 LH、HL 与 HH，得到续窗种子安排的总影响，其中包括续窗之间继续传递的历史。相同首窗格的前 30 帧应相同。相同续窗格的每窗两份抽样摘要应相同，继承前缀可以不同。上述是源码可分离性和未来对照条件，实际混合格的随机值、传播方向、收益和退化尚未观测。模型及外部帮助函数的其它随机路径和实际运行配置还需独立核验。

本轮确定了独立重置点和可检验的自身历史路径，未增加动作质量证据。原三个 REGRESSION_STOP、全部姿态、表情、幅度成本、自然度、协调和原 neural 最终 RNG/flags 的未知保留。四格共 3,200 次场调用是源码计数，未分配新预算。

唯一下一步为 `C010_IAT_FIRST_WINDOW_SEED_OFFLINE_TRACE_CONTRACT`，在纯合成回执上实现并核对四格种子与历史检查。

[四格种子表](../../logs/c010_IAT_first_window_seed_propagation_source_identification_JSON_20261111_v1/first_continuation_seed_counterfactual.csv) · [源码锚点与核验](../../logs/c010_IAT_first_window_seed_propagation_source_identification_JSON_20261111_v1/iat_first_window_seed_propagation_source_identification.json) · [唯一下一步](../../logs/c010_IAT_first_window_seed_propagation_source_identification_JSON_20261111_v1/next_single_unit.json)
