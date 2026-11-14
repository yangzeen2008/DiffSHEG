# C-010 v494 · 绝对幅度误差无法识别跨块距离方向

更新于 2026-11-12。按 v493 冻结的 `val_chain_00000`、种子 1234、右手案例，使用 E9、I、AT 在整窗和六个 10 帧块的 21 项公开世界坐标 RMS 幅度绝对误差。该例在 AT 相对 I 整窗改善的同时有块内退化。

原指标按每对不同帧只计一次。60 帧有 1,770 对，其中六个块内各 45 对，共 270 对，跨块 1,500 对。令 A 为整窗原始成对 RMS，Aᵦ 为第 b 块的原始成对 RMS，C 为跨块成对距离平方的均值，则 `1,770 A² = 45 Σ Aᵦ² + 1,500 C`。原成本在开方后取与 GT 的绝对差，原始平方项的方向由此可能丢失。

以同一个合成 GT 构造两组一维轨迹。六块用居中的两点残差确定各块内 RMS，用前三块、后三块的对称均值确定整窗 RMS。两组的 E9 轨迹及各臂块内 RMS 相同。I 和 AT 的整窗原始 RMS 在一组都高于 GT，在另一组都低于 GT。两组各复现全部 21 项绝对误差，最大差 1.07e-14 cm，小于冻结的 1e−9 cm。通过枚举帧对和块均值／残差公式分别核验，AT−I 的跨块均方距离之差在两组分别为 **-80.7269 cm²** 和 **+47.3479 cm²**。

本轮确定这 21 个绝对误差不能识别该例的跨块方向，即使在两个构造中共用 GT 和各臂块内 RMS 也一样。直接记录一个跨块均方的带符号 AT−I 差值即可识别方向，也可由两臂原始整窗平方 RMS 与六块原始平方 RMS 的和恢复。构造限于该案例的 RMS 成本，未匹配最大成对距离、姿态、表情和其他代价，未新增动作质量或 FM 成因证据。原三个 REGRESSION_STOP、自然度、协调及原 neural 最终 RNG/flags 的未知保留。

唯一下一步为 `C010_IAT_WORLD_RMS_AND_MAX_CROSS_BLOCK_BOUNDS`，核对加入同一案例的公开最大成对距离误差后，RMS 与直径的必要约束能否确定跨块方向。

[合成轨迹坐标](../../logs/c010_IAT_world_rms_cross_block_identifiability_JSON_20261111_v1/synthetic_pairwise_witnesses.csv) · [公式与逐项复核](../../logs/c010_IAT_world_rms_cross_block_identifiability_JSON_20261111_v1/iat_world_rms_cross_block_identifiability.json) · [唯一下一步](../../logs/c010_IAT_world_rms_cross_block_identifiability_JSON_20261111_v1/next_single_unit.json)
