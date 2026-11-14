# C-010 v495 · 加入最大成对距离仍无法识别跨块方向

更新于 2026-11-12。延续 v494 的 `val_chain_00000`、种子 1234、右手。对 E9、I、AT，各保留整窗和六个 10 帧块的成对 RMS 与最大成对距离绝对误差，共 42 项。冻结假说检验这些数据与必要标量约束能否排除一个跨块变化方向。

构造了共享 GT 的两组一维轨迹，满足约束并可直接枚举原指标所用的无序帧对。每个 10 帧块以两端极值及八个对称的内部点固定 RMS 和直径。第一块和第六块的最外端固定全局直径，另外四块中心连续移动。目标整窗离均值平方和落在可行端点之间，故能同时配出整窗原始 RMS。每组对全部 42 项绝对误差的最大匹配差为 1.07e-14 cm，低于 1e−9 cm。两组的 GT、E9 轨迹与每臂的块内 RMS 和直径一致。

两组经独立枚举各自的 1,500 个跨块帧对后，AT−I 的跨块距离平方均值之差分别为 **-106.3627 cm²** 和 **+72.9421 cm²**。两种符号均由真实可构造的一维欧氏点列实现，必要标量约束也全部通过。该固定案例加入最大距离绝对误差仍不足以确定方向。一个直接记录的带符号跨块距离平方均值之差可以消除这项歧义。

本轮证据限于两种幅度代理及该公开案例。未匹配其他代价、实际骨架或已生成轨迹，未新增姿态、抖动、自然度或协调测量。原 I/AT 三个 REGRESSION_STOP 保留，原 neural 最终 RNG/flags 仍未知。

唯一下一步为 `C010_IAT_WORLD_AMPLITUDE_TEMPORAL_ORDER_JERK_WITNESS`，保持同一组幅度误差及跨块距离，仅重排块内帧，检验这些幅度统计能否约束 jerk 误差变化方向。

[一维点列](../../logs/c010_IAT_world_rms_and_max_cross_block_bounds_JSON_20261111_v1/synthetic_rms_diameter_witnesses.csv) · [42 项成本与约束核验](../../logs/c010_IAT_world_rms_and_max_cross_block_bounds_JSON_20261111_v1/iat_world_rms_and_max_cross_block_bounds.json) · [唯一下一步](../../logs/c010_IAT_world_rms_and_max_cross_block_bounds_JSON_20261111_v1/next_single_unit.json)
