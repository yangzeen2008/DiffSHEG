# C-010 保存终点独立评价v2：完整结束，两组未过联合门

2026-11-06。延续用户此前多次“继续推进”的独立零更新评价授权；本次用户问“现在呢”时查询到空闲显存10454 MiB、可用RAM约21.00 GiB，已满足原准入，遂接续同一任务。查询不是原owner准入保证，owner随后自行复核通过。不是新训练授权。

[独立准备与许可](../../logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2/)；[实际输出](../../logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2/)。[v2准备器](../../assets/prepare_c010_saved_endpoint_evaluation_v2.py)只重新绑定命名控制副本、输出与claim，AST归一后与v1相同；后端、数值规格、输入、24768调用预算、4800秒总时限及资源／质量门保持。旧v1显存准入STOP和已消费claim不复用。

本次外层启动一次，资源准入通过，worker完成30条生成、768次固定风险、30份物理评分和独立JSON联合判定，正常收束。实际24768次评价根调用，训练调用／update attempt／参数更新均0，不构造optimizer、不恢复Adam、不重复训练；checkpoint载荷反序列化包含原完整文件，不能声称序列化Adam字节完全没有被访问。

外层耗时1063.563秒，约17.73分钟；worker最终事件精确计数匹配，清理错误为空。外层361个／owner102个历史PID/create-time身份全部退出并被后置复核，非同时并发数。外层采样树RSS峰2594058240字节（约2.42 GiB），worker峰1999319040字节；CUDA allocated／reserved峰690547712／702545920字节（约658.56／670 MiB）。退出后设备背景占用1514 MiB，包括其他应用，不是本次独占峰值。原训练两组755更新终点保持，未写新的TAR／RNG。

最终判定为NO_QUALIFIED_RECIPE_THIS_PANEL，属于完整开发面板的数值结果，非技术STOP。A五项核心均改善超过5%，但1047条成本退化；B核心弱于A，且1081条成本退化。全部8670项成本差异及对应收益／退化保留。[完整结果及科学解释](2026-11-07-c010-fixed-pair-complete-panel-result.md)；[单次完成消费回执](../../logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2/activation_consumption_v1.json)。本次已结束、许可消费，无自动重试／扩步／恢复／新队列，下一仅分析已有产物。
