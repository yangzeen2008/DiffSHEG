# E9 表情到手势消融零更新验收

2026-11-14。按[冻结协议](2026-11-14-e9-expression-to-gesture-ablation-protocol.md)，已接通两臂从 E9 恢复、固定训练日程、终点滚动生成及配对评分的本机入口。RTX 4070 SUPER 上的零更新验收通过，正式 755 步配对尚未执行。 [执行脚本](../../assets/e9_expression_gesture_ablation.py) · [冻结配置](../../logs/e9_expression_gesture_ablation_20261114_v2/plan.json) · [验收终态](../../logs/e9_expression_gesture_ablation_20261114_v2/verification.json)

## 实际验收

| 核验 | 观察 |
|---|---|
| 两次独立恢复 | 编码器、Adam1510、矩、参数布局及恢复后的 RNG 摘要完全匹配。固定学习率设置后的 Adam 矩保持。 |
| 冷窗与 20 帧已知前缀 | 保留组的手势输入和完整 192 维输出逐值等于生产 E9。置零组在实际 `encoder_ges` 输入中只改变 51 维表情槽，保留其余音频特征。已知历史按原掩码送入保留组；同状态单次前向的表情输出逐值一致，手势输出发生变化。 |
| 原训练闭包 | 每组取冻结日程首两个 128 样本微批，执行原九项损失、全模型反传、按样本数累积和梯度裁剪。两组 RNG／流时间／前缀掩码摘要相同。552 个参数梯度到达，参数及 Adam 状态核对保持，优化器更新为 0。训练模式的临时缓冲随验收进程退出。 |
| 滚动生成 | 每组在固定四段录制上运行种子 144123 的首窗、下一窗和首窗重放，共 600 次根前向。首窗重放逐值一致，续窗完整 20 帧等于自身上一窗历史，编码器状态哈希未变。 |
| 评分和裁决 | 使用冻结评分参考和同一组合成窗口完成 CPU 评分。相同输出得到零主效应、四片零胜、护栏并列通过。另核验正向支持、聚合护栏失败、只一位说话人获益、收益不足、零分母和错配片段六种判定路径。 |

四个独立验收进程正常退出，累计 178.875 秒。两个训练验收的 Torch CUDA 峰值均为 allocated 7,285.72 MiB、reserved 8,054 MiB。真实验收覆盖两个微批的累积和裁剪，未实测执行 Adam step 时的峰值或完整五轮耗时。正式阶段会重新检查本机可用内存。原首版在进入模型前因 Windows 虚拟环境的启动进程层级导致 PID 绑定误拒，修正版使用父进程传递的启动标识并通过。 [首版停止日志](../../logs/e9_expression_gesture_ablation_20261114_v1/verification_attempt01/verify_enabled.log) · [保留组训练验收](../../logs/e9_expression_gesture_ablation_20261114_v2/verification_attempt01/verify_enabled.json) · [置零组训练验收](../../logs/e9_expression_gesture_ablation_20261114_v2/verification_attempt01/verify_zero.json)

## 正式入口

从仓库根目录显式调用。入口复核已通过的验收回执、原协议和当前源码摘要，新输出目录独占创建。两组训练各 2,700 秒上限，两个滚动生成各 900 秒上限，CPU 评分 120 秒上限。训练进程预检为至少 12 GiB 可用主存、9 GiB 可用显存，并设置 PyTorch 分配器额度 9 GiB。两个固定终点各完成 755 步并通过同起点和随机日程检查，才顺序生成；两组输出哈希和完整形状核验后才打开评分标签。失败保留阶段日志和已有工件。

```powershell
$env:NUMBA_CACHE_DIR = Join-Path $env:TEMP 'diffsheg-rolling-numba'
.\.venv\Scripts\python.exe assets/e9_expression_gesture_ablation.py run --plan logs/e9_expression_gesture_ablation_20261114_v2/plan.json --directory logs/e9_expression_gesture_ablation_20261114_v2/formal_attempt01
```

正式比较的主指标和六项聚合护栏沿用原冻结方案。当前实测范围支持入口和单一输入差异，表情条件的生成质量效应仍待固定终点评价。
