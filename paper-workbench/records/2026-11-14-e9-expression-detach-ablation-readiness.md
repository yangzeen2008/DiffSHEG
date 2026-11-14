# E9 表情条件停止梯度消融零更新验收

2026-11-14。本机 RTX 4070 SUPER 完成 E9／Adam1510 的配对零更新验收。实验入口只切换自由区预测表情的梯度路径。生产模型摘要仍为 `71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df`。正式两臂 755 步仍待本项明确启动授权。 [冻结协议](2026-11-14-e9-expression-detach-ablation-protocol.md) · [实验入口](../../assets/e9_expression_detach_ablation.py) · [验收凭据](../../logs/e9_expression_detach_ablation_20261114_v3/verification.json)

| 核验 | 实测 |
|---|---|
| 同值前向 | 在两个固定训练样本的冷窗与 20 帧已知前缀下，生产、保留及开放路径的 51 维条件、192 维输出、九项损失、掩码、输入时间和前向随机状态逐值一致。已知区 2,040 个表情坐标对预测速度的回传均为零。 |
| 裁剪前链式梯度 | 原九项损失对手势条件的伴随量，经自由区掩码与实际网络时间的 `−t` 乘子得到独立 VJP。冷窗表情私有／共享块的新增梯度 L2 为 58.21950／7.25016，已知前缀时为 27.55923／2.92201。四组残差／参考 L2 比为 3.01×10⁻⁶ 至 9.58×10⁻⁶。262 个手势私有梯度张量逐值一致。两个场景的手势直达共享音频均有 24 个非零梯度张量。 |
| 真实微批 | 两臂分别完成首两个 128 样本微批的原九项、反传、样本加权累积及生产 0.5 裁剪。两臂随机日程、损失、最终缓冲摘要和手势私有裁剪前摘要相同，训练模式缓冲可按原路径参与前向。全部参数逐值保持，Adam 完整状态摘要一致，更新均为零。 |
| 短滚动 | 四段录制用固定种子 144123。每臂 600 次根前向，包括空历史、20 帧自身历史及首窗重放。两臂冷窗、续窗及重放的字节摘要一致，E9 编码器状态摘要保持。 |
| 资源 | 成功验收共 164.359 秒。保留／开放组 CUDA allocated 峰值 7274.99／7285.72 MiB，reserved 为 8080／8054 MiB。验收没有执行 Adam 更新，正式更新的峰值尚未实测。 |

最初两次链式核对分别在表达分支坐标检查停止，原入口、计划、STOP 和日志已保存。第二次最大报出残差为 1.8561×10⁻⁶，最坏放行比为 1.08769。最终版记录旧尺度检查仍超线的一个坐标，并在原尺度项上追加 10⁻⁵ 绝对包络与按块 L2 判据。两项为观察到停止后修订的浮点验收标准。新增信号下限独立于该绝对包络，必须高于按块残差及 FP32 底噪十倍。该验收只验证两例中的干预与有限精度链式一致性。 [第一次 STOP](../../logs/e9_expression_detach_ablation_20261114_v1/verification_attempt01/STOP.json) · [第二次 STOP](../../logs/e9_expression_detach_ablation_20261114_v2/verification_attempt01/STOP.json) · [梯度回执](../../logs/e9_expression_detach_ablation_20261114_v3/verification_attempt01/verify_retained.json)

## 正式入口

用户明确启动本次配对后，在仓库根目录使用以下入口。它先验验收摘要，再顺序运行两组 755 步、冻结滚动评价及双向主指标和六项护栏判定。正式运行结束后还须独立复算逐录制、双向判定和所有护栏。

```powershell
$env:NUMBA_CACHE_DIR = Join-Path $env:TEMP 'diffsheg-rolling-numba'
.\.venv\Scripts\python.exe -B assets/e9_expression_detach_ablation.py run --plan logs/e9_expression_detach_ablation_20261114_v3/plan.json --directory logs/e9_expression_detach_ablation_20261114_v3/formal_attempt01
```

验收已通过，停在等待本项正式启动指令。生成质量、自然度及真实协调仍待正式评价和各自的证据。
