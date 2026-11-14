# C-010 v471 · 前瞻噪声配对的合成验收

更新于 2026-11-12。新增可导入的采样与评分单元，命令行入口只执行合成验收。采样函数使用 SHA 绑定的原 RK4 函数体，每窗在复制的函数全局命名空间替换两笔随机调用的入口。B、R 的调用透传，C 的窗 0、W 的窗 1 只对第一笔运动噪声的帧 30–33 取反。记录两个原始随机输入、保留噪声、条件、已知历史和采样后 RNG 的摘要。W 复用 B 的完整首窗，R 的暖窗前缀必须与 B 逐字节一致。原模型和默认采样文件没有改动。

| 合成检查 | 结果 |
|---|---|
| 原生采样器无扰动输出与最终 CPU RNG | 逐字节相同 |
| 四链拼接 | 各 60 帧，15 个窗口，3000 次合成场调用 |
| 随机支持 | 30 笔原调用，仅两窗第一笔的帧 30–33 取反 |
| 原物理 scorer | 4 条，3 组共 867 项有符号代价，另保留 15 项核心差值 |
| 失败检查 | 5 项拒绝，捕获缺项、改写、历史错配、第二笔噪声错配、骨架 SHA 变化 |

验收从原源码提取采样函数，以合成速度场驱动。额外两次单窗调用比较无扰动包装前后的完整输出和 RNG。评分前先核对四份捕获、随机支持和历史，再用原目标拼接逻辑及原物理 scorer 读取合成标签和骨架。真实接入时，目标读取器要求登记册、源骨架及标签分别满足冻结 SHA。所有评分输出仍标识自然度未测、协调未建立。合成流程耗时 6.896 秒，不能用来估算授权主机的实际模型耗时。

本轮消除了配对设计是否能保持随机顺序、只扰动预定切片并生成完整评分输入的工程不确定性。真实运行仍需独立的所有者资源约束、checkpoint 与音频认证、隔离的生成和 CPU 评分进程，以及授权主机上的可比耗时。未提交运行或读取真实标签、权重和封存输出。没有新姿态、幅度、表情、协调或质量代价结果，原 I/AT、v5、STOP、claim 和 neural 最终 RNG/flags 的证据边界沿用。

唯一下一步是 `C010_FM_LOOKAHEAD_NATIVE_TIMING_FEASIBILITY`，从已发布回执核对真实 FP32 的可比耗时，给出 3000 调用在既定时限下的可行性范围。

[可执行单元](../../logs/c010_fm_lookahead_paired_noise_execution_preflight_JSON_20261111_v1/paired_noise.py) · [合成验收凭证](../../logs/c010_fm_lookahead_paired_noise_execution_preflight_JSON_20261111_v1/synthetic_preflight_v3.json) · [证据与下一步](../../logs/c010_fm_lookahead_paired_noise_execution_preflight_JSON_20261111_v1/fm_lookahead_paired_noise_execution_preflight.json) · [冻结范围](../../logs/c010_fm_lookahead_paired_noise_execution_preflight_JSON_20261111_v1/next_single_unit.json)
