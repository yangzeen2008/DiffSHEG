# C-010 基于v5的固定配对：两组训练完成，端点汇总技术STOP

2026-11-06。用户直接回复明确的“现在开始基于v5的新一次固定配对，各755次更新、总120分钟、异常即停、不自动重试”问题，授权本次20261106_single_v4。独立新source／许可／claim／输出，不重用任何旧许可或旧140更新状态，从原E9／Adam1510开始。

本次绑定已验证的4096读取映射工厂和两组恢复前的独立重置，其余数值阶段、数据／随机流、loss、历史路径及评价保持。原12 GiB RSS、16 GiB可用主存准入和其余时间／GPU／磁盘限制不变，没有smoke、自动重试、恢复或扩步。

[活动计划与消费许可](../../logs/c010_auxiliary_pair_launch_20261106_single_v4/)；[实际输出与事件](../../logs/c010_auxiliary_pair_real_20261106_single_v4/)。唯一supervisor／owner各启动一次，原E9及完整Adam恢复通过；两组初始model、parent_adam、trainable_layout、rng_after_restore四项收据相同。没有使用旧140更新状态。

## 实际结果

A_nine与B_four各完成755次更新、1505次训练根调用，共1510次更新／3010次训练调用。每组e010至e014五份干净TAR及五份RNG旁件均已保存，共10份checkpoint；最终STOP事件确认没有进行中的optimizer step。最后干净B终点事件约1802.063秒，外层关闭耗时1804.281秒。生成、固定风险、质量评分均尚未执行。

| 终点 | TAR SHA-256 | 模型状态 SHA-256 |
| --- | --- | --- |
| A_nine/e014 | `0624b0c97ec7fb3a841d64fb48421f406347c23ff598e23f84f470c66b53c568` | `9f3e063c11fc01cfe81968b5a25f374a3588b2061aacdac80258bfef41b910f9` |
| B_four/e014 | `448095689bdc8d000502a5b3eef7819e068e7b1bed466b02d6c420d3ec8e042e` | `7a4616077bea9ac4824d32a20d932192ed059ed75403a863f13883eeb1ab9df3` |

完整路径、字节数与RNG绑定见[单次消费与端点收据](../../logs/c010_auxiliary_pair_launch_20261106_single_v4/activation_consumption_v1.json)。摘要来自运行中干净checkpoint发布；后续元数据交接仅复核存在、大小和事件一致性，未再次读取约18.8 GB权重内容。独立评价仍须验证选定权重摘要及模型身份。

外层采样所属树RSS峰4885319680字节，约4.55 GiB；worker已观察CUDA allocated／reserved峰分别7713108992／8636071936字节，约7.18／8.04 GiB。映射候选让两组训练在原12 GiB RSS上限内完成；这不是质量改善证据，也不保证尚未执行的生成／评分资源。退出后设备背景占用1370 MiB，含其他程序，不能当本次独占用量。外层记录452个历史PID/create-time身份全部退出，并非452个并发worker；清理错误为空。

## 技术停止及后续

两组训练完成后，写根目录`endpoints.json`前执行冗余`path.parent.mkdir(exist_ok=True)`。Python仍发出`os.mkdir`审计，已有根目录的相对路径为`.`，不在既有声明目录集合内，触发`Unknown output directory`。汇总文件没有创建，尚未进入生成，不构成A/B科学结果。

本次以`STOP_NO_AUTOMATIC_RETRY`关闭，许可已消费；旧输出／代码／STOP完整保留。不能为修元数据再训练。已另建只覆盖JSON发布方法的默认关闭v6，并完成一次真实安装IO的CPU验证；[修复与独立评价交接](2026-11-06-c010-saved-endpoint-publication-and-evaluation-handoff.md)绑定本次两份e014及E9，下一只实现独立零更新评价，不恢复训练或继承虚假训练计数。
