# C-010 默认关闭v3：受控PyTorch导入通过

2026-11-06。本轮接续Windows NUL修订，只完成一次实际PyTorch导入检查；没有启动新配对训练、恢复模型、打开研究载荷或重复旧评价／恢复验收。

## 检查范围

导入进程使用新建独立输出根、-B、CUDA_VISIBLE_DEVICES为空、实际v3 RuntimeIO安装、原缓存路由及空研究载荷白名单；在导入Torch之前安装审计并绑定活owner、实际worker PID/create-time、祖先、角色和nonce。训练权限为false，不调用正式owner_main、child_main或OwnedBackend.run_owned，也不创建训练许可。研究模型／训练器／数据集／runner导入另被拒绝。

owner总预算60秒，worker45秒，清理10秒，采样树RSS上限2 GiB，输出64 MiB。该探针只用已通过的身份、进程树、停止和stdout函数作为运行保护，不重新测试或扩展控制fixture。原九项CPU设备正例／拒绝反例结果沿用，不重跑。

## 原探针技术STOP与修正

[v1探针](../../logs/c010_torch_import_null_device_probe_20261106_v1/owner_result_v1.json)约0.344秒停止，未安装IO、未导入Torch。原因是我在探针中直接把Popen PID当作实际worker PID；Windows虚拟环境启动器另生Python子进程，原安装身份校验正确拒绝了错误绑定。3个记录身份退出，无清理错误；保留原源码／输出，不放宽身份检查。

[v2探针](../../assets/probe_c010_torch_import_null_device_v2.py)只将绑定改为运行器已有HELLO＋verify_descendant握手，复用对Windows启动器的既有处理；不修改正式控制层或研究代码。v1保留，v2使用独立新目录，只执行一次；这不是正式训练尝试的自动重试。

## 实际通过结果

[完整owner回执](../../logs/c010_torch_import_null_device_probe_20261106_v2/owner_result_v1.json)：

- 状态PASS_OWNED_TORCH_IMPORT_ONLY；owner约3.203秒，Torch导入约2.562秒，worker返回0、error为null、清理错误为空。
- Torch为2.1.0+cu121；IO安装成功，实际记录`open.windows_null_device`一次，设备nul、flags130，审计拒绝0；已实际经过原故障点。
- 采样所属树RSS峰405975040字节（约387.168 MiB），不是Torch allocator或操作系统硬内存上限认证。
- CUDA未初始化，无GPU查询；研究载荷读取、研究模型导入、模型调用、优化器更新、采样和新评分均0，生成后标签门未解锁。
- 3个PID/create-time记录身份均退出，无后台import进程或新训练队列。

本次通过只覆盖实际审计安装、依赖缓存初始化及Torch导入，不覆盖后续归档导入、模型恢复、梯度、生成、风险或完整评分；后者沿用各自已有证据与运行未知边界，不为这次修订另开影子训练。CUDA隐藏的CPU导入检查也不等于GPU训练准入或新分配峰值认证。

## 当前状态

Windows NUL兼容故障点已有9项针对性CPU结果及本次实际受控Torch导入证据，支线收束。原11月3日／11月6日正式尝试与消费许可不改，不补写为通过。默认关闭v3控制层／连接层、原数值阶段、原评分门和禁用计划保持；无正式新启动或参数更新。未来新固定配对应使用含NUL修订的v3，不能重新调用旧20261106_single_v1激活副本或旧准备器而丢失修订。新单次启动选择与当时资源准入仍需单独成立。
