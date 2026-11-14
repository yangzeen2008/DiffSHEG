# C-010 新单次尝试：资源准入通过，Windows NUL导入STOP；独立修订保持关闭

2026-11-06。用户直接回复“继续推进”，回答的是明确的“现在是否开始这一次九项／四项配对训练，两组各755次更新、总120分钟、异常即停且不自动重试”问题。该回复仅授权本次新命名尝试，不声称用户逐字说了“开始”，不使用11月3日已消费许可。

## 新尝试与实际结果

新增20261106_single_v1的控制层、连接层、外部supervisor及独立许可／计划；旧11月3日尝试、claim、许可和默认关闭v2全部保留，源码／元数据摘要未变。三份新源码只替换命名标识、模块引用和输出根，逆替换后的AST与原版一致，数值过程、门槛、预算和评价不改。

[实际supervisor回执](../../logs/c010_auxiliary_pair_launch_20261106_single_v1/supervisor_result_v1.json)：仅启动1次owner；约3.250秒即STOP，owner返回码1，清理错误为空，外层记录的8个PID/create-time身份均退出，并已只读复核。owner内研究worker启动1次；owner约2.843秒、记录的3个所属身份均退出。原资源准入顺序已越过RAM、磁盘和GPU门，才创建新研究根并启动worker。本轮资源阻塞已不再是此前的主存／显存准入不足；启动前精确余量未落盘，不补造数字。

停止后owner保存的GPU背景快照为total12282、used1376、free10622 MiB；这是清理后包含其它应用的瞬时占用，不能倒写为启动值或allocator峰值。实际worker没有产生数值资源观察，allocator峰值为null／NOT_OBSERVED，未冒充0。

实际研究载荷读取、模型构造／前向／loss、反向／VJP、更新、采样、风险和质量评分均0；PyTorch导入未完成，没有新checkpoint或科学结果。新研究根、失败日志、STOP和claim保留；[消费记录](../../logs/c010_auxiliary_pair_launch_20261106_single_v1/activation_consumption_v1.json)标记本次结束，不自动重试／恢复／扩步。

## 直接故障链

[worker原始日志](../../logs/c010_auxiliary_pair_real_20261106_single_v1/worker_output_v1.txt)显示：

`import torch -> _load_global_deps -> platform.system -> uname -> win32_ver -> _syscmd_ver -> subprocess._get_devnull -> os.open(os.devnull, os.O_RDWR)`。

Python3.9的这次Windows版本查询使用`nul`设备处理子进程标准流。既有OwnedTrainingIO审计先调用OwnedDependencyIO._path，后者对所有输入直接Path.resolve；Windows对`nul`解析产生WinError87，审计将其转换为拒绝。失败发生在任何模型构造之前，与FM数值或损失组合无关。

## 独立、默认关闭的最小修订

新增[空设备适配](../../assets/c010_windows_null_device_v1.py)、控制层v3与连接层v3，旧版本和本次失败激活副本不改。修订仅在Windows、open事件、原始路径精确等于os.devnull（大小写无关）时，先处理该设备；仅允许mode=None的O_RDWR及binary／noinherit标志，不允许create／truncate／append或设备别名。其它open、目录、重命名、载荷、网络与权限规则仍走原审计。空设备不是目录外普通文件的写入许可，不通过扩大目录白名单或预先导入Torch规避边界。

控制层只新增此mixin及版本导入；连接层只更新控制模块引用。三源码编译，逆变换比较确认原控制和数值源码保持；[静态回读](../../logs/c010_windows_null_device_CPU_20261106/static_readback_v1.json)保留来源。独立v3计划execution／training／ready／stage bridge均false，owner预算／输出／许可／launcher为空，未生成新启动命令。

一次[针对性CPU验证](../../assets/verify_c010_windows_null_device_v1.py)使用实际RuntimeIO审计方法注册Python audit hook，无研究actor或IO安装、Torch／NumPy／模型导入：真实os.open(os.devnull,O_RDWR)成功，实际审计flags=130；目录外普通文件写入、目录创建、未选npy读取、封存路径、空设备create、空设备append、设备别名和网络8项反例均被拒绝，未创建反例文件／目录。[9项结果](../../logs/c010_windows_null_device_CPU_20261106/cpu_fixture_result_v1.json)保存实际输出。此处网络反例调用审计入口，没有真实联网；完整IO安装、PyTorch导入和训练流程没有重跑，不能把9项通过当成全流程认证。

## 当前后续状态

本次已获准的单次尝试结束，0更新，结果不是A/B胜负或训练充分性证据。兼容故障点已做源码修复及直接设备验证，完整导入仍未知；新v3默认关闭，无训练队列，不自动重新激活旧许可或重测旧恢复／接口套件。未来若新获准一次固定配对，应另建独立许可和输出，在同原预算内记录实际导入／数值／评分结果，异常仍STOP。
