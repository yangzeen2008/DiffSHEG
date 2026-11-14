# C-010：8前向频率诊断在选择元数据缺项处STOP，独立v2修复已就绪

2026-11-08。承接[两项频域方法筛选](2026-11-08-c010-frequency-method-screen.md)。本轮把合同、入口与必要新连接验证合为一个单元，实际在指定LAN启动一次；**模型恢复前因一个远端未迁移的选择元数据路径缺失而STOP，实际根前向0、VJP0、更新0、采样/质量评分0。**没有取得新的频率回归或动作质量证据。

## 已实际冻结和启动的范围

独立v1 plan固定原E9、原模型源/配置/统计银行，选择既有开放训练bank元数据顺序中前两个不同来源：
- Wayne：1_wayne_0_16_16，cache2120，speaker bank0，noise seed241101。
- Scott：2_scott_0_7_7，cache17007，speaker bank1，noise seed241102。

0/20前缀×t=.25/.75，最大8根前向，原FP32/eval/白源及原fixed_fm_function源码不改。全10个重叠描述组（all-motion、全部手势、躯干、双臂/手指、全部表情/嘴颌/其它）和自由34/14帧DCT-II分解，显式保留4个lookahead。没有AT、优化器、反向、推理采样、dev/封存载荷或权重输出权限。

独立模型诊断上限300秒，沿用RSS16/CUDA allocated10/reserved11GiB和原入场门，标量/绑定代码输出16MiB，所有旧family与新诊断合计32GiB。原3小时正式实验账本不动，余额不授新批次。只新增两个独立入口，Python及新PS语法通过后执行一次，不重跑旧suite/smoke。

## 真实直接原因

[远端STOP](../../logs/c010_e9_field_spectrum_CPU_20261108_v1/remote_STOP.json)为FileNotFoundError。仅存repr遗漏了具体filename，原始字段不补写；后续只读SFTP对所发9输入及当前新源码做逐路径存在/大小检查，**唯一缺项**为：

logs/c010_arm_residual_bounded_screen_20261024/screen_protocol_v1.json，13077字节。

它是本机用于预先选定训练来源的声明元数据，先前最小迁移没有把这个历史路径带到远端。其它声明输入路径/大小在停止后均匹配；这不是重新做全部载荷SHA认证。结合绑定源码的输入校验顺序，失败未到Torch/NumPy、CUDA查询、模型构造或训练数组解码。原E9与70MB bank在前序校验中可能/按此控制流已被不透明字节哈希读取，**不能写成磁盘载荷读取全0**；但没有语义恢复模型或数组。前序全部成功的判断是控制流推导，没有另造全量PASS回执。

原角色281372/create1794081760.1294734实际1.265999999945052秒，native启动器281820/create2026-11-07T20:02:40.1180858Z全作用域1.7548697秒，原生退出1。root_calls_started/completed均0，before/after model SHA及state_restoration均null。CUDA峰值字段0只是未到CUDA的初始化计数，不是GPU资源采样或可用性保证。原最大树RSS43827200字节，未超资源门。

[停止定位与退出证明](../../logs/c010_e9_field_spectrum_CPU_20261108_v1/stop_path_and_exit_diagnosis.json)独立确认两个远端创建身份和controller1280/create1794081747.7368083均退出。只读probe身份以该JSON实际记录为准，原生0；没有研究worker存活或后台重试。旧v1 root、claim、nonce、源码、原日志和STOP保留。

## 确定修复及必要受影响验证

新独立v2不创建或覆盖那个旧远端历史路径。把原13077字节元数据逐字节放入当前新prep的selection_provenance.json，保留旧本机路径/SHA为来源，并把当前文件SHA加入新输入白名单；新角色还实际核对声明中前两个不同来源的clip/cache/speaker与冻结plan一致。这是精确来源的当前路径绑定，不删除来源校验或弱化科学范围。

独立v2同时保留输入失败的active_stage/active_input/filename，便于今后直接定位。原8前向readout的整个AST逐节点不变；NN、原FM纯工厂、噪声/前缀/t、DCT归约和全部资源上限不改。旧v1入口和所有模块不修改。

最少CPU验证已完成：
- 真实新选择元数据块在当前路径执行成功，13077字节及原SHA一致。
- 改错cache index被同一新代码拒绝，篡改字节不能匹配原SHA。
- 新角色/launcher语法与改变后的PS剩余截止解析通过，未重跑旧检查。
这些只验证新路径、来源与截止连接，没有Torch/数组/GPU/科学结果，不当研究里程碑或质量证据。

## 累计预算，不靠换身份清零

300秒诊断预算扣原native全作用域1.7548697秒，不再叠加其内部1.266秒。停止后SFTP/退出元数据复核未单列远端native耗时，保守另扣3.0秒（外层工具墙钟约2.17秒；3秒是预算扣账，不冒充实际计时）。因此v2载入：

- 已扣4.7548697秒；
- 剩余295.2451303秒；
- 旧已开始/完成根调用0，后续仍总上限8，不新增8次额度。

新plan绑定原STOP和native回执的精确远端SHA，并核其0调用与原elapsed；新角色与外层watchdog同时使用已扣后的deadline。旧失败root及bootstrap也纳入后续共享32GiB计数，没有每次另给32GiB。原3小时任务的历史float/STOP/RNG未知保持。

## 唯一后续

下一轮直接执行：

.venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Run-E9-Field-Spectrum-v2.py

只传两个新脚本、当前plan及13KB元数据，沿用远端已安装环境和旧合法输入。新正式root为logs/c010_e9_field_spectrum_real_LAN_20261108_once_v2；本轮尚未创建该root/claim或第二次启动模型。若已有新运行只续接，不重启入口。若v2再真实失败，保留具体日志和计数，再依直接原因处理，不原样重试或放宽限额。

当前准备状态及CPU验证：[v2目录](../../logs/c010_e9_field_spectrum_CPU_20261108_v2/)。这仍是同一完整8前向工作单元的接续，不是新的准备研究计划。模型质量证据增量0，过去neural最终RNG/flags UNKNOWN未被本轮改写。
