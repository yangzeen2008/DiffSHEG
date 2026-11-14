# C-010 v115：关闭未测增益探针，核验 GT 与原 jerk 门的兼容性

2026-11-10（本机日期；执行回执 UTC 为 2026-11-09）。承接 [v114](2026-11-09-c010-results-discussion-draft-v114.md)、[I/AT 完整负结果与 v5](2026-11-08-c010-results-discussion-draft-v5.md)。本轮有两个分开的终态：规范 G 状态值响应因依赖隔离失败而关闭，科学假说仍 UNKNOWN；随后独立的既有指标 JSON 复用成功，排除了本面板双臂平均 jerk 要求与 GT 自身活动直接冲突的解释。没有新候选、质量晋级或训练。

## 1. 实际尝试过的规范值响应及关闭范围

先核对原 crossover 源码与 readback manifest：声明保存的十份切点见证只有范数，没有两个切点向量或所需正负响应。此结论限于声明产物，未搜索封存输出。因此冻结新的、标签不入模型的完整因果敏感性诊断，而不是从范数重建方向。

合同为原五源 starts 0/1000/2000/3000/4000 × seeds 1234/4321 全十例，原 R=E9、A=Expose88 update0030。重建各自冷前缀 25 步；同一 E_R 下比较 (e_R,g_R) 与 (e_R,g_A)，共同方向为真实 g_A−g_R 的全 G34×141 RMS 归一化。预定 ε=.005/.01，每中心零、两档正负共五路，全部走同一 R 的 25:50 RK4 后缀。计划 12000 次 joint field，包含前缀 2000、后缀 10000；这只是计划数，**实际 attempted/completed field 均为 0**。

主要读数为原 SO(3) 左臂首 30 帧的对称输出距离 / 2ε；全五组、六支持集保留。两档向量一致性、曲率及物理斜率的预定容差均为 10%，斜率须大于 1e−8；任一线性检查失败便不作局部增益判定。H_UNIFORM_G_CENTER_GAIN 要求全五源的双 seed 均值在两档都呈 g_A 中心响应更大，不按结果改源、方向、扰动、支持或统计。此假说现在 **NOT_MEASURED，既非 true 也非 false**，更没有根因份额或动作收益。

新单元上限 1100 秒，worker/watchdog 1070 秒，独立退出读回保留 30 秒；setup120、取值830、最终审计恢复120。所有接续消费原绝对截止，未重新获得预算：worker 截止 16:32:23.809145Z，含退出读回截止 16:32:53.809145Z。CPU4、RSS16 GiB、CUDA allocated10/reserved11 GiB、命名存储32 GiB、输入40 GiB、输出32 MiB/单件1 MiB，以及启动空闲 RAM16/GPU10/disk48 GiB、运行磁盘底线16 GiB均冻结。准备与传输另记；旧三小时余额没有使用。

固定主机 192.168.50.158 / WIN-V3J7UIJ7742 / Administrator 与原 SSH 指纹校验通过，首次快照没有活跃 DiffSHEG Python。四个独立运行根是同一科学单元的直接入口修复，science() 的无位置信息 AST SHA 全相同；没有改变数值方案。实际结果如下。

| 次数 | 直接停止位置 | worker 秒 | 峰 RSS bytes | launcher / worker 原生退出 |
|---|---|---:|---:|---|
| v1 | NumPy→ctypes 的固定 stdlib 只读根漏列 | 0.593 | 23375872 | 1 / 1 |
| v2 | Torch→platform 的 ver/NUL 路径受隔离拦截 | 1.015 | 23912448 | 1 / 1 |
| v3 | 原 Trainer 导入 matplotlib 尝试外部缓存目录 | 7.703 | 554287104 | 1 / 1 |
| v4 | 原 Trainer→datasets→mmcv→yapf 尝试外部缓存目录 | 7.531 | 554262528 | 1 / 1 |

v2 只补原 stdlib/DLLs 只读根；v3 复用原实际同主机 uname 缓存代码且不替换平台函数，精确 NUL 设备例外不授予子进程；v4 复用原 child_environment 的 TMP/XDG/Torch/Numba/matplotlib/Wandb 与 HF offline 路由。最后一次仍因 yapf 外部 mkdir 被拒绝。**本单元现在关闭，不再逐目录扩白名单、建 cache-ready 版本或重启。** 解除本次入口问题需要一条独立证明完整依赖读写闭合的执行入口；本轮没有将它加入队列，也没有凭技术失败关闭科学假说。

四次都没有构造端点模型、加载权重/动作/GT载荷，没有 field/AD/optimizer/update/质量 producer。v3/v4 已导入 Torch、初始化 CUDA 并创建 RNG 状态张量，不能写成“未初始化 CUDA/零一切数组”；allocator 当前和峰值均 0 也不能作这种证明。两次本次 RNG/flags 恢复均 true，model_states=[]；它们不填原 neural 最终 RNG/flags 的未知。所有 worker 原生退出 1、没有强杀；独立退出与 SHA 读回完成，最终所有本次角色进程均已不在。

主单元从最初启动保守起点连续计至最后退出读回为 777.123324/1100 秒，包含接续间隙，不是四次 worker 秒相加。四次准备/传输回执分别 2.375、2.032、2.062、1.985 秒；未用余额作废，不转下一单元。另有 stdlib 平台元数据 helper 的 wrapper 没有持有退出句柄，native exit 仍为 null/UNKNOWN：有效 JSON、空 stderr 和进程已不在均不回填 0。此前本地输入结构/缩进、控制器转义与 Python3.9 小数时间解析的准备错误、未激活的旧 closure 均保留，不冒充研究观察。原 setup150 方案在激活前改为120，随后划出独立退出30秒；当前证据按实际1070/1100执行，不沿用旧草案。

## 2. 独立完成：GT 自身 jerk 是否满足原平均改善门

不再修依赖后，另立 **30 秒、CPU1、RSS256 MiB、输入JSON2 MiB、输出1 MiB** 的独立复用合同，非1100秒余额。只在同一固定 LAN 执行一次；worker15秒、其余用于独立退出读回。全部十份原 E9/EE 指标 JSON 的源、seed、目标 SHA、逐源数学定义与原消费者 SHA 均认证；同源两 seed 的目标及目标能量相等。source_metadata_sha256 随源不同被逐项保留，不强行抹为相同。

远端原样提取并执行 `utils/c010_arm_screen_gate.py:nested_rms` 的 AST 函数：每源先双 seed 平均能量，再五源等权平均，最后开根。原 `c010_es_control_evaluation.py:_core` 的两 jerk 条件是 baseline>0 且 candidate≤.95×baseline。用已有 target_energy 仅核验这两个原谓词，不造 GT capture、受保护通道等价或全 GT 评分包。

| 原段内角 jerk | E9 prediction RMS | 既有 GT RMS | GT/E9 | GT 满足原 ≥5% 降低要求 |
|---|---:|---:|---:|---|
| left_arm | 317.906627967362 | 221.3347848742212 | 0.6962257638017684 | true |
| right_arm | 555.8025100756773 | 187.09231838021594 | 0.3366165409269953 | true |

单位沿用原 rad/s³：body-log 后未平行搬运的分量差分，不是世界手部或空间旋转 jerk。结果保留全十例旧 prediction/target energy，没有只选均值有利的源。这里约69.6%和33.7%是先池化能量开根后的比值，不是逐例比值平均。

**减少的不确定性：** 在这五源、双 seed、原均方根归约的面板，GT 自身活动满足这两个原 jerk 门。因此不能用“至少降低5%的门天然比真实动作还静止”解释本面板 I/AT 的未通过。不是每源/每seed断言、总体结论，亦不证明完整约束可行、存在可部署方法或当前模型能达到它。GT不是给定语音的唯一合法动作，配对匹配不等于自然度/协调。

该 worker 原生退出0，0.281秒；watchdog0.4073292秒、无强杀；完整研究/退出/读回2.686999999990803秒。实际读取既有JSON452517字节，未导入模型/NumPy/Torch/SciPy，0动作/GT数组、0 AD/更新、0原Q调用、新质量测量0。此为**旧测量标量复用产生的新逻辑兼容性读数**，CPU通路成功没有当动作改善。

## 3. 原证据、全部代价与未知不变

旧 I/AT 各755步、原九项及192分母、v5退化1115/1039/1268、六比较17340 costs/30core、全部 REGRESSION_STOP、H_P_DEFICIT_ONLY=false，以及已测姿态/幅度/表情/world-hand 的收益与退化全部保留。原导数能量归因已做过当前30包/2160单元，证明低jerk并非统一少动；它不是新缺口，不再重复。[既有报告](2026-11-08-c010-i-at-derivative-energy-attribution.md)的近零配对内积也不等于时序主因或因果份额。

自然度 NOT_MEASURED、协调 NOT_ESTABLISHED、原 neural 最终 RNG/flags、IO11/observer、旧 helper/退出/资源缺口及所有 unknown 字符串和计数不清零。本次模型入口失败与实际 gain 未测另加未知，不覆盖历史字段。原全部 STOP/claim/SHA、用户改动、默认推理、权重和 Git 保持；没有提交推送或操作其他服务器。

合计本次研究 Python 入口为四次失败值探针、一次成功 JSON worker；field/端点模型/AD/optimizer/update/新物理producer 均0。远端元数据命令总数没有完备全程计数，保留 NOT_COMPLETELY_COUNTED，不能填0。最终退出观察属于单独管理元数据，不延长已关闭研究预算。本机文本、AST、SHA、合同准备和写回非零，完整本机 wall 未仪表化。

继承1435条旧绑定（1399+36，重复及顺序原样），核验直接父发布元数据/报告和本次新输入；不为写回重新遍历封存科学输出。证据见[终态总入口](../../logs/c010_gain_probe_closed_GT_gate_reuse_JSON_20261110_v1/final_state.json)、[四次最后退出回执](../../logs/c010_cold_G_gain_value_20261109_v4/delivery_complete.json)、[独立GT兼容性原结果](../../logs/c010_gate_GT_jerk_compatibility_20261110_v1/readback/result.json)。

## 唯一下一步

**ONE_CURRENT_GATE_TARGET_FEASIBILITY_SCOPE_REVIEW**：一次现有源码/合法记录审查，核清原完整 native173/segment/world-hand 逐例成本、五核心与受保护通道约束对“目标参照”的含义。先排除已有同范围结论；区分完整 GT 自匹配、只改双臂而保护其他通道、以及可部署条件生成三种对象，不能拿本次两个均值谓词补成完整GT质量通过。只作源码/手工可识别性闭包，不读取动作或封存载荷、不新建模型/GT评分、不给新数值预算，也不重算已完成 I/AT 能量分解。若约束只能给条件性结论就明确其条件与未知，不借此改门、调幅/平滑或重开关闭配方。当前无活跃运行、无准备队列、无新预算。
