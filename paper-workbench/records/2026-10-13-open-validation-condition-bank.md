# 开放验证集CPU条件数据包与真实采样比较设计

日期：2026-10-13；E-259；D-212；R-2026-10-13-101。

开放val CPU条件包完成：四片64窗、16字段写盘逐位回读通过，原cache行与八项统计复核通过；独立SO3公式确认最大来源误差0.00000382°。约16.38MB、8.16秒、进程树约649MiB，所属资源回收；未运行模型评价，默认50/训练NO_GO。

## 对论文实验的推进

延续[E258输入审查](2026-10-13-open-validation-input-alignment.md)，本轮将固定的训练片段之外四条val来源整理成与原E175 bank相同的16字段输入接口，为下一轮“原RK4/50与表情50/姿态25”真实自身历史比较准备了实际数据。现在可以在相同条件与物理GT上比较，仍未生成val预测、计算候选质量或证明泛化收益。

## 固定来源与字段

| 片段 | val窗口索引（含端点） | 可见15 FPS源帧（含端点） | 未来提交帧数 |
|---|---|---|---:|
| 1_wayne_0_89_89 | 123–138 | 100–283 | 180 |
| 2_scott_0_88_88 | 1088–1103 | 100–283 | 180 |
| 3_solomon_0_88_88 | 2052–2067 | 100–283 | 180 |
| 4_lawrence_0_90_90 | 3669–3684 | 100–283 | 180 |


选片和索引完全沿用E258冻结规则：排除既往诊断/封存确认链所在14条整片，每位说话人按来源侧车顺序取第一条剩余合格片。没有根据模型质量换片，未消费封存输出。四个说话人在train中出现；未穷举全项目验证暴露，也未核E9是否曾依据val指标选模。它们是开放开发评价片段，不能叫独立测试或未见说话人。

| 字段 | dtype | shape |
|---|---|---|
| aa_mean | float32 | [141] |
| aa_std | float32 | [141] |
| audio | float32 | [4, 16, 36266] |
| face_mean | float32 | [51] |
| face_std | float32 | [51] |
| hubert | float32 | [4, 16, 34, 1024] |
| mel | float32 | [4, 16, 34, 128] |
| official_aa_mean | float64 | [141] |
| official_aa_std | float64 | [141] |
| official_face_mean | float64 | [51] |
| official_face_std | float64 | [51] |
| raw_gt_axis_angle | float64 | [4, 184, 141] |
| raw_gt_face | float64 | [4, 184, 51] |
| speaker | int32 | [4, 16, 1] |
| target | float32 | [4, 16, 34, 192] |
| target_joined | float32 | [4, 184, 192] |


序列条件包含原cached Mel、原始audio裁剪、原人物ID，以及64份既有HuBERT[113,1024]经原utils.audio_conditioning.resize_hubert_tokens在CPU线性align_corners=True插值至34帧的结果；没有重跑学习音频编码器或更换插值函数。Mel/HuBERT来自独立裁剪，不把重叠区特征不同误判成不连续。

当前train旋转/表情统计和原官方推理统计都保留；八项统计数组与冻结旧train bank逐位相等，没有用val估计新均值/std。axis-angle有效std floor保持0.01，face无新floor/clipping。normalized target及原BVH/表情物理GT是独立字段，只供核验/评分；未来模型首窗应使用零条件，后窗只能用各自生成的20帧历史，GT前缀未获使用。

## 实际数组与来源复核

新文件为[inputs.npz](../../bvh_output/root_motion_validation/open_val_condition_bank_cpu_r2/bank/inputs.npz)，16381142字节，SHA256 122be2fade6fb1123b0eb5cf0d79970f10bf4c01846701cbc59e809b71a5eb1c。16字段全部有限且满足原核心shape/dtype契约，序列/人物/统计顺序一致。保存后逐项回读与内存16字段逐位相等；第二个作者复核进程重新读发布包，对64个当前LMDB payload SHA与E258冻结SHA连接，并逐位比较audio/Mel/speaker/target，核64个已插值HuBERT输出的roundtrip SHA。

60条相邻window的24帧normalized target及原audio overlap逐位保持。GT可见域四片×184=736帧包含4帧lookahead；未来提交域仍为四片×180=720帧。原GT没有回填为生成历史，未把重叠帧当独立样本。

原相对四元数2atan2 SO(3)核验最大来源差3.81683238489e-06°；另用SciPy relative Rotation magnitude对全部34592个关节旋转复算，得到3.81683238489e-06°，两公式差小于1e-10°。37536个表情系数最大差3.47265093348e-08，原音频裁剪差均0。沿用1e-4°/1e-6/1e-7容差，没有为val放宽。

LMDB只读、原五项文件身份与事务号不变，未重算整个数据库SHA。本轮仍只证明所选64行与原始来源数值等价；104条历史旧路径缺失没有重建或改清单，旧producer-time facial统计身份未补造。

## 启动身份问题与保留原件

第一次CPU准备在数据解码之前因直接父PID断言失败；[失败父回执](../../logs/e259_open_val_bank_20261013/actual_parent_outcome_v1.json)和原源码、stderr、监督器回执保留，原目录没有bank产物，资源cleanup=true。一次无模型小进程[启动链观测](../../logs/e259_python_start_chain_observation_v1.json)确认Windows venv Python先启动redirector，再启动实际解释器，实际worker直接父PID因此不是监督器。

修正版在全新输出目录验证redirector exe、PID/出生时间顺序及上一层原监督器PID，仍由冻结原Windows suspended Job监督全部所属进程。没有改原监督器、数据装配、输入索引、资源上限或数值容差。原失败不是GPU/质量失败，成功也不抹去失败记录。

首次作者复核误把进程ledger限制为恰好两项而拒绝；实际监督器记录四个所属进程，全部已回收，原合同允许记录有界后代。保留[原复核源码](../../assets/review_e259_open_val_bank_initial.py)和[说明](../../logs/e259_open_val_bank_r2_20261013/review_attempt1_v1.json)，修正为连接必需redirector/worker身份并核对完整ledger退出；没有重新生成bank或改变资源/科学要求。

## 资源与下一项

修正版实际准备一次，监督器计时8.156秒，进程树观测RSS峰值680873984字节，在60秒/1GiB/32MiB预算内；包含已保留stdout/stderr与终态回执的输出16517009字节。RSS为parent轮询和worker检查点观测，不是OS硬分配限制。receipt returncode0、owned running/zombie/native member均0、cleanup_errors空。stderr只有既有MMCV版本警告，原件保留。CPU作者回读用时0.937秒，不导入Torch、不调用模型。

下一轮设计：冻结同一E9 checkpoint与分支原型，在这份新bank上先生成新原50基线，再候选表情50/姿态25，seed144123、四片batch4×16窗×180提交帧；两个新GPU进程、独立自身历史、每窗配对随机流、缓存建立/统计/释放计入成本，报告采样与parent case QPC区间及180/30/150帧全质量。新val没有E251 replay原件，不能拿旧train输出当新val原50，不能沿用原original_full_chain_bitwise_replayed=true字段；基线实际保存、进程关闭、原件绑定之后才交给候选逐窗表情比对。无GT前缀、后处理、默认切换或按结果换片。

计划预计子模块调用17632（joint计数不重复加总），原600秒parent/240秒worker/270秒watchdog/4GiB树RSS/2GiB CUDA/8MiB输出+1MiB预留，实际执行前须另有新材料/源码/基线交接协议。当前只有设计，GPU_execution_ready=false、runtime_implementation_ready=false，未运行GPU。没有正式非劣门限或CI，四片/一种子只作开发描述，不能自动推广新默认。

默认RK4/50、模型/CUDA调用0、优化器更新0、梯度科学完成0/2、训练NO_GO。作者自检，independent_review=false，正式论文正文未改，1895份旧原件SHA/id5保持。

原件：[CPU准备协议](../../logs/e259_open_val_bank_r2_20261013/protocol_v1.json)、[数据卡](../../bvh_output/root_motion_validation/open_val_condition_bank_cpu_r2/bank/data_card.json)、[所属资源监督回执](../../bvh_output/root_motion_validation/open_val_condition_bank_cpu_r2/supervisor_receipt.json)、[作者发布包复核](../../logs/e259_open_val_bank_r2_20261013/bank_author_review_v1.json)、[下一轮val对照设计](../../logs/e259_open_val_bank_r2_20261013/next_open_val_sampling_design_v1.json)。


工作台update/status/check --strict各一次，退出码0/0/1；27开放/230完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；CLI原件保留。1895份旧原件SHA/id5保持；CIM补充核对原监督器及四个所属进程均已退出。正式正文未改，八份最终文档绑定，作者自检非独立评审。
