# 官方DiffSHEG权重恢复与有界FOPPAS推理

记录：R-2026-09-26-038；实验E-147；决策D-094。用户在原方法核对后要求“继续推进”，本轮实际取得官方BEAT权重、隔离原源码/统计，完成本地有界推理及视频。零训练更新、未使用服务器、未读取封存/保留片。现有FM模型和生产入口未改。

**结论：原版完整FOPPAS已经跑通，官方基线的来源和运行链路阻塞已解除。本轮是公开示例音频上的可运行性验证，不是原版优于FM或解决抖动的质量结论。下一项转向已开放诊断片的同物理时间轴配对评价，不先重训1000轮。**

## 来源与检查点身份

- [官方仓库README](https://github.com/JeremyCJM/DiffSHEG)提供[发布包](https://drive.google.com/file/d/1JPoMOcGDrvkFt7QbN6sEyYAPOOWkVN0h/view)。GitHub API本轮核验远端main为`3ebf3058f48cba3da9146afb7623e9ec1ab9e9a5`，与本地固定上游一致。
- 发布ZIP共3,470,073,408字节。HTTP Range只读取BEAT所需前缀1,731,964,037字节及目录，重建BEAT子集ZIP；原压缩载荷、成员目录与CRC保持，未下载SHOW模型。子集容器SHA不是完整发布ZIP的SHA。
- 解出的`fgd_best.tar`为1,871,007,755字节，CRC32=`55a21d16`，SHA256=`eeba2d26656bb615dae64cbe7095da519077dbba0faf3fe3d6749ba3c2e0c281`。直接来自官方链接；作者未另提供签名/校验文件，SHA是本轮记录的本地内容身份。
- 检查点元数据：epoch **999**、total_it **26000**。公开模型实际图155,416,560参数；检查点558个state条目，其中6项是当前构造器不再建立的`encoder_aud.feat_proj.{0,1,3}.{weight,bias}`。其余552项严格加载全部匹配，缺失0。
- 官方`load(strict=False)`会忽略这6项；本轮仅允许这份精确白名单，记录每项形状/哈希后严格加载其余项。公开`UniDiffuser`对`encoder_aud`传`cond_proj=False`，前向传`xf=None`，因此不调用该投影，未删除实际计算路径。安全`weights_only=True`加载成功。
- 单独保存42个上游Python/入口/README文件，逐文件SHA核验；模型、扩散、调度器及窗口/生成方法取自该快照。没有仅通过关闭FM开关冒充原版。

见[准备清单](../../bvh_output/official_diffsheg/baseline_v1/preparation_manifest.json)、[检查点身份](../../bvh_output/official_diffsheg/baseline_v1/checkpoint_identity.json)。源码/原权重位于忽略目录`archives/downloads/official_diffsheg`，没有覆盖既有检查点或缓存。

## 官方统计量确实需要独立保存

从固定上游`assets/data.tar.gz`逐项提取`.npy`并绑定哈希；归档SHA256=`986d74bf14c6804fcdf342074d2b6690ab4fbb5acf4b5e876c3b6303e4a1b437`。

| 统计量 | 与本地旧`beat_4english_15_141/train`的最大绝对差 |
|---|---:|
| axis_angle mean / std | 0 / 0 |
| facial mean / std | 0.156826 / 0.107760 |
| Euler mean / std | 658.315308 / 2251.387938 |

表情/Euler差异不仅是float64/float32。推理使用官方轴角及表情统计，按原自定义音频入口直接反归一化，没有套用当前principal的std下限或换用它的统计。Euler统计列仅作来源审计，本轮轴角输出不使用它。完整数值见[独立核验](../../bvh_output/official_diffsheg/baseline_v1/verification.json)。

## 冻结的运行范围与结果

输入为官方仓库`audios/2_scott_0_3_3.wav`的前94/15秒（约6.267秒），Git blob=`9bfe2a318929949b5ac4c8d88b0863225ed95589`，与上游逐字节一致。仅speaker ID 2，种子1234/5678；每个输入版本额外重放1234。原音频属于公开示例，训练归属不明，本轮不宣称未见数据。

模型/采样取原版BEAT设置：34帧、overlap4、DDIM25、jump_length3、jump_n_sample2、原生末步融合开启、无附加平滑/限速。窗口从0/30/60开始，中间各提交前30帧，最后提交34帧，共94个有序、不重复、不丢失的物理帧。上一窗尾4帧确实作为下一窗条件；该区域之前未提交，融合后允许修订。

| 项目 | 实际结果 |
|---|---|
| 规模 | 2个音频版本 ×（2个种子 + 1次重放）× 3窗 = 18窗 |
| 采样调用数 | 每条序列25/27/27次，合计474次UniDiffuser求值 |
| 同种子重放 | 两个音频版本的窗口、拼接、动作/表情数组均逐值相同 |
| 完整运行耗时 | 42.531秒，含本次加载、特征提取、检查及推理 |
| 每条94帧序列的采样段 | 4.391–4.703秒；不含加载/特征，不作为端到端实时性结论 |
| 模型推理阶段峰值allocated | 639.496 MiB；不含HuBERT提取阶段峰值 |
| 更新与外部资源 | 0训练更新；原权重运行前后SHA相同；服务器未使用 |

注意：重采样窗口调度有39次状态转换，但只有27次神经网络去噪；不能把`tqdm`步数、DDIM网格和NFE混为一谈。本轮前向hook实测NFE。

Windows、Python3.9、PyTorch2.1.0+cu121、librosa0.11.0、RTX4070SUPER；并非README测试过的Ubuntu/PyTorch1.13.1环境。HuBERT使用本地缓存`ece5fabbf034c1073acae96d5401b25be96709d8`，全部文件哈希留档；沿用已审计的旧weight_norm键映射，恢复相同预训练卷积权重，CPU传入processor后再上GPU。快照核心未修改，运行壳绕过训练/数据集初始化以免触及其他数据。

证据：[冻结协议](../../bvh_output/official_diffsheg/baseline_v1/protocol.json)、[运行汇总](../../bvh_output/official_diffsheg/baseline_v1/run_summary.json)、[音频/特征身份](../../bvh_output/official_diffsheg/baseline_v1/feature_identity.json)、[成功日志](../../logs/official_diffsheg_baseline_v1_attempt2.log)。

## 官方自定义音频入口的采样率差异

固定上游`test_custom_aud`调用`librosa.load(aud_path)`，默认重采样至22050；随后将该数组传入名为16k的HuBERT函数，并声明`sampling_rate=16000`。因此保存两个明确分支：

1. **原代码音频配方**：实际22050、HuBERT声明16000；138180样本。
2. **16k输入修正**：实际16000、HuBERT声明16000；100266样本，受读取取整影响短于目标不足一个采样点。

两分支均按原配方生成18k/1200hop的94帧Mel并把HuBERT插值至94帧。改变输入采样率也改变了Mel的重采样路径，所以这是两个音频处理配方的对照，**不是严格只有HuBERT一个数值量变化的消融**。Mel差异RMS约0.00001697，HuBERT差异RMS约0.11563。

同种子两分支的全关节平均旋转差为0.9146°/1.4670°，表情系数差RMS为0.02405/0.02491。这里只说明输入差异会影响输出，**没有配对GT，不能说修正分支更自然、误差更小或消除抖动**。也不将这一自定义入口现象外推为原论文全部训练/评估都有同一错误。

## 独立核验与可视化

[CPU核验脚本](../../assets/verify_official_diffsheg_baseline.py)重新检查六组输出哈希、有限值、逐物理帧所有权、官方反归一化、两次完整重放及未提交重叠的实际修订值，全部通过。此验证没有新增模型调用。

[6.27秒原速骨架对照视频](../../bvh_output/official_diffsheg/baseline_v1/official_demo_comparison.mp4)已导出、完整解码通过，并查看0/30/60帧预览。固定原发布BVH模板的根与下半身；双手另作腕部局部坐标展示；没有面部网格或GT列，不能据此验收唇形。原始192维、反归一化轴角/表情、逐窗输出、条件特征和两份94帧BVH均已保存。可视化转换已验证SO(3)往返误差小于1e-10，无平滑或角度裁剪。

首次尝试因Torch2.1的mmap只接受字符串路径而停止；第二次严格加载发现6个冗余参数而停止，二者均在采样前。保留[首次日志](../../logs/official_diffsheg_baseline_v1.log)、[第二次日志](../../logs/official_diffsheg_baseline_v1_attempt1.log)和对应attempt0/1协议，不把接口/身份预检失败写成模型质量失败。

## 下一步及边界

先在**已开放、来源明确的诊断片**固定相同音频区间/说话人，分别使用官方完整FOPPAS和现有FM自身历史流程；各用其匹配统计和表示，最后在共同物理帧、共同关节、同一GT上比较姿态、速度、jerk、幅度、手指、表情和种子差异。明确完整官方配方与采样率修正配方的标签，原生融合不能被悄悄关掉。先核对说话人映射、源音频和GT转换，再冻结小预算；不使用封存/保留片选版本，不直接进入全量验证或长训。

本轮仅完成来源恢复、运行验证和单公开片输入对照；没有原版vsFM的同口径质量表、FGD结论或泛化结论。近期FM失败判定不变，但原版“是否可运行”已有肯定的实证答案。

复现入口：[准备/下载](../../assets/prepare_official_diffsheg_baseline.py)、[有界推理](../../assets/run_official_diffsheg_baseline.py)、[独立核验/视频](../../assets/verify_official_diffsheg_baseline.py)。已完成推理和视频存在时脚本会拒绝覆盖，另行运行需使用新输出目录及新协议；仅复核现有数组可运行核验脚本的`--skip-render`。
