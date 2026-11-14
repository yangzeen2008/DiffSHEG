# C-010 两个新动作理解候选：生成覆盖不等于纠错覆盖

2026-11-07。承接[信号资格审查](2026-11-07-c010-correction-signal-eligibility.md)，限定筛查CoordSpeaker与MotionLLaMA／VersatileMotion两项此前名称检索未命中的候选。仅查官方文本和源码，不扩大候选目录，不复跑旧模型。完整联合门及A的收益／退化均保持。

## CoordSpeaker：所查描述入口仍丢失独立手指

所查为[arXiv v1正文](https://arxiv.org/html/2511.22863v1#S3.SS1.SSS1)，不是已验证的本地实现。§3.2.1的生成表示为55关节／659维，但§3.1.1及§6.2描述入口明确转为22关节／263维，再交给冻结MotionGPT；§6.2也承认丢失细粒度手指信息。故不能因生成端含手指，就把该描述端当作完整手指纠正信号。CVPR2026页面本次403，未核验其最终实现或声称各版本一致。

这是输入覆盖结论，不是新质量实验。只改省略的指关节、保持身体／腕部时，标准身体投影不变；固定描述模型随机性仍没有这项差异的信息。该观察不否定身体语义用途，也不证明身体幅度／时序评分有效。**所述caption路径的完整手指纠正角色NO_GO**；没有下载或执行MotionGPT，未新增caption评分。

## MotionLLaMA／VersatileMotion：旧配置确有手部几何，发布条件尚不齐

旧名称官方仓库已迁至[VersatileMotion](https://github.com/ZeyuLing/VersatileMotion)。本轮同时固定main提交`e521f36dd5ad317bd8b47e69878d0eac79915e58`及project_page提交`43ac55eb78860c73c83288aa5d3f1fda99d32074`，避免只看新README就误称旧源码不存在。

当前[README](https://github.com/ZeyuLing/VersatileMotion/blob/e521f36dd5ad317bd8b47e69878d0eac79915e58/README.md#L45)仍列模型实现待发布；main完整树125项，所查模型／配置根未出现，release列表为空。旧分支却有m2t配置：[预处理](https://github.com/ZeyuLing/VersatileMotion/blob/43ac55eb78860c73c83288aa5d3f1fda99d32074/configs/motion_llama/llama3.2_3b_pretrain_t2m_m2t.py#L5)取实际动作，重采样30fps、只留位置；[HoMi配置](https://github.com/ZeyuLing/VersatileMotion/blob/43ac55eb78860c73c83288aa5d3f1fda99d32074/configs/motion_tokenizers/homi_vqvae/homi_gate_encoder_out_gate_64_2048code_1536dim_3depth.py#L85)为156通道，66身体＋90手部。旧配置依赖本地work_dirs的tokenizer和预训练模型；本轮未定位匹配的公开完整权重包，不等于证明全网无权重。tags接口被连接器拒绝，不能记为空列表。

位置表示保留了部分独立手指几何，但不能无损表示所有局部旋转／表情。源码名义下采样为4帧；这不是抖动必然被滤掉的实测结论。可见旧配置也不代表能原样运行：本轮不补路径、改配置、补权重或安装。**状态HOLD／未实测，部分表示覆盖不等于合格纠错老师。** 新数据说明中的SMPLX-55格式也不能代替经过验证的模型输入；缺手／头样本可能用默认零姿态。

## 决定与后续边界

本轮没有新增合格的完整修正信号。两项静态筛查到此收束；不会因为尚无老师就连续增加候选、反复查发布状态，或把caption相似度、重建误差直接当修正方向。重新开启需要具体的新证据：官方匹配权重与实际候选动作／独立手指输入链；然后先判别对抖动、幅度、姿态／时序是否有区分力，再谈纠错。即使区分成功，也须验证方向及完整代价，不能用GT或E9事后标签作部署开关。

当前研究问题仍是A残余退化的可用修正依据，不能据此断言训练已充分、原目标一定错误或FM原理必抖。暂不追加训练，不启动身体辅助支线、新采样、新评分或后台队列。无需人工评分。

官方来源版本、11份文件blob绑定、查询限制及两候选决定见[结构化来源清单](../../assets/c010_full_hand_signal_source_screen_20261107_v1.json)。本轮0模型／更新／生成／新运动测量／质量评分，0权重下载／安装；原checkpoint、数组、评分和默认推理均未改动。
