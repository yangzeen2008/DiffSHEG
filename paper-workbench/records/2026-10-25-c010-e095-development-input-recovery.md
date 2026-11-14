# C-010：旧E-095开发100窗输入补回

2026-10-25。用户询问如何找回旧开发输入包缺少的HuBERT与语义字段。本轮完成对应原缓存的只读恢复，没有训练、模型/HuBERT网络调用、动作生成或质量评分。输出沿用本任务开始时选定的`logs/c010_e095_input_recovery_20261024`目录名。

**字段没有丢失，是旧`evaluation_data.npz`没有导出。100条对应HuBERT缓存和LMDB记录均存在；本轮已补回，并用全部旧动作与原始音频逐值核对记录对应关系。**

## 找回位置与原读取方法

所有数据属于原E-095已经开放使用的val100：`0..19、1000..1019、2000..2019、3000..3019、4000..4019`。不迭代整个val，不读任何封存候选输出。

- HuBERT：`data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/val/aud_feat_cache/hubert_large_ls960_ft/{index:05d}.npy`。原数据集读取已有特征，将其变为float32，再用`F.interpolate(..., size=34, mode='linear', align_corners=True)`对齐到34帧；本轮直接执行原归档方法，没有重新跑HuBERT或重新切音频。
- 语义：`data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/val/bvh_rot_cache_len34_stride10/data.mdb`。使用5位ASCII key，例如`00000`或`01000`。原9项元组为`pose, axis_angle, audio, Mel, facial, word, emo, sem, vid`；`sem`是第8项，即索引7，原方法转float32，形状34。
- Mel和人物ID也从同一记录原方法返回，分别为`34×128`和1元素int32。它们同样没有出现在旧输入包中，本轮一并补齐。

缓存清单及统计文件SHA与E-095原协议绑定一致，val运动缓存ID与HuBERT的`source_motion_cache_id`均为`95337d7cf22c4b16b4a7c3906ad40658`。四份统计与旧包逐值一致，轴角std沿用原`maximum(std,0.01)`。

## 原包audio口径的必要纠正

上一轮[判别方案](2026-10-24-c010-optimization-objective-discrimination-design.md)把旧包的`audio`称为Mel，这一点不准确：其实际形状为`5×20×36266`，是原始音频波形。`target`为`5×20×34×192`。本轮按这两个真实对象核对LMDB输出，而不是把原始波形当128维条件。

旧方案及机读选择保持原字节；本文作为明确更正。后来使用新生成条件包时，`aud_feat`才是Mel，`pretrain_aud_feat`是插值HuBERT，不能互换或从旧waveform数组直接改名得到。

## 交付及数据隔离

恢复脚本：[recover_c010_e095_development_inputs_v1.py](../../assets/recover_c010_e095_development_inputs_v1.py)。它从E-095的`source_snapshot.zip`提取原`BeatDataset.__getitem__`与`_get_lmdb_env`，先核对原dataset源码SHA，再只编译这两个方法；不导入整个datasets包、不运行其构造器、不触发缓存重建。脚本在新目录独占写入，旧包不覆盖。

| 新产物 | 字段 | 用途 |
|---|---|---|
| [generation_features_v1.npz](../../logs/c010_e095_input_recovery_20261024/generation_features_v1.npz) | indices100、Mel`100×34×128`、HuBERT`100×34×1024`、id`100×1` | 模型可见的条件，不含GT/sem/统计 |
| [loss_labels_v1.npz](../../logs/c010_e095_input_recovery_20261024/loss_labels_v1.npz) | indices100、target`100×34×192`、sem`100×34`、4份统计 | 后续固定损失测量；GT与sem不作为生成条件 |
| [恢复回执](../../logs/c010_e095_input_recovery_20261024/current_handoff_and_result_v1.json) | 原输入绑定、100条记录hash、100份当前HuBERT文件hash、索引顺序及检查结果 | 来源和边界追踪 |

顺序始终按5源链、各20窗展开，`chain_axis=position//20`、`window_axis=position%20`。这不是16个开发seed案例的旧新小头包；本新包专供E-095原100窗的固定风险比较，尚未接上固定风险生产器。

原E-095配置`sem_rep='sem'`、`x0_rec_weight=100`；归档trainer在重建项中按`sem+1`加权，不能用全零sem冒充同一损失。此处恢复的是监督权重，不是新生成输入。

## 已执行的必要核对

100条记录的动作和原始波形均与旧包逐值一致；补回条件的形状、有限值、人物索引范围通过。全部新导出字段另行读回，dtype及数值逐值一致；原包SHA保持`64a5e0cb6fc577cd7d8e606ce5d96713abe62c05b91eb3b3311b230d9a90c335`。

LMDB以`readonly=True,create=False,lock=False,readahead=False`打开；读取原记录hash与原getter各一次，因此实际为100个唯一索引、200次key get，不声称仅100次读取。文件大小/mtime/inode及`last_txnid`前后保持，环境已关闭；未散列整个1.17GB数据库，也不把文件身份检查当作全库字节hash。原100份HuBERT文件前后SHA一致。

恢复作业约3.44秒；无模型、trainer、transformers或datasets包导入，CUDA未初始化，无子进程/网络，原始音频未重新编码，缓存未重建。没有重跑已有抖动、VJP、接口、评分或训练研究。

## 仍然存在的历史来源边界

**旧E-095协议没有保存这100份HuBERT文件及语义记录的逐项历史摘要。** 因此新记录摘要证明的是这次恢复的当前缓存内容，不能倒推成2026年9月旧运行时这些缺失字段的逐字节认证。原manifest绑定、当前规范化统计和旧动作/波形逐值相同共同支持索引与缓存对应，但不是缺失字段从未被改写的密码学证明；Mel和人物ID也受同类历史边界约束。

若后续必须严格证明“旧运行输入逐字节复原”，还需要当时缓存备份或逐记录摘要；不存在时应保留`historical_full_missing_fields_byte_identity_certified=false`，把新测量称为绑定当前缓存的固定风险复测，不能宣称精确重放原历史loss。

目前数据缺项已补齐，**固定风险测量尚未运行**。后续仍需原损失生产器、明确eval与训练随机分支差异、数值比较口径及owner预算；本轮没有开启这一步或新训练队列。旧数据、评分、协议、默认模型和论文原件保持。
