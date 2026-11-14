# R-2026-09-27-008：共用音频输入与部署契约实现

关联 E-153 / D-100，承接 [E152底层审计](2026-09-27-training-foundation-audit.md)。状态：**FOUNDATION_CONTRACT_IMPLEMENTED_TESTED，模型质量仍未准入**。用户批准实现后完成代码接入与有界回归；没有启动研究模型训练、真实HuBERT/动作模型推理或服务器任务，没有读取封存数据、重建全缓存或修改现有权重。

## 1. 已改变的实际执行链

```mermaid
flowchart LR
  A[原音频] --> B[共用解码与16k波形]
  B --> C[同起点的34帧短窗]
  C --> D[共用Mel和逐窗HuBERT]
  D --> E[旧配方重采样到34帧]
  E --> F[训练缓存或自定义推理]
  G[权重与统计及身份契约] --> F
  F --> H[完整滚动质量报告]
  H --> I[外部预冻结规则逐项验收]
```

[共享模块](../../utils/audio_conditioning.py)已被[源音频预处理](../../preprocess_beat.py)、[HuBERT缓存构建](../../build_hubert_cache.py)、[BeatDataset](../../datasets/beat.py)和[自定义入口](../../trainers/ddpm_beat_trainer.py)调用，不是旁路演示代码。

- `legacy_windowed`：16k/15FPS/34帧、每窗36266采样；逐短窗归一化和编码，保留旧`align_corners=True`插值以及原Mel数值配方。源音频统一SoundFile浮点解码、双声道取第一通道、重采样后转float32，修正原custom与预处理的声道/转换顺序差异。
- 从源帧计算采样起点，避免累加取整误差。尾窗显式补零，记录真实采样/帧数和补齐量；补齐属于新边界约定，不宣称与完整训练窗或旧整片入口等价。输出只保留真实长度。
- 新custom默认采用该路径，显式`historical_full_clip`保留整片上下文诊断。结果目录包含配方与契约ID，每片保存`.conditioning.json`。完整历史实验仍用其冻结脚本；不把此开关称为所有旧实验的逐值回放。
- `timestamped_fixed_context`尚未实现，调用会拒绝。旧格点偏差没有被偷偷修掉，固定未来上下文/流式延迟也没有获得验证。基础Mel与resize支持旧150帧/长输入，新的custom契约当前限34帧。

## 2. 输入身份与质量准入分别校验

[输入契约](../../utils/deployment_contract.py)绑定检查点实际SHA、动作统计ID、面部mean/std文件与51通道顺序、无额外std下限的面部尺度策略、音频配方及本地HuBERT权重/config/processor身份。说话人允许列表来自该检查点已存的手势/表情两支Adam二阶矩覆盖交集，不能由请求ID反推；该证据仍不等于完整训练片清单。源审计文件改变或缺失也会拒绝。

旧检查点需要显式sidecar，原权重不重写。本轮没有给E9/E140自动补签真实sidecar：历史cache producer缺少完整身份时不能写成已证明。迁移须先复核旧证据再绑定；sidecar中的本地审计绝对路径迁移后需重新绑定。

trainer面部统计改为与dataset相同的`mean_pose_path/facial_rep`来源，新保存检查点记录面部ID，加载时拒绝已声明ID不匹配。新运动缓存manifest记录面部ID；已有声明不符不能被legacy/adopt绕过。旧缓存缺字段保持历史兼容，但明确标记`facial_cache_identity_bound=false`，不重贴标签。逐split记录避免val绑定掩盖train未绑定；历史音频缓存producer也继续标记未认证。

[运行前检查](../../utils/custom_audio_runtime.py)在runner构造模型前校验，custom只读所需统计，不再构造测试数据集。BVH输出须显式`--custom_bvh_template`；未提供时导出数组及表情JSON，避免隐式读取测试动作模板。单帧表情维度错误已修正。

[部署准入模块](../../utils/deployment_admission.py)与[CLI](../../assets/check_deployment_admission.py)要求外部预冻结policy哈希，绑定实际权重、音频、统计、协议、评分代码及覆盖文件；逐片/说话人/种子同时覆盖冷启动和自身历史，对姿态、速度、jerk、幅度、左右手指、表情、多样性各组显式上下界逐项验收。漏项、非有限值、重复case或文件身份不符均拒绝，不使用加权总分掩盖退化。代码不能证明policy是在看结果前创建的，也不能替代评分与数据独立性的科学审查。

通用`mse_best/pck_best/latest`保留原保存职责，新checkpoint统一标记`training_diagnostic / NOT_EVALUATED`。准入CLI仅写独立manifest，不复制/晋升权重，也不授权训练；本轮没有真实候选PASS或新质量阈值。

## 3. 验证与边界

**92项相关回归通过，6.494秒**，日志见[最终回归](../../bvh_output/root_motion_validation/principal_v5_temporalA/foundation_contract_v1/regression_final.log)。包含共享解码/提取、真实缓存wrapper与custom条件一致、真实custom编排配合模拟编码器/采样器、1帧/45帧输出、face缓存正负控制、检查点保存/加载和部署准入CLI。测试使用临时微型模型/数据，部分既有单元测试有合成优化器步骤；现有研究检查点没有更新。

首轮发现1项旧custom测试需显式提供新契约，另3项旧前缀测试fixture缺已有网络要求的模式字段；保留[首轮失败日志](../../bvh_output/root_motion_validation/principal_v5_temporalA/foundation_contract_v1/regression.log)，修正fixture后原断言继续执行，没有删除失败检查或改模型逻辑规避。

仅复核E149已开放的Scott/Lawrence各一个完整窗，共229204个数值元素：[原始报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/foundation_contract_v1/open_window_parity.json)。源波形、已有HuBERT token重采样与归档条件逐值一致；Mel重算相对归档RMS差约`1.97e-6 / 1.37e-6`，最大差`6.10e-5 / 4.58e-5`。同环境合成测试中共享Mel与旧算式逐值相同；不能把这两项结论混写为旧缓存完全逐位兼容。未重跑真实HuBERT，因而不声称已经实测真实编码器跨入口逐位一致。

开放窗报告保留添加共享解码器前的模块SHA；最终代码/测试身份另记[完成记录](../../bvh_output/root_motion_validation/principal_v5_temporalA/foundation_contract_v1/completion.json)。修改前源码保存在该目录`before/`，E152及更早冻结证据未覆盖。不是全仓库测试，也不是完整模型质量验证。

## 4. 使用与下一步

相关回归命令：

```powershell
.venv\Scripts\python.exe -m unittest tests.regression.audio_conditioning_checks tests.regression.deployment_contract_checks tests.regression.deployment_admission_checks tests.regression.custom_audio_runtime_checks tests.regression.continuity_followup_checks tests.regression.training_logic_checks tests.regression.training_admission_checks tests.regression.accumulation_tail_checks -v
```

已有训练配置上的custom调用需增加`--custom_audio_recipe legacy_windowed --deployment_contract <已复核sidecar.json> --custom_speaker_ids <覆盖ID> --custom_hubert_path <已绑定本地snapshot>`。需要BVH再显式提供模板。先导出共享spec的`get_audio_conditioning_spec().to_metadata()`，以`python -m utils.deployment_contract bind --help`显示的参数将旧检查点、确证统计和说话人审计绑定；随后`validate`仅做身份检查。该操作并不说明生成质量通过。

部署质量校验入口为`python assets/check_deployment_admission.py --help`；必须先有真实评分报告和预冻结policy，不能把合成测试fixture当候选报告。

下一步按[稀疏真实终点提案](2026-09-27-sparse-rollout-training-proposal.md)冻结完整RK4/50冷启动与自身历史阶段0协议，核验正式目标、跨窗梯度和实测成本。新时间戳/有限上下文及新缓存仍是另版研究任务。当前不因接口测试通过而开始批量训练。
