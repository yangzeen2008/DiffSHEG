# -*- coding: utf-8 -*-
"""Publish the bounded common-path audit, including its unverified boundaries."""
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_common_generation_contract_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-common-generation-contract.md'


def bind(p):
    f=ROOT/p
    return dict(path=p,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())


def main():
    r=json.loads((OUT/'result_v1.json').read_text('utf8'))
    assert r['status']=='COMMON_CONTRACT_CHECKS_PASS_QUALITY_REMAINS_UNRESOLVED'
    for b in r['input_bindings']:assert bind(b['path'])==b
    text='''# C-010：共同生成链路与已有基线配置检查

**六份真实捕获的拼接、前缀和帧次序检查通过；冻结源码中的FM方向与终态导出约定一致。本轮没有发现这几项存在需要修改的代码缺陷，抖动问题仍未解决。不能把这次CPU检查写成真实ODE重演通过或生成质量合格。**

## 当前检查到的事实

| 项目 | 实际证据 | 结论边界 |
| --- | --- | --- |
| FM时间/符号 | 原执行方案SHA绑定源码的AST：x_t=(1-t)x_data+t*x_noise，target=x_noise-x_data；采样t从1降至0，dt为负 | 训练与积分符号一致；没有重跑真实向量场 |
| 导出对象 | sample_with_inpaint最终return img；原GPU执行器导出output['committed'] | 源码导出的是积分样本，不是直接把速度场当姿态；未保存逐子步状态 |
| 提交帧 | 六捕获全部8源，committed逐元素等于window0[0:30]＋window1/2/3[20:30] | 共48段、每段60帧，原顺序完全保持，无前视帧混入 |
| 历史前缀 | 24组窗口数组/192个源窗口；首窗前缀空，后续前20帧精确来自上窗[10:30] | 144个后续源窗口的前缀、mask与已知输出完全一致 |
| 反归一化/旋转接线 | mean＋max(std,0.01)×归一化轴角，141姿态/51表情；已有48段重建与显示四元数最大差约1.44e-15 | 当前姿态未做脸部裁剪，显示前旋转接线一致；不证明动作自然 |
| 运行记录 | 每捕获4窗×RK4/50，记录800次真实前向；无后处理配置 | 运行记录一致，不替代子步数值精度验证 |

源码的方向检查匹配可执行AST，不引用注释作为证明；上述源码当前SHA与E580实际启动方案冻结SHA一致。窗口与前缀检查直接读取六份已保存NPZ，未用模拟模型或回调代替真实模块。所有绑定输入结束复核保持。

## 旧基线能够提供什么

固定检查两个已有参照：E9的`beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar`与v5-A的`beat_FM_aa_principal_v5_temporalA_local_pilot_v1/model/ckpt_e004.tar`。

两者的局部配置与当前短筛在15项预选字段上均一致，包括轴角约定/统计量ID、15fps、34窗长、141/192维度、前缀/4帧前视、网络层数/宽度等；两个权重文件均存在，当前只记录大小与文件身份，没有加载权重或重新哈希约1.88GB文件。

这仅说明它们是值得继续核验的候选参照。尚未通过当前网络严格张量加载、旧训练源码与当前条件公式行为等价、同源同种子配对生成，也未建立当前人物显示的自然动作质量。v5-A此前五轮/100窗报告本就保留幅度过冲、Solomon段内抖动和嘴部误差等问题，不能把它称为已通过质量门槛的成熟基线。[既有v5-A记录](2026-09-24-local-v5-pilot-validation.md)。

当前三配方48条素材来自共同随机初态各240步的固定预算短筛，尚未测量收敛。共同的帧/导出约定没有出现本轮可定位错误，并不能反向证明“只要加训就能解决”；E580/E583仍为PILOT_NOT_PROMISING。

## 下一项

只做CPU旧基线可见输出库存：从已公开开发记录的E9/v5-A材料元数据出发，核对与当前八源的源片/物理帧交集、表示/统计量、生成种子、采样与前缀约定，判断哪些已有输出能形成基础动作质量对照，列出缺口后选择一个具体对照。只读取已经暴露开发材料的元数据，不消费sealed/holdout候选输出，不加载模型或权重、不新增生成、GPU、训练、人评或人物渲染。

- [完整CPU检查与基线配置字段](../../logs/c010_common_generation_contract_20261021/result_v1.json)
- [执行源码](../../assets/audit_c010_common_generation_contract_v1.py)

本轮未改生成/训练生产代码、默认推理和论文正文。动作质量问题仍开放；没有为了让视频看起来顺滑而更改原动作或速度。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010共同生成链路核验**：六捕获/48段的提交帧、144个后续源窗前缀和mask逐元素一致；冻结源码的FM符号/终态导出一致。没有发现本轮可修代码缺陷，动作质量仍未解决；E9/v5-A仅配置候选，下一只CPU盘点已公开旧输出的同源可比性。见[检查与边界]({link})。'
    old='- 当前唯一下一项为CPU核对共同生成链路及已有基线可比性：随机初态/学习预算、FM积分方向和终点导出、反归一化与提交帧序；不加载网络、不生成新输出、不读holdout、不扩人物渲染、招募或训练。'
    new='- [x] `P1` 六捕获/48段提交帧和144后续源窗前缀逐元素核验；冻结FM符号/终态导出一致，E9/v5-A仅通过15字段配置对比；动作质量未修复。[检查与边界](records/2026-10-21-c010-common-generation-contract.md)。\n- 当前唯一下一项为CPU盘点已公开开发记录的旧E9/v5-A输出元数据：与当前八源的物理帧交集、统计量/表示、种子和采样/前缀可比性，选择一个具体基础动作质量对照；不读取sealed/holdout候选输出、不加载模型/权重、不新增生成、GPU、训练或人物渲染。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;raw=p.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1;raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(raw)
    with (OUT/'current_handoff_and_result_v1.json').open('x',encoding='utf8') as f:
        json.dump(dict(status='COMMON_PATH_NO_DEFECT_FOUND_IN_CHECKED_ITEMS_QUALITY_OPEN',
            result_binding=bind(NS+'/result_v1.json'),record_binding=bind(RECORD),publisher_binding=bind('assets/publish_c010_common_generation_contract_v1.py'),
            captured_sequences_checked=48,subsequent_source_window_prefixes_checked=144,baseline_configuration_candidates=2,
            model_loads=0,weights_loaded=0,new_model_calls=0,new_updates=0,render_calls=0,human_study_ready=False,quality_fixed=False,
            next_task='CPU inventory of previously exposed E9/v5-A output metadata and same-source comparability, no outputs from sealed/holdout.'),f,ensure_ascii=False,indent=2)
    print('PUBLISHED COMMON_PATH_NO_DEFECT_FOUND_IN_CHECKED_ITEMS_QUALITY_OPEN')


if __name__=='__main__':main()
