# -*- coding: utf-8 -*-
"""Publish E099 CPU audit and a bounded follow-up design; no model changes."""
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_training_coverage_v1'
RECORD=ROOT/'paper-workbench/records/2026-09-25-v5-brow-training-coverage.md'


def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    s,p,v=[read(n) for n in ('summary.json','protocol.json','verification.json')]
    assert v['status']=='PASS' and read('visual_review.json')['status']=='PASS'
    for rel,expected in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==expected,rel
    assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']
    obs=s['observed_history_residual']['global_normalized']; theory=s['theoretical_iid']
    noise=s['actual_training_noise_samples']; shared=s['same_marginal_std_shared_offset_reference']
    probe=s['target_loss_probe']; ratio=theory['observed_mean_rms_over_iid_mean_std']
    seed_rows=[]
    for n in noise:
        seed_rows.append(f"| {n['seed']} | {n['conditional_rows']} | {n['unconditional_rows']} | {n['frame_rms']:.6f} | {n['window_mean_rms']:.6f} | {100*n['mean_energy_fraction']:.2f}% | {n['lag1_energy_correlation']:.5f} |")
    chain_rows=[]
    for c in s['observed_history_residual']['chains']:
        m=c['normalized']
        chain_rows.append(f"| {c['start']} | {m['window_mean_rms']:.5f} | {m['window_mean_rms']/theory['prefix_mean_std']:.1f} | {100*m['mean_energy_fraction']:.2f}% | {m['lag1_energy_correlation']:.5f} |")
    first_noise=min(n['window_mean_rms'] for n in noise);last_noise=max(n['window_mean_rms'] for n in noise)
    result=f'''
## 结论：扰动尺度不匹配，直接扩扰动会碰到目标设计问题

**本批自身历史眉毛的20帧均值偏移RMS为{obs['window_mean_rms']:.5f}，当前训练扰动的对应理论标准差仅{theory['prefix_mean_std']:.6f}，相差约{ratio:.1f}倍。** 两者均在同一归一化表情空间计算。四种子调用真实扰动函数得到{first_noise:.6f}–{last_noise:.6f}，与理论一致。

更关键的是，当前训练的已知区端点、显式历史条件和时序目标在代数上相符；**但它们都允许“扰动历史→原始GT未来”的人工跳变成为零误差目标。** 在合成样本中，直接跳回的表情速度/加速度/jerk损失均为零，线性渐回的对应加权总损失为{probe['linear_return_expression_loss']['sum']:.8f}。因此，现有代码不是遗漏了这个边界；边界本身可能已经被写进监督目标。

## 分布差别的量化

| 来源 | 每帧残差RMS | 20帧均值RMS | 均值占残差平方能量 | 相邻帧能量相关 | 一阶差分RMS |
|---|---:|---:|---:|---:|---:|
| 当前训练独立噪声（理论） | 0.02000 | 0.004472 | 5.00% | 0 | 0.02828 |
| 同单帧强度共享偏移（合成参照） | 约0.02000 | 约0.02000 | 100% | 1 | 0 |
| E14自身历史眉毛残差 | {obs['frame_rms']:.5f} | {obs['window_mean_rms']:.5f} | {100*obs['mean_energy_fraction']:.2f}% | {obs['lag1_energy_correlation']:.5f} | {obs['first_difference_rms']:.5f} |

这里的“均值占比”指每个20帧窗口均值分量的平方能量占全部前缀残差能量的比例，既不是E-096的链内误差贡献，也不是E-098的81.80%干预收益比。五个系数先在归一化空间等权；物理系数空间的对应均值能量占比为88.58%，因各维尺度不同而不同。

475个窗口×眉毛系数均值中，约93.68%超出当前独立噪声均值的理论±3σ范围；窗口存在重叠、同链相关，不能把这些数字当作独立显著性检验。高斯支持无界，此处说明典型尺度差距，不是“训练绝无可能见到”。

简单按均值RMS匹配，独立噪声标准差将需要约{theory['iid_std_required_to_match_observed_mean_rms_NOT_RECOMMENDATION']:.3f}，其一阶差分RMS约{theory['iid_std_required_to_match_observed_mean_rms_NOT_RECOMMENDATION']*2**.5:.3f}，远高于本批实际残差差分0.284。这个反推只说明**不能把296倍直接当作增噪声建议**。跨帧共享偏移在相同单帧强度下让均值尺度提高约sqrt(20)倍，但其强度与真实范围尚未校准，也没有训练效果证据。

| 种子 | 条件化行 | 无前缀行 | 每帧RMS | 20帧均值RMS | 均值能量占比 | 相邻相关 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(seed_rows)}

共8192个合成输入，其中{sum(n['conditional_rows'] for n in noise)}个条件化行参与统计。没有把20%无前缀行作为零噪声混入均值，从而稀释训练噪声尺度；无前缀样本保持原数据与完整监督。

| 已知链起点 | 前缀均值偏移RMS | 相对训练均值标准差 | 均值能量占比 | 相邻相关 |
|---|---:|---:|---:|---:|
{chr(10).join(chain_rows)}

五条链都呈现明显尺度差距，但这不表示五条链都能仅靠均值修复；E-098中0/2000的均值干预收益仍小。覆盖不足是条件分布的证据，不是唯一抖动根因。

![训练噪声覆盖与合成边界目标](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_training_coverage_v1/coverage_and_boundary.png)

左图为对数纵轴，比较数量级；右图纵轴放大至0.300–0.330，显示人为设置的0.03物理系数偏移，不是模型生成曲线。

## 真实源码的目标契约

当前[`make_training_prefix_condition`](../../utils/prefix_conditioning.py)生成逐元素独立噪声。训练器将其作为`y`传给FM；[`training_losses`](../../models/flow_matching.py)将已知区干净端点替换为扰动后历史，未来仍使用原始GT，然后构造同一端点的直线路径和速度目标。训练器的`real_x0`也绑定到该端点，[表情时序损失](../../trainers/ddpm_beat_trainer.py)基于这个`real_x0`计算目标导数。已知区梯度阻断、前20帧主损失排除、未来14帧及边界导数的掩码均通过实际方法核对。

合成GT眉毛系数恒为0.3，历史变成0.33而未来仍为0.3。硬回接目标的额外物理差分为：

| 阶数 | 第一个/后续受影响自由帧 | 每帧差分增量 | 按15FPS换算 |
|---|---|---|---|
| 速度 | 20 | −0.03 | −0.45/s |
| 加速度 | 20、21 | −0.03、+0.03 | −6.75、+6.75 /s² |
| jerk | 20、21、22 | −0.03、+0.06、−0.03 | −101.25、+202.50、−101.25 /s³ |

这些导数的终点均在监督范围内。因为预测若等于同一跳变目标，预测导数减目标导数为零，主FM预言机损失和三项表情时序损失都为零。在这个零误差解上，增加时序损失权重不会处罚目标自身的跳变。

将同一偏移在14个自由帧线性降至零，物理变化更缓，但仍偏离原GT未来；表情速度/加速度/jerk加权损失分别为0.00585234、0.00586842、0.00351784。首个自由帧五个眉毛系数的物理输出梯度均约+0.288715，梯度下降会把它们推向更低的值，即更接近硬回接目标。已知20帧梯度为零。这里只检查合成输出梯度，没有网络参数梯度或真实训练优化。

因此这不是“几个loss互相使用了不同GT”的实现错误，而是**扩大历史扰动之前必须解决的连续目标设计约束**。当前小噪声造成多大实际生成影响、真实模型会不会学到该极限行为，都不能由合成例子单独确定。

## 修正方案与下一步

本轮否决直接把独立噪声扩大，或仅改成大幅共享偏移后仍硬接原未来的做法。新的候选需要把“历史偏移如何分布”和“未来怎样连续恢复”一起定义；初始范围仅限五维眉毛，眨眼、其余表情、手势继续作为保真约束。

下一项最小工作是**训练数据上的眉毛连续目标可行性检查**：先固定训练窗口及同E14自身历史的采样预算，从训练集估计持续偏移，保留方向、系数范围和片段差异；据此构造数据约束的共享偏移和未来连续回落目标。先离线检查首个自由帧及前三级差分、提交区相对原GT的偏差、幅度和系数范围，并用本轮生产损失契约核对。回落长度和强度不得用这五条已知验证链的结果反向选择。

只有这种目标在离线检查中同时守住连续性与保真，才有理由进行同起点/完整Adam的有界配对短筛，并用真实闭环输出评价；本轮没有候选通过此阶段，也没有启动训练或更改默认。既有E-084固定SO(3)目标回接的负结果仍有效；眉毛标量候选必须单独验证，不能把“曲线看起来平滑”当作准入证据。

## 完成与证据

实际CPU分析{v['cpu_analysis_seconds']:.2f}秒，低于120秒上限。残差平方能量恒等分解、四种子实际噪声与理论、无前缀/未来不变、实际FM端点、实际表情损失、边界差分及输出梯度检查全部通过。68项源码、绑定输入和checkpoint哈希不变；零模型权重加载、零生产采样、零优化器、零参数更新，无失败重试。

图已实际查看，标签、单位、对数轴和合成边界说明清晰；没有进行人脸动画或自然度评价。状态为`COMPLETE_VERIFIED_NOT_PRODUCTION`，表示审计完成。

- [完整统计与合成损失/梯度结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_training_coverage_v1/summary.json)
- [核验回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_training_coverage_v1/verification.json)
- [合成曲线数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_training_coverage_v1/toy_target_curves.npz)
- [图表检查](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_training_coverage_v1/visual_review.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_training_coverage_v1/completion.json)
'''
    current=RECORD.read_text(encoding='utf-8')
    pending='尚未产生覆盖或目标结论。';assert pending in current and '## 结论：' not in current
    intro=f'用户在E-098后要求“好继续推进”，本轮完成E-099。**已知眉毛历史20帧均值偏移约为训练噪声对应尺度的{ratio:.1f}倍；真实损失契约接受硬回接为零误差目标，线性渐回反而受罚。须联合设计扰动与连续目标；68项源码核验、零生产模型调用/更新。**'
    current=current.replace(current.splitlines()[2],intro,1).replace(pending,result.strip())
    RECORD.write_text(current+'\n',encoding='utf-8')
    short=f'**E-099完成：扰动覆盖不足，硬回接目标有风险**。已知眉毛均值偏移为训练对应尺度{ratio:.1f}倍；实际源码合成检查确认跳变目标可获零时序误差，渐回受罚。CPU{v["cpu_analysis_seconds"]:.2f}秒、68项源码核验，零生产推理/训练；下一步先做训练数据上的连续目标可行性检查。'
    for path,link in [(ROOT/'PROGRESS.md','paper-workbench/records/2026-09-25-v5-brow-training-coverage.md'),(ROOT/'paper-workbench/tasks.md','records/2026-09-25-v5-brow-training-coverage.md')]:
        lines=path.read_text(encoding='utf-8').splitlines()
        matches=[i for i,line in enumerate(lines) if line.startswith('> **E-099进行中')];assert len(matches)==1
        lines[matches[0]]='> '+short+f'见[完整结果与方案]({link})。'
        path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=ROOT/'paper-workbench/experiments.md';lines=path.read_text(encoding='utf-8').splitlines()
    i=next(i for i,line in enumerate(lines) if line.startswith('| E-099 |'))
    lines[i]=f'| E-099 | 眉毛训练扰动覆盖与目标审计 | E14已归档95窗；四种子8192合成行；实际FM/表情损失方法 | 均值偏移尺度差{ratio:.1f}倍；硬回接零时序损失、渐回0.01524；CPU核验通过 | [分布、目标、梯度与边界](records/2026-09-25-v5-brow-training-coverage.md) | 已知分布描述/合成目标契约，不证明实际训练结果 | **完成；不直接扩扰动短训** |'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=ROOT/'paper-workbench/tasks.md';current=path.read_text(encoding='utf-8');at=current.index('- [x] E-098完成')
    current=current[:at]+'- [x] E-099完成前缀噪声覆盖和真实损失契约审计：持续偏移尺度差296.4倍，硬回接目标零损失而渐回受罚；CPU检查及图表核验通过，零生产模型调用/更新。[记录](records/2026-09-25-v5-brow-training-coverage.md)。\n'+current[at:]
    path.write_text(current,encoding='utf-8')
    path=ROOT/'paper-workbench/records/README.md';current=path.read_text(encoding='utf-8');at=current.index('| R-2026-09-25-096 |')
    current=current[:at]+'| R-2026-09-25-097 | 2026-09-25 | [眉毛训练扰动覆盖与目标审计](2026-09-25-v5-brow-training-coverage.md) | E-099、E-098、用户继续授权 | 均值尺度差296.4倍；实际目标契约允许硬回接零误差，不能直接扩大扰动；68源码核验，零训练/生产推理 |\n'+current[at:]
    path.write_text(current,encoding='utf-8')
    completion={'status':'COMPLETE_VERIFIED_NOT_PRODUCTION','local_time':time.strftime('%Y-%m-%d %H:%M:%S'),
        'verification':'PASS','chart_review':'PASS','source_count':68,'production_model_calls':0,'parameter_updates':0,
        'weights_loaded':False,'optimizer_constructed':False,'default_changed':False,'cpu_analysis_seconds':v['cpu_analysis_seconds'],
        'summary_sha256':digest(OUT/'summary.json'),'record':str(RECORD),
        'next':'Train-only continuous brow target feasibility; no new training/inference started.'}
    write('completion.json',completion);write('status.json',{'stage':completion['status'],'active_sampling':False,'completion':'completion.json'})
    print(json.dumps(completion,ensure_ascii=False))


if __name__=='__main__':main()
