# -*- coding: utf-8 -*-
"""Publish E103's measured location/shape distinctions without training admission."""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT = BASE / 'brow_jitter_locations_v1'
RECORD = ROOT / 'paper-workbench/records/2026-09-25-v5-brow-jitter-locations.md'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    s, p, v = [read(OUT / n) for n in ('summary.json', 'protocol.json', 'verification.json')]
    assert not RECORD.exists() and not (OUT / 'completion.json').exists()
    assert v['status'] == read(OUT / 'visual_review.json')['status'] == 'PASS'
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT / rel) == expected, rel
    prior = read(BASE / 'audio_brow_baseline_v1/protocol.json')
    cfgpath = BASE / 'late_lr_pair_v1/config.json'
    assert digest(cfgpath) == prior['input_hashes'][cfgpath.relative_to(ROOT).as_posix()]
    cfg = read(cfgpath)
    assert [cfg['expression_' + n + '_loss_weight'] for n in ('vel', 'acc', 'jerk')] == [1000., 500., 100.]
    totals = []
    for name, title in [('velocity', '速度'), ('acceleration', '加速度'), ('jerk', 'jerk')]:
        d = s['primary'][name]
        totals.append(f"| {title} | {d['entry']['pred_gt_ratio']:.3f} | {d['interior']['pred_gt_ratio']:.3f} | {d['all']['pred_gt_ratio']:.3f} | {d['pred_entry_energy_share']*100:.2f}% | {d['gt_entry_energy_share']*100:.2f}% |")
    chain_rows, initial_rows = [], []
    for c in s['chains']:
        j, f = c['derivatives']['jerk'], c['fidelity']
        chain_rows.append(f"| {c['start']} | {j['entry']['pred_gt_ratio']:.3f} | {j['interior']['pred_gt_ratio']:.3f} | {j['pred_entry_energy_share']*100:.2f}% / {j['gt_entry_energy_share']*100:.2f}% | {f['within_window_amplitude_ratio']:.3f} | {f['chain_amplitude_ratio']:.3f} | {f['commit_rmse']:.4f} |")
        j = c['initial']['jerk']['interior']
        initial_rows.append(f"| {c['start']} | {j['pred_rms_per_frame']:.5f} | {j['gt_rms_per_frame']:.5f} | {j['pred_gt_ratio']:.3f} |")
    coefficient_rows = []
    for name, group in s['by_coefficient'].items():
        j = group['jerk']
        coefficient_rows.append(f"| {name} | {j['entry']['pred_gt_ratio']:.3f} | {j['interior']['pred_gt_ratio']:.3f} | {j['all']['pred_rms_per_frame']:.5f} | {j['all']['gt_rms_per_frame']:.5f} |")
    peaks = []
    for row in s['top10_predicted_jerk']:
        label = '接缝' if row['region'] == 'entry' else '段内'
        peaks.append(f"| {row['chain_start']} | {row['window_offset']} | {row['local_endpoint']} | {row['chain_frame']} | {label} | {row['pred_jerk_endpoint_rms']:.5f} | {row['gt_jerk_endpoint_rms']:.5f} |")
    j, f = s['primary']['jerk'], s['primary_fidelity']
    text = f'''# R-2026-09-25-101：真实眉毛输出的接缝与段内抖动位置

用户继续推进E-102记录的下一项，本轮完成E-103。**真实生成眉毛的接缝jerk为同帧GT的{j['entry']['pred_gt_ratio']:.3f}倍，段内为{j['interior']['pred_gt_ratio']:.3f}倍；3/4链段内偏高，且前10个最大生成jerk终点中6个在段内。与此同时，窗内变化幅度只有GT的{f['within_window_amplitude_ratio']*100:.2f}%。** 因而不能仅用接缝、均值偏差或“幅度太大”统一解释当前结果。本轮是位置诊断，没有实施干预、降低抖动或证明任何因果机制。

## 数据与时间轴核对

只使用E-100归档的四段train真实原始输出，起点6100/14100/22100/35100，同一低LR E14检查点、RK4/50、15FPS、20历史+10提交+4前视。没有使用E-100合成连续目标或E-102线性预测器输出，没有平滑、系数裁剪、去均值后求差分或频带滤波。

每窗只统计提交区20–29帧的终点。窗口偏移1–19为主分析，共76窗/760个唯一终点：20–22帧的228个终点为接缝区，23–29帧的532个终点为段内区；每个终点有5维系数。三阶差分在前三个终点会跨越已知/生成边界，第四个终点起完全落在新生成帧内。速度和加速度主表沿用同一个3/7位置划分，同时原JSON另存它们严格跨界的前1/2个终点结果。

另将每链的首窗前20帧与20×10提交帧拼成220帧连续序列，统一求一至三阶差分，再按终点索引取回各窗口。生成与GT各12000个导数值均与窗口内算法**逐值相同**，没有前缀/前视重复计数。四个无历史首窗单列；首窗20帧处只是统计分界，不是滚动接缝。

指标用物理眉毛系数的逐帧后向差分RMS，速度/加速度/jerk分别为系数/帧、系数/帧²、系数/帧³。JSON也保存乘以15、15²、15³后的每秒单位。倍率为总平方均值开根号后之比，不平均逐帧比值；分母为相同片段、相同终点的GT。导数偏高是数值现象，不直接等于感知抖动，GT本身也包含真实快速变化。

## 接缝更集中，但不是唯一位置

| 指标 | 接缝/GT | 段内/GT | 全部/GT | 生成平方能量落在接缝的比例 | GT对应比例 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(totals)}

接缝占30%的终点，却占生成jerk平方能量的36.33%，GT对应26.36%，说明存在接缝位置的额外集中。但段内仍占生成能量63.67%，且同位置jerk为1.277×GT；不能把36.33%或63.67%称为原因解释率。即便把生成和GT相减后再计算导数误差，误差平方能量也只有33.08%落在接缝、66.92%落在段内。

76个窗口中，59个接缝区、49个段内区的jerk平方均值高于其同窗GT。这里没有设显著性检验或“通过/失败”的新阈值；相邻窗共享历史，不当作76个独立样本。直接编辑接缝三个帧还会影响其后三个终点的三阶差分，因此3/7位置占比不是接缝修复的收益上限；本例在27–29帧也有尖峰，不能仅凭接缝指标判断它们已解决。历史条件还可能间接影响后续生成，本轮没有排除这种作用，也没有证明某种接缝训练干预必定无效。

![导数倍率与窗口位置](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_jitter_locations_v1/jitter_locations.png)

## 不同链与不同眉毛维度必须分开

| 起点 | 接缝jerk/GT | 段内jerk/GT | 接缝能量占比：生成/GT | 窗内幅度/GT | 全链幅度/GT | 提交眉毛RMSE |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(chain_rows)}

22100最像局部接缝集中：接缝2.082×GT，段内仅0.804×GT，窗内幅度只有48.29%。6100与14100的接缝/段内倍率则几乎相同；14100两处均约1.67×GT。不能把22100的局部现象作为所有片段的统一解释。

| 系数 | 接缝jerk/GT | 段内jerk/GT | 全部生成jerk RMS | 全部GT jerk RMS |
|---|---:|---:|---:|---:|
{chr(10).join(coefficient_rows)}

段内偏高主要集中在眉心上抬和左右外眉上抬三维；左右压眉的段内jerk反而只有GT的约0.80倍。该差异不自动构成训练权重选择依据，但它反对把全部眉毛维度视作同一种过强运动而统一压幅。

合并四链，全链幅度为GT的95.12%，看起来接近；窗内幅度却只有73.45%，而jerk为1.374×GT。较大的慢变化或跨窗水平变化可能掩盖局部变化不足，故“总体幅度接近”不能代替局部幅度检查。生成/GT提交RMSE为0.2108，其中每窗均值误差RMS为0.1995、去均值残差RMS为0.0680；均值保真和高阶突变需分别验收。恒定偏移不改变导数，本轮也用解析检查验证了这一点。

## 首窗与极值

首窗没有历史条件，其后7个提交终点的数据如下。6100与14100首窗段内jerk已约3×GT，另两条低于GT；汇总为1.293×GT。这只说明某些段内偏高在无历史条件下也可出现，不证明后续窗口与历史无关。每条这里只有7个终点，必须连同绝对量一起读，不能凭倍率作普遍断言。

| 起点 | 首窗段内生成jerk RMS | 对应GT RMS | 倍率 |
|---|---:|---:|---:|
{chr(10).join(initial_rows)}

以下为事先规定规则下，按生成五维jerk终点RMS排列的前10项。它们是同一已知数据的描述性极值，不用来挑选新训练样本或改变评价范围。

| 起点 | 窗口偏移 | 窗内终点 | 链内帧号 | 位置 | 生成RMS | 同帧GT RMS |
|---|---:|---:|---:|---|---:|---:|
{chr(10).join(peaks)}

![真实曲线与五维jerk](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_jitter_locations_v1/brow_waveforms.png)

左图固定展示`browInnerUp`，没有按结果挑一个最坏维度；右图为全部五维的终点jerk RMS。细竖线标记真实滚动接缝。图表检查不等于人脸动画、自然度、表情语义或音唇同步审查。

## 修复判断与下一步

本轮把此前的两个问题分开：E-100/102讨论的均值目标与基线预测并未解决抖动；真实输出中既有接缝集中，也有段内尖峰，且伴随局部幅度不足。现阶段不继续统一加强平滑、压低全部表情幅度或把所有异常归因于首窗均值。

源码已确认当前不是缺少表情时序损失：[实际训练器](../../trainers/ddpm_beat_trainer.py#L870)把速度/加速度/jerk项加入`final_loss`；绑定配置权重分别为1000/500/100。[误差函数](../../utils/temporal_training.py#L44)按真实表情标准差恢复物理差分误差，再在51维上取均值。仅凭大权重或维数平均，都不能证明抬眉三维得到了足够或正确的学习信号。

下一项先做**实际表情损失的分组与输出梯度审计**：固定这批数据和真实训练方法，拆出抬眉三维、压眉两维和其余46维，区分接缝/段内及提交/前视支持，核对相对于GT的梯度方向与有效幅度；不修改权重、不优化参数。输出端梯度不能冒充网络参数梯度或训练效果，如需主模型前向/参数梯度，另行冻结小预算。只有发现明确失配并提出不同于已失败全局加权方案的单一机制后，才讨论局部训练候选。

该审计尚未执行。本轮没有新模型调用、模型加载、训练更新、默认修改或新GPU工作，未读取预留确认链。四条训练链、一条种子轨迹不足以证明普遍机制或Flow Matching原理有问题。

## 核验与产物

四项解析检查通过：线性运动不产生假接缝jerk；边界阶跃的三阶差分支持与能量正确；段内阶跃不污染接缝统计；常量偏移不改变导数。80窗有限、76份历史逐值复制，GT重叠精确；生成与GT各12000个导数值的两种计算路径逐值相同；74项源码与输入身份核验通过。CPU分析{v['cpu_seconds']:.3f}秒，两张图已实际查看。数值核验通过不表示运动质量已过线。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_jitter_locations_v1/protocol.json)
- [全部指标、逐系数与逐窗结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_jitter_locations_v1/summary.json)
- [导数与连续时间轴数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_jitter_locations_v1/derivatives.npz)
- [数值核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_jitter_locations_v1/verification.json) / [图表核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_jitter_locations_v1/visual_review.json)
- [分析源码](../../assets/analyze_v5_brow_jitter_locations.py) / [本轮脚本快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_jitter_locations_v1/analysis_source.zip)
- [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_jitter_locations_v1/completion.json)
'''
    RECORD.write_text(text, encoding='utf-8')
    short = '**E-103完成：眉毛突变同时存在于接缝和段内**。接缝/段内jerk为1.613/1.277×GT，窗内幅度73.45%；抬眉三维偏高、压眉段内偏低。80窗复用、74源码及连续时间轴复算通过，零新推理/训练。下一项核对分组表情损失与输出梯度，尚未执行。'
    for path, link in [(ROOT/'PROGRESS.md', 'paper-workbench/records/2026-09-25-v5-brow-jitter-locations.md'), (ROOT/'paper-workbench/tasks.md', 'records/2026-09-25-v5-brow-jitter-locations.md')]:
        old = path.read_text(encoding='utf-8'); assert '> **E-103' not in old
        i = old.index('> **E-102完成')
        path.write_text(old[:i] + '> ' + short + f'见[位置、幅度和下一步]({link})。\n\n' + old[i:], encoding='utf-8')
    path=ROOT/'paper-workbench/tasks.md'; old=path.read_text(encoding='utf-8'); i=old.index('## 已完成')+len('## 已完成')
    path.write_text(old[:i]+'\n\n- [x] E-103完成真实眉毛接缝/段内导数定位：760唯一终点、首窗单列、两条计算路径逐值相同；区分抬眉与压眉及局部幅度不足，零新推理/更新。[记录](records/2026-09-25-v5-brow-jitter-locations.md)。'+old[i:],encoding='utf-8')
    path=ROOT/'paper-workbench/experiments.md'; old=path.read_text(encoding='utf-8'); i=old.index('| E-102 |')
    row='| E-103 | 真实眉毛接缝/段内抖动位置 | E100四条train链80窗；76有历史窗760唯一终点；首窗另列 | 接缝/段内jerk1.613/1.277×GT，窗内幅度73.45%；抬眉三维偏高，压眉段内偏低 | [连续时间轴、逐窗指标与图](records/2026-09-25-v5-brow-jitter-locations.md) | 位置描述，非因果归因、感知认证或修复效果 | **完成；零新推理/更新** |\n'
    path.write_text(old[:i]+row+old[i:],encoding='utf-8')
    path=ROOT/'paper-workbench/records/README.md'; old=path.read_text(encoding='utf-8'); i=old.index('| R-2026-09-25-100 |')
    row='| R-2026-09-25-101 | 2026-09-25 | [真实眉毛接缝与段内抖动位置](2026-09-25-v5-brow-jitter-locations.md) | E-103、E-102、继续授权 | 接缝/段内jerk1.613/1.277×GT，局部幅度73.45%；74源码与时间轴核验，零新推理/更新 |\n'
    path.write_text(old[:i]+row+old[i:],encoding='utf-8')
    completion={'status':'COMPLETE_VERIFIED_DESCRIPTIVE','time':time.strftime('%Y-%m-%d %H:%M:%S'),
                'source_count':74,'reused_windows':80,'primary_unique_endpoints':760,'new_network_calls':0,'parameter_updates':0,
                'default_changed':False,'visual_review':'PASS','training_admitted':False,
                'summary_sha256':digest(OUT/'summary.json'),'derivatives_sha256':digest(OUT/'derivatives.npz'),
                'record_sha256':digest(RECORD),'record':str(RECORD)}
    write('completion.json',completion);write('status.json',{'stage':completion['status'],'new_network_calls':0,'parameter_updates':0,'completion':'completion.json'})
    print(json.dumps(completion,ensure_ascii=False))


if __name__=='__main__':
    main()
