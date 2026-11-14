# -*- coding: utf-8 -*-
"""Publish the verified E097 result without changing its frozen run artifacts."""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/face_history_intervention_v1'
RECORD = ROOT / 'paper-workbench/records/2026-09-25-v5-facial-history-intervention.md'
LABELS = ('baseline', 'brow_gt', 'blink_gt', 'both_gt')


def read(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    s, p, v, report = [read(n) for n in ('summary.json', 'protocol.json', 'verification.json', 'report.json')]
    assert v['status'] == 'PASS' and read('baseline_replay.json')['status'] == 'PASS_EXACT'
    assert read('visual_review.json')['status'] == 'PASS'
    raw_report_hash = digest(OUT / 'report.json')
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT / rel) == expected, rel
    assert digest(p['checkpoint']['path']) == p['checkpoint']['sha256']
    for label in LABELS:
        assert digest(OUT / (label + '.npy')) == report['conditions'][label]['output_sha256']
    c = {label: s['conditions'][label]['global'] for label in LABELS}
    specs = [
        ('全脸51维RMSE', lambda x: x['face']['rmse'], '.5f'),
        ('眉毛5维RMSE', lambda x: x['groups']['brow']['rmse'], '.5f'),
        ('眨眼2维RMSE', lambda x: x['groups']['blink']['rmse'], '.5f'),
        ('其余44维RMSE', lambda x: x['groups']['other44']['rmse'], '.5f'),
        ('手臂姿态RMS（度）', lambda x: x['gesture']['arm_pose_rms_deg'], '.3f'),
        ('手指姿态RMS（度）', lambda x: x['gesture']['finger_pose_rms_deg'], '.3f'),
        ('窗内手臂jerk/GT', lambda x: x['gesture']['arm_jerk_ratio'], '.4f'),
        ('窗内手指jerk/GT', lambda x: x['gesture']['finger_jerk_ratio'], '.4f'),
        ('窗内手臂速度/GT', lambda x: x['gesture']['arm_speed_ratio'], '.4f'),
        ('窗内手臂幅度/GT', lambda x: x['gesture']['arm_excursion_ratio'], '.4f'),
        ('各自前缀→未来的手臂边界jerk/GT', lambda x: x['gesture']['boundary_arm_jerk_ratio'], '.4f'),
    ]
    rows = ['| ' + name + ' | ' + ' | '.join(format(get(c[k]), fmt) for k in LABELS) + ' |' for name, get, fmt in specs]
    decomposition = []
    for group, title in (('face', '全脸'), ('brow', '眉毛'), ('blink', '眨眼')):
        for metric, mt in (('mean_bias_mse', '均值偏差MSE×1000'), ('amplitude_mismatch_mse', '幅度不匹配MSE×1000'), ('temporal_mismatch_mse', '剩余时变MSE×1000'), ('within_chain_std_ratio', '变化标准差/GT')):
            values = [(c[k]['face'] if group == 'face' else c[k]['groups'][group])[metric] for k in LABELS]
            scale = 1 if metric == 'within_chain_std_ratio' else 1000
            decomposition.append('| ' + title + mt + ' | ' + ' | '.join(f'{x*scale:.4f}' for x in values) + ' |')
    chains = []
    for ci, start in enumerate(p['known_starts']):
        for label, title in zip(LABELS, ('原历史', '仅眉毛GT', '仅眨眼GT', '两者GT')):
            x = s['conditions'][label]['chains'][ci]['metrics']
            chains.append(f"| {start} | {title} | {x['face']['rmse']:.6f} | {x['groups']['brow']['rmse']:.6f} | {x['groups']['blink']['rmse']:.6f} | {x['gesture']['arm_pose_rms_deg']:.3f} |")
    bias_reduction = 100 * (1-c['brow_gt']['groups']['brow']['mean_bias_mse']/c['baseline']['groups']['brow']['mean_bias_mse'])
    result_text = f'''
## 结果：面部历史有明确影响，手势收益很小

四条件共380个输出全部完成。95个基线窗口与归档逐值一致，所有非目标前缀保持一致，模型、checkpoint、输入和65项冻结源码不变。**同时替换眉毛与眨眼历史后，眉毛RMSE下降58.85%、眨眼下降25.42%、全脸下降21.04%；手臂姿态仅从29.946°变为29.886°，窗内手臂jerk从1.3794变为1.3674×GT。**

| 指标 | 原自身历史 | 仅眉毛GT | 仅眨眼GT | 眉毛+眨眼GT |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

表情RMSE采用反归一化的物理系数，手势姿态采用SO(3)角距离。每条链仅190个新提交帧，共950帧/条件；E-095/096包含无历史首窗的200帧/链，不能直接混用。窗内导数只在每窗10帧内部计算，边界指标只跨同一窗口自己的20帧前缀与未来；没有把相互独立的干预输出拼成连续动作计算jerk。

仅眉毛GT已经使全脸RMSE下降20.30%、眨眼下降9.17%、其余44维下降3.90%。仅眨眼GT使眨眼RMSE下降23.04%，但全脸仅下降0.95%，其余44维略增0.13%。这表明在本批固定条件下，眉毛历史具有更大的全脸影响，不能把两个部位的效果假设为互不影响。

全脸MSE交互量`Y_both−Y_brow−Y_blink+Y_baseline`为{s['factorial_interaction']['face_mse']:.9f}；正值表示两个单独改善量相加会稍微高估同时干预的收益。这是配对描述，不是统计显著性或协同机制证明。全部部位交互值保存在summary.json。

![四条件配对结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/face_history_intervention_v1/intervention_comparison.png)

## 均值、幅度与剩余误差

沿用E-096的逐链逐系数恒等分解，再汇总：`MSE = 均值差² + 标准差差² + 2(标准差乘积−协方差)`。剩余时变项可包括相位、形状、随机性等差异，不能单独归因。标准差比先在链/系数间分别平均预测与GT的链内方差，再取方差比的平方根；不是各系数标准差比值的简单平均。

| 指标 | 原自身历史 | 仅眉毛GT | 仅眨眼GT | 眉毛+眨眼GT |
|---|---:|---:|---:|---:|
{chr(10).join(decomposition)}

仅替换眉毛历史，未来眉毛均值偏差MSE下降{bias_reduction:.2f}%。这支持持续偏置对眉毛误差的重要性，但本轮同时替换了前缀均值和前缀内部变化，**没有分离究竟是哪一部分触发收益**。即使两者同时替换，眨眼变化标准差仍约1.54×GT，眉毛约1.24×GT，全脸RMSE仍0.10367；不能称为面部已修好。

## 各链完整结果

| 起点 | 条件 | 全脸RMSE | 眉毛RMSE | 眨眼RMSE | 手臂姿态RMS（度） |
|---|---|---:|---:|---:|---:|
{chr(10).join(chains)}

眉毛GT和两者GT的全脸、眉毛RMSE在五条链均降低。眨眼效果并非逐链一致：仅眨眼GT使起点0、2000的全脸RMSE略升；两者GT的眨眼RMSE在1000、2000略升。全局眨眼改善主要来自原误差较大的3000、4000；接近零的眨眼误差不宜仅按相对百分比解释。

## 源码路径与因果边界

当前[联合网络](../../models/transformer.py)的`_forward_impl`先单独处理表情状态/历史和音频，再将`(expression−t*exp_noise_t).detach()`作为手势条件；已知前缀使用传入的表情历史替代重建值。此处没有直接的手势状态/历史输入表情分支。`detach`阻断反向梯度，不阻断推理时表情对手势的影响。

[生产采样器](../../models/flow_matching.py)同时将前缀传入显式条件`y`，并在每个RK4子步中硬约束已知状态的加噪轨迹。本轮所选历史变更同时作用于这两个路径，不能将效果仅归因于前缀编码或仅归因于硬约束。非目标历史不变也不意味着非目标输出不变：两者GT相对基线的手臂输出变化RMS约0.613°，而相对GT的姿态误差只改善约0.060°。

本轮得到的是**固定已知窗口中，眉眼历史来源对未来面部输出的配对干预效果**。没有测试干预结果再次回灌后的闭环稳定性，没有分离晚降LR为何导致历史偏差，也没有证明所有抖动都来自面部。手臂姿态及边界jerk仍明显偏离GT；这个结果不足以否定联合FM原理，也不足以宣布生产修复完成。

## 下一项有界问题

优先区分眉毛历史的**持续均值偏移**与**前缀内部变化形状**：复用本轮固定模型、噪声、95个归档窗口及baseline/brow_gt，增加一种仅将每维20帧眉毛前缀平移到对应GT均值的条件，保留其内部变化和其他历史；零参数更新，比较与完整GT眉毛历史的效果差距。新的采样前另行冻结构造检查与最多95窗/600秒/8192MiB预算。

这仍是使用GT均值的诊断，不可直接部署；若均值路径有效，再设计无需GT的训练分布或偏差鲁棒性方案，并另测闭环。不能据此直接增大噪声、混接模型或开启长训。本轮未执行下一项采样。

## 核验、成本与完成状态

四条件前缀构造检查、两项指标检查通过；全部380窗的前缀及非目标维度核对通过，20个链×条件案例完整复算。运行{report['elapsed_seconds']:.2f}秒（约13分39秒），CPU分析{v['cpu_seconds']:.2f}秒，CUDA分配峰值{report['peak_allocated_mib']:.2f}MiB；每条件耗时分别为234.23/166.28/174.67/235.04秒，全部低于600秒单项/1800秒总上限。

共76次batch5生产采样调用（每次包含RK4/50内部求值），零参数更新；未改模型、训练优化器、默认推理或预算，无失败重试。图表已实际查看并确认标签、数值、零起点坐标和诊断边界；没有进行人脸动画、自然度或音唇同步视觉认证。预留确认链未读取。

- [完整全脸/部位/每维/逐链数据](../../bvh_output/root_motion_validation/principal_v5_temporalA/face_history_intervention_v1/summary.json)
- [独立指标核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/face_history_intervention_v1/verification.json) / [指标检查](../../bvh_output/root_motion_validation/principal_v5_temporalA/face_history_intervention_v1/metric_checks.json)
- [原始采样回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/face_history_intervention_v1/report.json) / [图表检查](../../bvh_output/root_motion_validation/principal_v5_temporalA/face_history_intervention_v1/visual_review.json)
- [最终完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/face_history_intervention_v1/completion.json)

原始report.json保留采样结束时的`COMPLETE_PENDING_OFFLINE_METRICS`，不改写历史回执；当前status.json及completion.json更新为`COMPLETE_VERIFIED_NOT_PRODUCTION`，表示诊断实验结束，不表示质量通过或可部署。
'''
    current = RECORD.read_text(encoding='utf-8')
    old_intro = current.splitlines()[2]
    intro = '用户在E-096定位结果后要求“好继续推进”，本轮完成E-097。**380窗/四条件核验通过：同时替换眉毛和眨眼GT历史后，全脸RMSE下降21.04%、眉毛下降58.85%、眨眼下降25.42%；手臂姿态仅改善0.20%。这是固定窗口的历史敏感性证据，尚非闭环修复。**'
    current = current.replace(old_intro, intro, 1)
    pending = '尚未产生干预质量结论。'
    assert pending in current and '## 结果：' not in current
    RECORD.write_text(current.replace(pending, result_text.strip()), encoding='utf-8')
    short = '**E-097完成：眉眼历史影响已分离，手势收益很小**。95窗逐值重放及380输出核验通过；两者GT历史使全脸/眉毛/眨眼RMSE下降21.04%/58.85%/25.42%，手臂姿态29.946°→29.886°。13分39秒、零更新；固定窗口诊断，非闭环修复。下一项优先分离眉毛历史均值与变化形状，尚未采样。'
    for path, link in [(ROOT/'PROGRESS.md', 'paper-workbench/records/2026-09-25-v5-facial-history-intervention.md'), (ROOT/'paper-workbench/tasks.md', 'records/2026-09-25-v5-facial-history-intervention.md')]:
        lines = path.read_text(encoding='utf-8').splitlines()
        indices = [i for i, line in enumerate(lines) if line.startswith('> **E-097进行中')]
        assert len(indices) == 1
        lines[indices[0]] = '> ' + short + f'见[完整结果]({link})。'
        path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    path = ROOT/'paper-workbench/experiments.md'
    lines = path.read_text(encoding='utf-8').splitlines()
    indices = [i for i, line in enumerate(lines) if line.startswith('| E-097 |')]
    assert len(indices) == 1
    lines[indices[0]] = '| E-097 | 眉毛/眨眼历史来源干预 | 同低LR E14；95窗×四条件；固定其他历史和噪声，零更新 | 两者GT全脸/眉毛/眨眼RMSE下降21.04%/58.85%/25.42%，手臂姿态仅改善0.20%；380窗核验、13分39秒完成 | [四条件、逐链及核验](records/2026-09-25-v5-facial-history-intervention.md) | 已知窗口的配对干预效果；不代表闭环、泛化或可部署修复 | **完成；面部敏感，手势收益小** |'
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    path = ROOT/'paper-workbench/tasks.md'
    current = path.read_text(encoding='utf-8')
    at = current.index('- [x] E-096完成')
    current = current[:at] + '- [x] E-097完成固定其他历史的眉眼四条件干预：95窗逐值重放、380输出独立核验，面部误差明显下降而手势收益很小；零参数更新，图和完整逐链结果归档。[记录](records/2026-09-25-v5-facial-history-intervention.md)。\n' + current[at:]
    path.write_text(current, encoding='utf-8')
    assert digest(OUT/'report.json') == raw_report_hash
    completion = {'status': 'COMPLETE_VERIFIED_NOT_PRODUCTION', 'local_time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'verification': 'PASS', 'visual_chart_qa': 'PASS', 'animation_perceptual_qa': 'NOT_PERFORMED',
        'raw_report_sha256': raw_report_hash, 'summary_sha256': digest(OUT/'summary.json'),
        'verified_source_count': len(p['source_hashes']), 'new_output_windows': 380, 'production_sampling_calls': 76,
        'parameter_updates': 0, 'default_changed': False, 'active_sampling': False,
        'sampling_seconds': report['elapsed_seconds'], 'record': str(RECORD),
        'next': 'Separate brow-prefix mean from within-prefix shape; not sampled.'}
    write('completion.json', completion)
    write('status.json', {'stage': completion['status'], 'active_sampling': False, 'elapsed_seconds': report['elapsed_seconds'], 'completion': 'completion.json'})
    print(json.dumps(completion, ensure_ascii=False))


if __name__ == '__main__':
    main()
