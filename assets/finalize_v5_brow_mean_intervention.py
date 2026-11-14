# -*- coding: utf-8 -*-
"""Record the independently verified E098 result and reviewed interpretation."""
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_intervention_v1'
RECORD=ROOT/'paper-workbench/records/2026-09-25-v5-brow-history-mean-intervention.md'
LABELS=('baseline','brow_mean_gt','brow_gt')


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    s,p,v,report=[read(n) for n in ('summary.json','protocol.json','verification.json','report.json')]
    assert v['status']=='PASS' and read('visual_review.json')['status']=='PASS'
    interpretation=(OUT/'interpretation.md').read_text(encoding='utf-8').strip()
    for rel,expected in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==expected,rel
    assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']
    assert digest(OUT/'brow_mean_gt.npy')==report['output_sha256']
    raw_hash=digest(OUT/'report.json')
    c={label:s['conditions'][label]['global'] for label in LABELS}
    specs=[('全脸RMSE',lambda x:x['face']['rmse']),
        ('眉毛RMSE',lambda x:x['groups']['brow']['rmse']),
        ('眨眼RMSE',lambda x:x['groups']['blink']['rmse']),
        ('其余44维RMSE',lambda x:x['groups']['other44']['rmse']),
        ('手臂姿态RMS（度）',lambda x:x['gesture']['arm_pose_rms_deg']),
        ('手指姿态RMS（度）',lambda x:x['gesture']['finger_pose_rms_deg']),
        ('窗内手臂jerk/GT',lambda x:x['gesture']['arm_jerk_ratio']),
        ('窗内手指jerk/GT',lambda x:x['gesture']['finger_jerk_ratio']),
        ('窗内手臂幅度/GT',lambda x:x['gesture']['arm_excursion_ratio']),
        ('各自前缀边界手臂jerk/GT',lambda x:x['gesture']['boundary_arm_jerk_ratio'])]
    rows=['| '+title+' | '+' | '.join(f'{get(c[k]):.5f}' for k in LABELS)+' |' for title,get in specs]
    decomposition=[]
    for group,title in (('face','全脸'),('brow','眉毛'),('blink','眨眼')):
        for key,kt in (('mean_bias_mse','均值偏差MSE×1000'),('amplitude_mismatch_mse','幅度不匹配MSE×1000'),('temporal_mismatch_mse','剩余时变MSE×1000'),('within_chain_std_ratio','链内变化标准差/GT')):
            scale=1 if key=='within_chain_std_ratio' else 1000
            values=[(c[k]['face'] if group=='face' else c[k]['groups'][group])[key]*scale for k in LABELS]
            decomposition.append('| '+title+kt+' | '+' | '.join(f'{x:.5f}' for x in values)+' |')
    chain_rows=[]
    for ci,start in enumerate(p['known_starts']):
        for label,title in zip(LABELS,('原历史','只改均值','完整GT')):
            x=s['conditions'][label]['chains'][ci]['metrics']
            chain_rows.append(f"| {start} | {title} | {x['face']['rmse']:.6f} | {x['groups']['brow']['rmse']:.6f} | {x['groups']['blink']['rmse']:.6f} | {x['gesture']['arm_pose_rms_deg']:.3f} |")
    gain_rows=[]
    for title,value in [('全脸',s['comparison']['face']),('眉毛',s['comparison']['groups']['brow']),('眨眼',s['comparison']['groups']['blink']),('其余44维',s['comparison']['groups']['other44'])]:
        gain_rows.append(f"| {title} | {-value['mean_only_minus_baseline']:.8f} | {-value['full_gt_minus_baseline']:.8f} | {100*value['mean_only_gain_over_full_gt_gain']:.2f}% |")
    brow_reduction=100*(1-c['brow_mean_gt']['groups']['brow']['rmse']/c['baseline']['groups']['brow']['rmse'])
    face_reduction=100*(1-c['brow_mean_gt']['face']['rmse']/c['baseline']['face']['rmse'])
    ratio=s['comparison']['groups']['brow']['mean_only_gain_over_full_gt_gain']
    result=f'''
## 结果与解释

{interpretation}

| 指标 | 原自身历史（复用） | 只改眉毛均值（新采样） | 完整眉毛GT（复用） |
|---|---:|---:|---:|
{chr(10).join(rows)}

![均值与完整历史对比](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_intervention_v1/mean_vs_shape.png)

## 误差组成与相对改善量

各链逐系数先计算均值、方差与协方差，再按链/系数等权汇总。标准差比为平均链内方差比的平方根，不是逐维比值平均；剩余时变项不单独代表某一种机制。

| 指标 | 原自身历史 | 只改眉毛均值 | 完整眉毛GT |
|---|---:|---:|---:|
{chr(10).join(decomposition)}

| 部位 | 均值干预的MSE下降 | 完整GT干预的MSE下降 | 两种下降量之比 |
|---|---:|---:|---:|
{chr(10).join(gain_rows)}

最后一列严格按采样前冻结公式计算，不能写成“解释了多少百分比的病因”。它可以超过100%，表示这一有限样本的均值条件比完整GT条件下降更多；也不能由此认定GT形状普遍有害。

## 每条链结果

| 起点 | 条件 | 全脸RMSE | 眉毛RMSE | 眨眼RMSE | 手臂姿态RMS（度） |
|---|---|---:|---:|---:|---:|
{chr(10).join(chain_rows)}

逐链/逐系数数据和全部部位的改善量保留在summary.json，不以总体改善代替每条链的结论。

## 核验与成本

95份新输出和190份复用输出共15个链×条件案例核验通过。两个复用条件的全部全局指标与E-097逐值一致；新输出的全部眉毛前缀由离线独立公式重建核对，非目标历史逐值一致。实际最大均值误差{s['prefix_diagnostics']['mean_max_abs_normalized_error']:.3g}，最大帧间差分变化{s['prefix_diagnostics']['first_difference_max_abs_normalized_change']:.3g}，均为归一化浮点误差；两项指标合成检查通过。

本轮运行{report['elapsed_seconds']:.2f}秒，19次batch5生产采样调用（各含RK4/50内部求值），CUDA分配峰值{report['peak_allocated_mib']:.2f}MiB；CPU复算{v['cpu_seconds']:.2f}秒。全部低于600秒/8192MiB上限，零参数更新，无失败重试，没有继续采样或训练。模型、checkpoint、67项源码及所有绑定输入不变。

图表已实际查看，数值、标签与诊断边界可读；这不是人脸动画、自然度、音唇同步或闭环连续质量认证。仍使用五条已知链，没有读取预留确认链。原report.json保留采样结束时状态；最终completion.json及实时status.json标记`COMPLETE_VERIFIED_NOT_PRODUCTION`。

- [完整指标、分解、逐链及输入系数范围](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_intervention_v1/summary.json)
- [独立核验回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_intervention_v1/verification.json)
- [原始采样回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_intervention_v1/report.json)
- [图表检查](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_intervention_v1/visual_review.json) / [最终完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_intervention_v1/completion.json)
'''
    current=RECORD.read_text(encoding='utf-8')
    pending='尚未产生均值干预的效果结论。'
    assert pending in current and '## 结果与解释' not in current
    intro=f'用户在E-097后要求“好继续推进”，本轮完成E-098。**只平移眉毛历史均值，眉毛RMSE下降{brow_reduction:.2f}%、全脸下降{face_reduction:.2f}%；眉毛MSE下降量为完整眉毛GT干预的{ratio*100:.2f}%。95新窗/190复用窗核验通过，零参数更新；仍是GT均值诊断，非可部署修复。**'
    current=current.replace(current.splitlines()[2],intro,1).replace(pending,result.strip())
    RECORD.write_text(current+'\n',encoding='utf-8')
    short=f'**E-098完成：眉毛均值单因素结果已核验**。只改均值使眉毛/全脸RMSE下降{brow_reduction:.2f}%/{face_reduction:.2f}%，眉毛MSE改善量为完整GT干预的{ratio*100:.2f}%；95新窗+190复用窗、零更新，GT均值诊断，尚非闭环修复。'
    for path,link in [(ROOT/'PROGRESS.md','paper-workbench/records/2026-09-25-v5-brow-history-mean-intervention.md'),(ROOT/'paper-workbench/tasks.md','records/2026-09-25-v5-brow-history-mean-intervention.md')]:
        lines=path.read_text(encoding='utf-8').splitlines()
        indices=[i for i,line in enumerate(lines) if line.startswith('> **E-098进行中')]
        assert len(indices)==1
        lines[indices[0]]='> '+short+f'见[结果与下一步]({link})。'
        path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=ROOT/'paper-workbench/experiments.md'
    lines=path.read_text(encoding='utf-8').splitlines()
    i=next(i for i,line in enumerate(lines) if line.startswith('| E-098 |'))
    lines[i]=f'| E-098 | 眉毛历史均值分离干预 | 同低LR E14；95新窗+190复用；只改均值、保留原起伏 | 眉毛/全脸RMSE下降{brow_reduction:.2f}%/{face_reduction:.2f}%，眉毛MSE改善量为完整GT干预的{ratio*100:.2f}%；全部复算通过 | [完整三条件与逐链结果](records/2026-09-25-v5-brow-history-mean-intervention.md) | 已知窗口GT均值诊断；非因果解释率、闭环或泛化结论 | **完成；不改默认** |'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=ROOT/'paper-workbench/tasks.md'; current=path.read_text(encoding='utf-8')
    at=current.index('- [x] E-097完成')
    current=current[:at]+f'- [x] E-098完成眉毛均值单因素干预：95新窗/190复用窗核验，眉毛RMSE下降{brow_reduction:.2f}%，GT均值诊断及全部逐链结果已归档；无参数更新。[记录](records/2026-09-25-v5-brow-history-mean-intervention.md)。\n'+current[at:]
    path.write_text(current,encoding='utf-8')
    path=ROOT/'paper-workbench/records/README.md'; current=path.read_text(encoding='utf-8')
    at=current.index('| R-2026-09-25-095 |')
    current=current[:at]+f'| R-2026-09-25-096 | 2026-09-25 | [眉毛历史均值与变化形状分离](2026-09-25-v5-brow-history-mean-intervention.md) | E-098、E-097、用户继续授权 | 只改均值使眉毛RMSE下降{brow_reduction:.2f}%，95新窗/190复用窗核验，零更新，非闭环修复 |\n'+current[at:]
    path.write_text(current,encoding='utf-8')
    assert digest(OUT/'report.json')==raw_hash
    completion={'status':'COMPLETE_VERIFIED_NOT_PRODUCTION','local_time':time.strftime('%Y-%m-%d %H:%M:%S'),
        'verification':'PASS','visual_chart_qa':'PASS','perceptual_qa':'NOT_PERFORMED','source_count':67,
        'new_windows':95,'reused_windows':190,'production_sampling_calls':19,'parameter_updates':0,
        'raw_report_sha256':raw_hash,'summary_sha256':digest(OUT/'summary.json'),
        'active_sampling':False,'default_changed':False,'record':str(RECORD)}
    write('completion.json',completion)
    write('status.json',{'stage':completion['status'],'active_sampling':False,'completion':'completion.json'})
    print(json.dumps(completion,ensure_ascii=False))


if __name__=='__main__':main()
