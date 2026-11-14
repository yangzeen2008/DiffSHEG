# -*- coding: utf-8 -*-
"""Publish E106's verified convex target feasibility result and next decision."""
import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_target_feasibility_v1'
RECORD=ROOT/'paper-workbench/records/2026-09-25-v5-brow-history-target-feasibility.md'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(n,v):(OUT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def verify():
    p=read(OUT/'protocol.json')
    for rel,h in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==h,rel
    s=read(OUT/'summary.json');v=read(OUT/'independent_verification.json')
    c=read(OUT/'completion.json')
    assert c['status']=='COMPLETE_VERIFIED_DESCRIPTIVE' and v['status']=='PASS'
    assert digest(OUT/'summary.json')==c['summary_sha256']==v['analysis_summary_sha256']
    assert digest(OUT/'targets.npz')==c['targets_sha256']==v['targets_sha256']
    assert not s['results']['entry_only']['admission_pass'] and not s['results']['all_future']['admission_pass']
    assert v['independent_kkt_and_constraint_checks']['entry_only']['min_commit_rmse_pass_windows']==28
    return p,s,v

def draft():
    p,s,v=verify();assert not RECORD.exists()
    relaxed=v['independent_kkt_and_constraint_checks']['entry_only']
    full=v['independent_kkt_and_constraint_checks']['all_future']
    rows=[]
    for c in range(4):
        chain=read(ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1/protocol.json')['chains'][c]['start']
        rows.append(f'| {chain} | {relaxed["per_chain_feasible"][c]}/19 | {relaxed["per_chain_pass"][c]}/19 | {full["per_chain_feasible"][c]}/19 | {full["per_chain_pass"][c]}/19 |')
    text=f'''# R-2026-09-25-104：生成历史下眉毛未来目标的凸可行性

关联 **E-106**，承接[E-105训练式历史失配](2026-09-25-v5-expression-bridge-gradients.md)。在四条已知训练链的76个有历史窗口上，固定前20帧为原模型真实滚动输出，只允许修改未来14帧的眉毛五维；其他46维表情和全部手势目标仍是GT。使用未来GT是离线目标筛查，不是推理时可用的信号。零模型调用、模型加载或参数更新。

## 结论

在本轮冻结的逐系数jerk容差与`[0,1]`范围内，即使只要求**接缝前三个终点**满足平顺条件，76窗中有8窗在至少一维上根本不存在合法未来值；其余68窗里有40窗“最接近GT”的合法目标仍超过每窗提交眉毛RMSE 0.03。只有**28/76窗**同时可能满足这三项条件。再要求整个未来14终点也平顺，67窗有解，其中39窗超出0.03，仍只有28窗通过接缝＋范围＋保真。全局准入失败，停止这条固定历史下直接改写未来GT目标的短训建议。

这里的“无解”只针对固定生成历史、物理系数范围及本轮明定的逐点jerk容差。0.03和0.02都是沿用/新增的工程筛查值，不是感知质量阈值；不能据此宣称所有目标、长记忆架构或Flow Matching原理不可能解决抖动。

## 提前冻结的优化问题

每窗每个眉毛系数独立求未来`x[20:34]`，最小化`Σ(x−GT)²`，约束未来系数在`[1e-6,1−1e-6]`；已提交生成历史`x[0:20]`不变。三阶差分在真实物理系数单位/帧³计算，指定终点的绝对值上限为`|同帧GT三阶差分|+0.02`。先求只限制20–22帧的**宽松接缝问题**，再求限制20–33帧的**全未来问题**。这是线性不等式加严格凸二次目标：若宽松问题的最近GT解都超过0.03，同一个历史下任何满足这些接缝与范围限制的目标都会超过该误差门槛。不能把全未来问题的额外限制误称为宽松下界。

原GT未来作为对照，提交RMSE=0、幅度/GT=1，但配上实际生成历史后，全14终点jerk为GT的**{s['controls']['gt_future_hard_return']['all14_jerk_ratio']:.3f}倍**，入口jerk绝对量{s['controls']['gt_future_hard_return']['entry_jerk_rms']:.4f}，GT同位{s['controls']['gt_future_hard_return']['entry_gt_jerk_rms']:.4f}。这重现了硬回接的接缝代价，但并不要求真实训练直接选择本轮oracle目标。

| 门槛 | 只限制接缝3终点 | 限制全部未来14终点 |
|---|---:|---:|
| 存在符合jerk/范围的未来值 | 68/76 | 67/76 |
| 数值无解窗口 | 8/76 | 9/76 |
| 有解但最近GT目标提交RMSE>0.03 | 40/68 | 39/67 |
| 通过jerk/范围与每窗RMSE的窗口 | 28/76 | 28/76 |
| 有解窗口的最近GT目标RMSE中位数 | {relaxed['feasible_median_rmse']:.4f} | {full['feasible_median_rmse']:.4f} |
| 有解窗口的最近GT目标RMSE最高值 | {relaxed['feasible_max_rmse']:.4f} | {full['feasible_max_rmse']:.4f} |

| 链起点 | 仅接缝有解 | 仅接缝且保真 | 全未来有解 | 全未来且保真 |
|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

全未来准入还要求各链及合并的窗内变化幅度/GT为0.8–1.2、全14终点jerk RMS不高于1.5×GT+1e-4；由于已有48窗在基础可行性或保真上失败，不把只在少数有解窗上算出的幅度比率当成总体放行结果。此前[E-100固定均值渐回](2026-09-25-v5-brow-continuous-target-feasibility.md)仅否决一个目标族；本轮通过更宽的14帧逐点自由度检验了另一个明确约束集合，结论仍只对该集合成立。

## 数值核验与判断

实际生成历史逐值复制、GT维度和统计量身份验证通过。解析三阶差分矩阵与直接求差逐值一致；历史为GT时最优解精确返回GT。两组总计760个系数问题分别先以线性规划检查可行性，再解解析梯度二次目标。独立程序复核所有有效解的范围及jerk约束，最大违反量分别约`{relaxed['max_constraint_violation']:.2e}`和`{full['max_constraint_violation']:.2e}`；KKT站立性残差最大约`{max(relaxed['max_kkt_stationarity_residual'],full['max_kkt_stationarity_residual']):.2e}`。两问题均可行的67窗中，全未来约束的最优偏差从未低于较宽松的接缝问题。77项源码/输入哈希核验通过，CPU分析{s['seconds']:.3f}秒。这里的“最接近”有数值最优性证据，但只是本轮明确定义的凸问题。

下一步应停止把**已有大幅生成历史偏差**强行压进短窗未来GT，同时另查**偏差出现之前**的机制：首窗与滚动窗分别考察眉毛基线、音频驱动变化和历史状态，并将这三项的保真/幅度/范围约束写进新训练单元。若提出显式基线/动态分支或长状态结构，必须先有可辨认的输出目标与独立验收，不能据本轮负结果直接启动长训。也不能继续放大已有全表情时序权重来掩盖目标冲突。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_target_feasibility_v1/protocol.json)
- [全部指标与逐窗判定](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_target_feasibility_v1/summary.json)
- [最近GT的两个目标、GT与历史数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_target_feasibility_v1/targets.npz)
- [独立约束和KKT核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_target_feasibility_v1/independent_verification.json)
- [构造脚本](../../assets/audit_v5_brow_history_target_feasibility.py) / [脚本快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_target_feasibility_v1/analysis_source.zip)
- [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_target_feasibility_v1/completion.json)
'''
    RECORD.write_text(text,encoding='utf-8')
    print('E106 draft record ready')

def finalize():
    p,s,v=verify();assert RECORD.exists() and not (OUT/'published.json').exists()
    line='> **E-106完成：生成历史下的未来目标离线可行性未过线**。固定四链76窗，最近GT的凸目标即使只限制接缝：8窗无解、40窗最优RMSE>0.03，仅28/76可同时通过范围/接缝/保真；全未来门槛同样28/76。独立KKT和77源码核验通过，零模型调用/更新；停止这条直接改未来GT的短训路线。见[约束、逐窗下界与下一步](paper-workbench/records/'+RECORD.name+')。\n\n'
    path=ROOT/'PROGRESS.md';txt=path.read_text(encoding='utf-8');assert '**E-106完成' not in txt
    at=txt.index('\n\n')+2;path.write_text(txt[:at]+line+txt[at:],encoding='utf-8')
    path=ROOT/'paper-workbench/tasks.md';txt=path.read_text(encoding='utf-8');assert '**E-106完成' not in txt
    marker='## 进行中 / 下一步\n\n';assert marker in txt
    txt=txt.replace(marker,marker+line.replace('paper-workbench/records/','records/'),1)
    txt=txt.replace('## 已完成\n\n','## 已完成\n\n- [x] E-106完成生成历史下未来眉毛目标凸可行性：76窗，宽松接缝约束仅28窗通过范围/保真；独立KKT核验，零模型调用/更新。[记录](records/'+RECORD.name+')。\n',1)
    path.write_text(txt,encoding='utf-8')
    for path,marker,row in [(ROOT/'paper-workbench/experiments.md','|---|---|---|---|---|---|---|\n',
      f'| E-106 | 生成历史的未来眉毛目标凸可行性 | E100真实生成历史76窗，5系数×14自由帧；逐点GT jerk+0.02和[0,1] | 仅接缝8窗无解、40有解窗最小RMSE>0.03；仅28/76潜在通过，全部未来同为28/76 | [两级约束、KKT及逐窗结果](records/{RECORD.name}) | 仅本约束集合的离线可行性，非模型可学性或普遍不可行 | **否决短训；零模型调用** |\n'),
      (ROOT/'paper-workbench/records/README.md','|---|---|---|---|---|\n',
      f'| R-2026-09-25-104 | 2026-09-25 | [生成历史下眉毛未来目标凸可行性]({RECORD.name}) | E-106、E-105、继续授权 | 最宽松接缝+范围+保真仅28/76潜在通过；独立KKT/77源码核验，零模型调用/更新 |\n')]:
        txt=path.read_text(encoding='utf-8');assert marker in txt and row not in txt
        path.write_text(txt.replace(marker,marker+row,1),encoding='utf-8')
    write('published.json',{'status':'PUBLISHED_VERIFIED_DESCRIPTIVE','time':time.strftime('%Y-%m-%d %H:%M:%S'),
         'record_sha256':digest(RECORD),'summary_sha256':digest(OUT/'summary.json'),
         'verification_sha256':digest(OUT/'independent_verification.json'),'source_count':len(p['source_hashes'])})
    print('E106 workbench published')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('draft','finalize'))
    a=parser.parse_args();draft() if a.action=='draft' else finalize()
