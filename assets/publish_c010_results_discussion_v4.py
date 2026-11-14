# -*- coding: utf-8 -*-
"""Publish a new manuscript snapshot from existing summaries, without scoring."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
RECORDS=ROOT/'paper-workbench/records'
OUT=ROOT/'logs/c010_results_discussion_v4_CPU_20261107'
DRAFT=RECORDS/'2026-11-07-c010-results-discussion-draft-v4.md'
OLD=ROOT/'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2/panel_summary_v1.json'
NEW=ROOT/'logs/c010_C7_single_attempt_summary_CPU_20261107_v1/summary_v1.json'
PERSIST=ROOT/'logs/c010_C7_fixed_residual_persistence_CPU_20261107_v1/result_v1.json'
BINDINGS={}


def bind(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(p):
    p=Path(p).resolve();b=bind(p);assert b['bytes']<=4*1024*1024
    BINDINGS[str(p)]=b
    return json.loads(p.read_text(encoding='utf-8'))


def freeze(p):
    b=bind(p);BINDINGS[b['path']]=b


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def write_csv(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    assert not OUT.exists() and not DRAFT.exists(),'Create new version only'
    old,new,persist=[read(p) for p in (OLD,NEW,PERSIST)]
    old_receipt=read(OLD.parent/'activation_consumption_v1.json')
    new_receipt=read(NEW.parent/'completion_v1.json')
    persistence_receipt=read(PERSIST.parent/'completion_v1.json')
    assert bind(OLD)==old_receipt['summary_binding']
    assert bind(NEW)==new_receipt['summary_binding']
    assert bind(PERSIST) in persistence_receipt['artifact_bindings']
    assert new['numerical_work_complete'] and not new['execution_completed'] and new['raw_STOP_preserved']
    for summary in (old,new):
        for b in summary['input_bindings']:
            assert bind(b['path'])==b;BINDINGS[b['path']]=b
    for b in persistence_receipt['input_bindings']:
        assert bind(b['path'])==b;BINDINGS[b['path']]=b
    record_names=[
        '2026-11-07-c010-results-discussion-draft-v3.md',
        '2026-11-07-c010-fixed-pair-complete-panel-result.md',
        '2026-11-07-c010-c7-single-attempt-runtime.md',
        '2026-11-07-c010-c7-fixed-residual-persistence.md',
        '2026-11-07-c010-A-source-local-residual-atlas.md',
        '2026-11-07-c010-correction-signal-eligibility.md',
        '2026-10-25-c010-residual-proxy-negative-controls.md',
        '2026-11-07-c010-full-hand-trajectory-signal-screen.md',
        '2026-11-02-c010-condition-signal-followup.md',
        '2026-11-02-c010-feedback-correction-evidence-review.md',
        '2026-11-02-c010-original-target-identification-feasibility.md',
        '2026-11-07-c010-saved-selector-feasibility-bound.md']
    for name in record_names:freeze(RECORDS/name)
    tracks={'A':old['comparisons']['A_vs_E9'],'C7':new['comparisons']['C7_vs_E9'],
            'B':old['comparisons']['B_vs_E9']}
    labels=['左臂段内jerk','左臂幅度绝对误差','右臂段内jerk','右臂幅度绝对误差','双臂姿态RMS误差']
    core_rows=[];core_lines=[]
    for i,label in enumerate(labels):
        values={t:c['benefit_checks'][i] for t,c in tracks.items()}
        assert len({v['metric'] for v in values.values()})==1
        assert len({v['baseline'] for v in values.values()})==1
        assert values['A']['candidate']<values['C7']['candidate']<values['B']['candidate']
        core_lines.append('| '+label+' | '+' | '.join(f"{100*values[t]['reduction']:.4f}%" for t in tracks)+' |')
        for t,v in values.items():
            core_rows.append(dict(track=t,label=label,metric=v['metric'],E9=v['baseline'],
                endpoint=v['candidate'],reduction=v['reduction'],passed=v['passed']))
    t=persist['total'];assert t['regressions']==dict(A=1047,B=1081,C7=1056)
    cost_rows=[dict(track=k,coordinates=t['coordinates'],regressions=t['regressions'][k],
                    numerical_gate=tracks[k]['numerical_gate']) for k in tracks]
    cost_lines=['| '+r['track']+' | '+str(r['regressions'])+' | 2890 | REGRESSION_STOP |' for r in cost_rows]
    family_labels={'local_amplitude':'局部幅度','local_pose':'局部手势姿态','world_position':'世界手部位置',
        'world_amplitude':'世界手部幅度','world_jerk_GT_error':'世界jerk对GT误差','other_retained_costs':'其它保留成本'}
    family_rows=[];family_lines=[]
    for f,label in family_labels.items():
        v=persist['by_family'][f]
        row=dict(family=f,label=label,coordinates=v['coordinates'],A=v['regressions']['A'],
            C7=v['regressions']['C7'],B=v['regressions']['B'],common=v['all_three_regress'])
        family_rows.append(row)
        family_lines.append(f"| {label} | {row['A']} | {row['C7']} | {row['B']} | {row['common']} | {row['coordinates']} |")
    claims=[
        dict(id='V4-1',finding='A improves all five aggregate cores relative to E9.',source=str(OLD),
             boundary='Fixed exposed panel and755 updates; no sufficient-training or complete-quality claim.'),
        dict(id='V4-2',finding='All five aggregate cores order A better than C7 better than B.',source=str(NEW),
             boundary='Conditional endpoint comparisons, not per-coordinate dominance or separate term effects.'),
        dict(id='V4-3',finding='Three endpoints fail the unchanged all-cost quality gate.',source=str(PERSIST),
             boundary='Retain gains and all regressions; coordinate count is not severity or significance.'),
        dict(id='V4-4',finding='1026 cost coordinates regress in all three; all294 A Lawrence regressions persist.',source=str(PERSIST),
             boundary='Shared scalar signs do not identify a shared trajectory, causal pathway or root cause.'),
        dict(id='V4-5',finding='No qualified new inference correction signal in the reviewed project evidence.',
             source=str(RECORDS/record_names[5]),boundary='Historical role reviews, not exhaustive search or refreshed availability claims.'),
        dict(id='V4-6',finding='The complete T by R interaction remains unidentified.',source=str(NEW),
             boundary='D=F+R unmeasured; no D experiment authorized or queued.'),
        dict(id='V4-7',finding='Training sufficiency, population objective bias and inevitable FM jitter remain unproven.',
             source=str(RECORDS/record_names[10]),boundary='Finite risks and endpoints do not supply a convergence or Bayes-reference certificate.'),
        dict(id='V4-8',finding='C7 numerical work complete but raw terminal execution remains STOP.',source=str(NEW),
             boundary='Derived origin-envelope correction is not a rerun or promotion of the raw runtime status.')]
    text='''# C-010 结果与讨论v4：辅助损失分组效应与共同质量缺口

2026-11-07，独立正文整合稿。在[v3](2026-11-07-c010-results-discussion-draft-v3.md)基础上纳入C7七项对照及旧固定反例的持久性结果。旧版本、冻结论文及原实验产物保持；本稿不产生新科学测量或模型修复。

## 1. 固定设计与有限支持

以原E9为父点，保持Adam1510初态、原整网参数范围、数据顺序、随机流、GT历史路径、学习率2e−5及原微批／累积方式，各配方追加755次更新。将共同CFM与三项表情损失记为F，三项手势速度／加速度／jerk损失记为T，语义Huber与top-k记为R：B=F、C7=F+T、A=F+T+R。删除项只退出所选反向总量，原九项仍记录。C7是后续另次匹配实验，并非与A/B同时执行；其恢复匹配和来源见[C7运行记录](2026-11-07-c010-c7-single-attempt-runtime.md)。

原固定评价为五段已开放录制、四个身份、两个推理seed，每轨十例60帧；源内seed能量池化、源间等权规则保持。各轨保留自身生成历史，同例条件／噪声配对，沿用15fps及原骨架诊断约定。C7仅新增十例，原E9/A/B三十例复用，不重新生成或评分。五录制、两个seed和重叠窗口不是独立人口样本，未读取封存holdout。

## 2. 追加优化有核心收益，分组删除未形成更优修复

表1为相对E9的误差／自身jerk下降率，正数为改善。它是原聚合结果的呈现，不代表每个片段都改善。

| 指标 | A九项 | C7七项 | B四项 |
|---|---:|---:|---:|
'''+ '\n'.join(core_lines)+'''

A五项都达到原5%收益门；C7右臂幅度约4.59%未达门，B右臂两项未达门。五项聚合核心一致呈A优于C7、C7优于B。因此，在F背景补入T以及在F+T背景补入R的两个条件比较中，保留项对应更好的核心结果。本面板不支持删除T或R作为改善方向。

这不是各单项的独立必要性证明：T、R均为成组开关，有限优化终点比较不能当作总体目标驻点的分解。D=F+R没有测量，完整交互例如(Q_A−Q_C7)−(Q_D−Q_B)缺少Q_D；即便选择某个标量Q也无法由现有三个角唯一确定，不推断D会成功或失败，不排队D实验。

表2保留完整原门的退化，而非只报告表1收益。每例289个成本，共2890个相关坐标；任一逐例成本高于E9即保留退化，未改变零容差规则。

| 配方 | 退化坐标 | 全部成本坐标 | 原数值门 |
|---|---:|---:|---|
'''+ '\n'.join(cost_lines)+'''

三组都未得到完整合格方案，也未升级默认推理。坐标数不等于失败概率、自然度或跨单位严重度，不能用平均收益抵消退化。原A/B完整结果见[匹配配对记录](2026-11-07-c010-fixed-pair-complete-panel-result.md)。

## 3. 共同退化指向未消除的问题，而非已确定的共同机制

将A/E9、B/E9与C7/E9已保存成本按录制／seed／字段对齐，三个E9基线逐值相同。原8670行组成2890个三组坐标，没有新增指标或重评分。表3中的共同退化指同一坐标在三组中均高于E9。

| 分类 | A退化 | C7退化 | B退化 | 三组共同退化 | 全部坐标 |
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(family_lines)+'''

三组共有1026个退化坐标，约占A的1047个退化坐标的98.0%。相对A，C7使15个退化坐标不再高于E9，却新增24个。Lawrence原A的294个退化坐标在B／C7中全部保留。辅助组合改变了收益大小，却未消除主要共同退化；这些高度相关的符号不能证明轨迹相同、空间误差向量相同，或由同一ODE阶段形成。[全坐标对齐及原精度结果](2026-11-07-c010-c7-fixed-residual-persistence.md)

旧A图谱命名的六个反例保持固定，不根据C7结果重新挑选。其中Lawrence左手指全段幅度、左臂冷窗20:30与末段50:60幅度、左手末段空间幅度，以及Wayne88右手全段位置，在三组两个seed上均退化；Lawrence左手全段位置则在三组两个seed上均改善。局部幅度退化和全段位置改善能够并存。20:30仍位于首次无生成历史窗口，交接不能独自解释全部代价。

C7在Lawrence两seed的左／右臂自身jerk变化分别为+31.02%／+3.84%与+4.85%／+38.79%，与全局下降同时存在。绝对幅度误差不包含欠幅／过幅纠正符号，不能据此部署统一增益。空间值继承固定零根／未建模关节恒等的诊断FK，不等于真实根平移或接触认证。旧[A图谱及历史去重](2026-11-07-c010-A-source-local-residual-atlas.md)不重跑。

## 4. 为什么还不能直接给出下一条纠错规则

现有项目证据把可观察性、正确方向和完整质量分开：

- [旧冻结残差负对照](2026-10-25-c010-residual-proxy-negative-controls.md)中，身体／手臂残差会稳健偏好静止。其来源对应能力保留，但跨候选质量奖励用途已否决；本稿不复测或补偿该分数。
- [Scott固定同条件反例](2026-11-07-c010-correction-signal-eligibility.md)显示，相同外部语音／HuBERT／人物条件的两个seed有相反jerk变化。只依赖外部条件的确定性开关无法同时复现这些逐次方向；完整噪声、历史及轨迹并不相同，不能扩大成所有条件策略不可能。
- [已有候选表示与发布审查](2026-11-07-c010-full-hand-trajectory-signal-screen.md)尚未给出合格的完整纠错老师。身体表示不保留所需手指信息和缺匹配权重属于不同问题，也都不能等同实际质量失败。这里只继承已记录的版本和角色边界，不更新发布状态、不声称穷尽领域。
- [反馈／参考／平滑收束](2026-11-02-c010-feedback-correction-evidence-review.md)已经表明，“在哪里改变”不等于“向哪里改变”；保住一条参考也可能继承其误差，不重复旧干预。

现有有限信息仍没有给出一条推理可得、对候选轨迹敏感、兼顾局部活动量与世界骨链关系的可信纠正方向。该判断只覆盖已审阅项目证据，并不证明其它方法不存在。原[E9/A/B整段选择上界](2026-11-07-c010-saved-selector-feasibility-bound.md)仍只针对那三轨保存池，本稿不将其未测结论扩展为包含C7的选择实验。

## 5. 训练不足与目标偏移的结论边界

原九项A相对E9五核心均有超过5%的改善，说明原E9在这些有限读数上仍有可通过额外优化取得的收益。这反对把所有抖动解释成FM原理不可避免；不能因此断言继续任意训练就能解决全部代价。

成组删除的B与C7未超过A，共同反例又未消失，故目前没有直接删项的改进依据。这既不证明每项辅助损失都必要，也不证明原九项总体目标完全正确。有限风险下降、有限终点和共同退化不能取代收敛或Bayes参考证书，[原总体偏移识别缺口](2026-11-02-c010-original-target-identification-feasibility.md)仍在。

因此，训练是否已充分、总体目标是否偏移、各项交互以及剩余误差的根本成因均未被唯一识别。流时间连续性也不自动保证动画时间的逐帧平滑。这些边界不因新增一组实验而取消。

## 6. 可引用正文与后续研究约束

> 在固定父点与有限追加优化预算的匹配比较中，原九项配方取得五项核心指标的收益；保留三项手势时序损失但去除语义Huber与top-k的七项配方居中，删除全部五项手势辅助损失的四项配方最弱。三组均未通过完整物理成本门，且多数退化坐标与预先命名的冷窗／末段幅度反例共同保留。结果表明，成组删除没有消除本面板的主要残余缺口，但尚不能确定共同因果机制、充分训练后的总体目标偏移或FM原理必然抖动。进一步修正需要推理可得且能辨明纠错方向的依据，并在完整自身历史生成中同时保留局部、手指和世界空间代价。

下一具体候选须先说明新增信息为何能区分实际候选变化，如何确定应保留或改变的方向，以及旧冷窗幅度、末段空间幅度和位置—幅度反例怎样否证它。能描述动作、能观察差异和能可靠纠正是三个不同要求。当前没有这样的新可执行候选，不因“继续推进”自动启动D角、更多训练、评分器搜索或重复已关闭研究。

本稿属于结果整合，不是修复进展。自然度未测，真实世界协调未建立，五源四人物反复暴露，不作盲确认、总体显著性、独立生产者认证或新结构创新主张。

## 7. 实际执行状态与呈现产物

C7的755更新、十例生成、固定风险和数值质量决策已完成；末端信封遗漏evidence_origin使原执行状态为STOP。之后仅从已绑定manifest补一份派生来源字段，原STOP及原index保持，未重训或重算。本稿不把数值完成改写为完整运行成功，也不将技术STOP误写为训练或评分缺失。

[本稿导出脚本](../../assets/publish_c010_results_discussion_v4.py)只读取保存汇总及文档，导出三表的原精度数值、八项论断边界与来源绑定。[发布回执](../../logs/c010_results_discussion_v4_CPU_20261107/publication_receipt_v1.json)核对来源不变、本地链接与输出摘要。0模型／VJP／更新／生成／新动作测量／评价器调用，0数组／权重加载，无实验预算或后台队列；旧v3与冻结论文保持。
'''
    assert t['all_three_regress']==1026
    assert persist['by_source']['val_chain_04000']['all_three_regress']==294
    assert t['A_regress_C7_no_worse']==15 and t['A_no_worse_C7_regress']==24
    links=[]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        assert '://' not in target
        p=(DRAFT.parent/target).resolve()
        assert p.exists() or p==OUT/'publication_receipt_v1.json',str(p)
        links.append(str(p))
    assert not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules)
    assert all(bind(b['path'])==b for b in BINDINGS.values())
    OUT.mkdir()
    with DRAFT.open('x',encoding='utf-8',newline='\n') as f:f.write(text)
    write_csv('core_benefits_v1.csv',core_rows)
    write_csv('cost_gate_counts_v1.csv',cost_rows)
    write_csv('shared_regressions_v1.csv',family_rows)
    save('claims_and_scope_v1.json',dict(status='MANUSCRIPT_ONLY_NOT_FORMAL_PROJECT_CLAIM',claims=claims))
    outputs=[DRAFT,Path(__file__)]+[OUT/n for n in ('core_benefits_v1.csv','cost_gate_counts_v1.csv',
        'shared_regressions_v1.csv','claims_and_scope_v1.json')]
    assert all(bind(b['path'])==b for b in BINDINGS.values())
    save('publication_receipt_v1.json',dict(status='COMPLETE_V4_MANUSCRIPT_NO_NEW_EXPERIMENT',
        input_bindings=list(BINDINGS.values()),inputs_unchanged=True,output_bindings=[bind(p) for p in outputs],
        exported_core_rows=15,exported_cost_rows=3,exported_family_rows=6,scoped_claims=8,local_links=len(links),
        old_v3_unchanged=True,frozen_thesis_modified=False,formal_claim_ledger_modified=False,
        model_calls=0,VJPs=0,parameter_updates=0,new_generation=0,new_motion_measurements=0,
        quality_evaluator_calls=0,array_or_weight_loads=0,queue=[]))
    print(json.dumps(dict(status='COMPLETE_V4_MANUSCRIPT_NO_NEW_EXPERIMENT',source_bindings=len(BINDINGS),
        core_rows=15,cost_rows=3,family_rows=6,claims=8,links=len(links),model_calls=0,updates=0,new_scores=0)))


if __name__=='__main__':main()
